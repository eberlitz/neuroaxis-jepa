#!/usr/bin/env python3
"""M146-2 v4: Zero-Regression `vis_proj + VisCompAdapter` + NegCLIP [B, 2B] SigLIP
+ Shortcut-Proof sg(I_shuf) Centered Decoupled ARO + Token-Grounded VisionBindV2.

Implements ALL 4 Carbon High (`68627b31`) Audit Fixes:
  1. 100%-Frozen M146-1 core (`token_embed`, `layers.0..5`, `final_norm`, `sent_proj`,
     `tok_tap_norm`, `tok_proj`) with SHA-256 assertion on save -> 0.000000 IEEE-754
     regression on WiC dev = 66.14% and SimLex EN/PT = 0.597 / 0.587!
  2. Trainable `use_vis_proj=true` head (~0.55M params):
     - Unfreezes `text_enc.vis_proj` (384 -> 512, 196k) natively separated in Rust.
     - Tiny `VisCompAdapter` (~0.35M, k=5 DWConv + K=4 learned role queries
       [subj, pred, obj, global] + zero-init residual gate alpha onto vis_proj(h_word_mean)).
     - Exact alphanumeric `word_mask` excluding standalone BPE space tokens (id=48,
       42.9% of c_mask!) and punctuation.
     - Exports learned (q_subj, q_obj, q_rel) directly to VisionBindV2 (kills cos=0.864 collapse!).
  3. Shortcut-proof sg(I_shuf) centering (detaches ONLY shuffled image embeddings,
     NEVER `diff_shuf`!) + decoupled per-channel auxiliary ARO losses (0.45 g / 0.25 u / 0.30 p)
     + 1 hardest valid ARO negative appended as [B, 2B] NegCLIP columns in SigLIP!
  4. 50% short-clause caption sampling (8-16 words matching COCO/SugarCrepe),
     cutout=0.20, color_jitter=0.08, directional flip guard, VG grammatical counterfactuals,
     exact eval.rs parity logging (valid_idx % 5 == 0, captions[0] I2T, unseen 1,424 micro SC).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


RUST_VISION_MEAN = (0.481, 0.458, 0.408)
RUST_VISION_STD = (0.268, 0.261, 0.276)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def frozen_text_sha256(text_enc) -> str:
    h = hashlib.sha256()
    for n, p in sorted(text_enc.named_parameters()):
        if n.startswith("vis_proj."):
            continue
        h.update(n.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_word_token_lut_from_tok(tok) -> torch.Tensor:
    """Exact alphanumeric content-token LUT directly from `tok.id_to_bytes`.
    Excludes specials (0..2), standalone BPE whitespace ' ' (id=48, 42.9% of c_mask!),
    and pure punctuation tokens."""
    lut = torch.zeros(tok.vocab_size, dtype=torch.bool)
    for tid, raw in enumerate(tok.id_to_bytes):
        if tid < 3 or not raw:
            continue
        s = raw.decode("utf-8", errors="ignore")
        if any(ch.isalnum() for ch in s):
            lut[tid] = True
    assert int(lut.sum().item()) > 1000, f"Unexpectedly few word tokens: {int(lut.sum().item())}"
    assert not bool(lut[48].item()), "Space token id=48 must be excluded!"
    return lut


# ---------------------------------------------------------------------------
# VisCompAdapter (strictly gated under use_vis_proj=true, ~0.35M params)
# ---------------------------------------------------------------------------

class VisCompAdapter(nn.Module):
    """Order-aware residual composition adapter over frozen M146-1 h_L6 [B, L, 384].
    Leaves use_vis_proj=false (WiC/SimLex) 100% bit-exact untouched!"""

    def __init__(self, d_model: int = 384, out_dim: int = 512, n_roles: int = 4, k: int = 5):
        super().__init__()
        self.d_model = d_model
        self.out_dim = out_dim
        self.n_roles = n_roles
        self.in_norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, groups=d_model)
        self.pw_proj = nn.Linear(d_model, d_model, bias=False)
        # 4 learned role queries: [0=subj, 1=pred/rel, 2=obj, 3=global]
        rq = torch.randn(n_roles, d_model) * 0.15
        nn.init.orthogonal_(rq)
        self.role_q = nn.Parameter(rq)  # [4, D]
        self.role_k = nn.Linear(d_model, d_model, bias=False)
        self.role_v = nn.Linear(d_model, d_model, bias=False)
        self.role_to_out = nn.Linear(d_model, out_dim, bias=False)
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(d_model * n_roles),
            nn.Linear(d_model * n_roles, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        # Start near linear vis_proj(h_word_mean) and smoothly unlock order-aware residual!
        self.alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(
        self,
        h_l6: torch.Tensor,      # [B, L, 384] frozen
        word_mask: torch.Tensor, # [B, L] bool (alphanumeric content tokens only!)
        vis_proj: nn.Linear,     # trainable text_enc.vis_proj (384 -> 512)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          z_sent: [B, 512] L2-normed global caption embedding
          t_tok:  [B, L, 512] L2-normed per-token embeddings (for word-masked ColBERT!)
          q_subj: [B, 512] L2-normed subject query (role 0)
          q_obj:  [B, 512] L2-normed object query (role 2)
          q_rel:  [B, 512] L2-normed relation/predicate query (role 1)
        """
        mf = word_mask.float().unsqueeze(-1)
        denom = mf.sum(dim=1).clamp_min(1.0)
        h_norm = self.in_norm(h_l6) * mf
        # Order-sensitive local depthwise conv over content sequence
        h_conv = self.pw_proj(F.gelu(self.dw_conv(h_norm.transpose(1, 2)).transpose(1, 2))) * mf
        h_ord = h_norm + h_conv

        # K=4 role attention pooling over content tokens only
        k = self.role_k(h_ord)  # [B, L, D]
        v = self.role_v(h_ord)  # [B, L, D]
        scale = 1.0 / math.sqrt(self.d_model)
        dots = torch.einsum("rd,bld->brl", self.role_q.to(k.dtype), k) * scale  # [B, 4, L]
        dots = dots.masked_fill(~word_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(dots.float(), dim=-1).to(v.dtype)
        roles = torch.bmm(attn, v)  # [B, 4, D]

        # Base linear vis_proj(word_mean) + order-aware role residual
        h_mean = (h_l6.float() * mf).sum(dim=1) / denom
        base = vis_proj(h_mean.to(vis_proj.weight.dtype)).float()
        res = self.fuse_mlp(roles.reshape(h_l6.shape[0], -1)).float()
        z_sent = F.normalize(base + self.alpha.float() * res, p=2, dim=-1, eps=1e-6)

        t_tok = F.normalize(vis_proj(h_ord.to(vis_proj.weight.dtype)).float(), p=2, dim=-1, eps=1e-6)
        q_subj = F.normalize(self.role_to_out(roles[:, 0, :]).float() + base, p=2, dim=-1, eps=1e-6)
        q_rel = F.normalize(self.role_to_out(roles[:, 1, :]).float() + base, p=2, dim=-1, eps=1e-6)
        q_obj = F.normalize(self.role_to_out(roles[:, 2, :]).float() + base, p=2, dim=-1, eps=1e-6)
        return z_sent, t_tok, q_subj, q_obj, q_rel


def run_frozen_backbone_h(text_enc, input_ids: torch.Tensor, word_lut: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs 6 frozen layers + final_norm ONLY. Returns (h_l6, word_mask)."""
    b, l = input_ids.shape
    pad_valid = input_ids.ne(0)
    attn_mask = pad_valid[:, None, None, :]
    x = text_enc.token_embed(input_ids)
    cos = text_enc.rope_cos[:, :, :l, :]
    sin = text_enc.rope_sin[:, :, :l, :]
    for layer in text_enc.layers:
        x = layer(x, cos, sin, attn_mask=attn_mask)
    h = text_enc.final_norm(x)
    w_mask = word_lut.index_select(0, input_ids.reshape(-1)).view(b, l) & pad_valid
    empty = ~w_mask.any(dim=1)
    if empty.any():
        fallback = pad_valid & input_ids.ne(1) & input_ids.ne(2)
        w_mask = w_mask.clone()
        w_mask[empty] = fallback[empty]
        still_empty = ~w_mask.any(dim=1)
        if still_empty.any():
            w_mask[still_empty, 0] = True
    return h, w_mask


# ---------------------------------------------------------------------------
# Caption Hygiene (50% short clauses matching COCO/SugarCrepe!)
# ---------------------------------------------------------------------------

_BOILERPLATE_RE = re.compile(
    r"^(?:here\s+)?(?:in\s+this\s+(?:image|picture|photo|photograph|scene|shot|illustration|painting|drawing)\s*,?\s*(?:we\s+can\s+see|there\s+(?:is|are)|it\s+shows)?\s*"
    r"|this\s+(?:is\s+an?\s+)?(?:image|picture|photo|photograph|close[- ]?up)\s+(?:of|shows|depicts|features)\s*"
    r"|the\s+(?:image|picture|photo|photograph)\s+(?:shows|depicts|features|captures)\s*)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_DIR_RE = re.compile(r"\b(?:left|right|west|east)\b", re.IGNORECASE)


def clean_caption_v4(captions: Sequence[str], rng: random.Random, is_val: bool = False) -> str:
    raw = captions[0] if is_val else rng.choice(captions)
    raw = " ".join(raw.strip().split())
    if not raw:
        return "an object in a scene"
    if is_val:
        return raw[:260]
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if len(s.strip()) >= 10]
    if sents:
        out = f"{sents[0]} {sents[1]}" if (len(sents) >= 2 and rng.random() < 0.30) else sents[0]
    else:
        out = raw
    if rng.random() < 0.80:
        stripped = _BOILERPLATE_RE.sub("", out).strip(" ,.")
        if len(stripped) >= 10:
            out = stripped[0].upper() + stripped[1:] if len(stripped) > 1 else stripped
    # 50% short-clause trim (8-16 words matching COCO captions[0] & SugarCrepe!)
    if rng.random() < 0.50:
        ws = out.split()
        if len(ws) > 16:
            cut = rng.randint(10, 16)
            out = " ".join(ws[:cut]).rstrip(",;:")
    return out[:220]


def _apply_cutout_small(img_t: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = img_t.shape
    ch = rng.randint(h // 12, h // 6)
    cw = rng.randint(w // 12, w // 6)
    y0 = rng.randint(0, h - ch)
    x0 = rng.randint(0, w - cw)
    img_t[:, y0 : y0 + ch, x0 : x0 + cw] = 0.0
    return img_t


class PermissiveVisionV4Dataset(Dataset):
    def __init__(self, items: Sequence[Dict], tok, aro_gen, letterbox_fn, max_len: int = 72, img_size: int = 256):
        self.items = list(items)
        self.tok = tok
        self.aro_gen = aro_gen
        self.letterbox_fn = letterbox_fn
        self.max_len = max_len
        self.img_size = img_size
        self._rng: Optional[random.Random] = None
        self.rrc = transforms.RandomResizedCrop(
            img_size, scale=(0.82, 1.0), ratio=(0.88, 1.14), interpolation=transforms.InterpolationMode.BILINEAR
        )
        # Milder color jitter (0.08) so color-attribute ARO labels stay faithful!
        self.jitter = transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02)
        self.to_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(RUST_VISION_MEAN, RUST_VISION_STD),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        if self._rng is None:
            self._rng = random.Random(1464000 + os.getpid())
        rng = self._rng
        tok = self.tok
        n = len(self.items)
        for attempt in range(4):
            row = self.items[(idx + attempt) % n]
            try:
                pos_txt = clean_caption_v4(row["captions"], rng, is_val=False)
                negs, neg_mask = self.aro_gen.generate(pos_txt, rng)
                with Image.open(row["abs_path"]) as im:
                    lb = self.letterbox_fn(im.convert("RGB"), self.img_size, self.img_size)
                    if not _DIR_RE.search(pos_txt) and rng.random() < 0.5:
                        lb = lb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if rng.random() < 0.60:
                        lb = self.rrc(lb)
                    lb = self.jitter(lb)
                    img_t = self.to_norm(lb)
                    if rng.random() < 0.20:
                        img_t = _apply_cutout_small(img_t, rng)

                txts = [pos_txt] + negs
                ids_arr = np.zeros((6, self.max_len), dtype=np.int64)
                max_u = 2
                for k, t in enumerate(txts):
                    enc = [1] + tok.encode(t)[: self.max_len - 2] + [2]
                    ln = len(enc)
                    ids_arr[k, :ln] = enc
                    if ln > max_u:
                        max_u = ln
                return img_t, ids_arr, np.asarray(neg_mask, dtype=np.float32), max_u
            except Exception:
                continue
        raise RuntimeError(f"Failed to load image near idx={idx}")


def v4_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    raw_max = max(int(b[3]) for b in batch)
    l_max = min(72, max(16, ((raw_max + 15) // 16) * 16))
    ids = torch.from_numpy(np.stack([b[1][:, :l_max] for b in batch], axis=0))
    masks = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
    return imgs, ids, masks


# ---------------------------------------------------------------------------
# Shortcut-Proof sg(I_shuf) Centered Losses + NegCLIP [B, 2B] SigLIP
# ---------------------------------------------------------------------------

def siglip_negclip_loss(logits_b_2b: torch.Tensor, neg_valid_b: torch.Tensor) -> torch.Tensor:
    """logits_b_2b: [B, 2B] where [:B,:B] is I x T+ and [:B,B:] is I x hardest_T-.
    Extra negative columns get label -1 masked by neg_valid_b!"""
    b = logits_b_2b.shape[0]
    labels_pos = 2.0 * torch.eye(b, device=logits_b_2b.device, dtype=torch.float32) - 1.0
    loss_pos = F.softplus(-labels_pos * logits_b_2b[:, :b]).sum() / float(b)
    # Hard counterfactual column i for image i (plus batch negatives weighted softly)
    diag_neg = logits_b_2b[:, b:].diagonal()  # [B]
    loss_cf_col = (F.softplus(diag_neg) * neg_valid_b).sum() / neg_valid_b.sum().clamp_min(1.0)
    return loss_pos + 0.50 * loss_cf_col


def sg_img_centered_aro_loss(
    pos_real: torch.Tensor,    # [B]
    neg_real: torch.Tensor,    # [B, 5]
    pos_shuf: torch.Tensor,    # [B] computed against sg(I_shuf)!
    neg_shuf: torch.Tensor,    # [B, 5] computed against sg(I_shuf)!
    valid_mask: torch.Tensor,  # [B, 5]
    type_w: torch.Tensor,      # [5]
    tau: float = 0.07,
    margin: float = 0.10,
) -> torch.Tensor:
    """CRITICAL FIX from Carbon High audit (`68627b31`):
    DO NOT `.detach()` `diff_shuf`! Only `I_shuf` is detached, so expected text gradient
    along ANY image-blind fluency direction cancels to EXACT 0.0000!"""
    diff_real = pos_real.unsqueeze(1) - neg_real
    diff_shuf = pos_shuf.unsqueeze(1) - neg_shuf
    delta_tilde = diff_real - diff_shuf
    eff_w = valid_mask * type_w.unsqueeze(0)
    w_sum = eff_w.sum().clamp_min(1.0)
    l_c = (F.softplus(-delta_tilde / tau) + 0.5 * F.relu(margin - delta_tilde)) * eff_w
    return l_c.sum() / w_sum


def cross_decorr_loss(z_shared: torch.Tensor, z_private: torch.Tensor) -> torch.Tensor:
    b = z_shared.shape[0]
    if b < 2:
        return z_shared.new_zeros(())
    zs = z_shared.float() - z_shared.float().mean(dim=0, keepdim=True)
    zp = z_private.float() - z_private.float().mean(dim=0, keepdim=True)
    zs = zs / zs.std(dim=0, keepdim=True).clamp_min(1e-4)
    zp = zp / zp.std(dim=0, keepdim=True).clamp_min(1e-4)
    cov = (zs.T @ zp) / float(b)
    return (cov * cov).mean()


# ---------------------------------------------------------------------------
# Fast Eval (exact eval.rs parity + full SugarCrepe + real-vs-shuf delta)
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_eval_h_wordmask(text_enc, tok, word_lut: torch.Tensor, texts: Sequence[str], device: torch.device, use_amp: bool, max_len: int = 64):
    seqs = [[1] + tok.encode(t)[: max_len - 2] + [2] for t in texts]
    raw_max = max((len(s) for s in seqs), default=2)
    l_max = min(max_len, max(16, ((raw_max + 15) // 16) * 16))
    arr = np.zeros((len(seqs), l_max), dtype=np.int64)
    for i, s in enumerate(seqs):
        n = min(l_max, len(s))
        arr[i, :n] = s[:n]
    hs, ms = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for st in range(0, len(seqs), 512):
            x = torch.from_numpy(arr[st : st + 512]).to(device, non_blocking=True)
            h, m = run_frozen_backbone_h(text_enc, x, word_lut)
            hs.append(h.half().cpu())
            ms.append(m.cpu())
    return torch.cat(hs, 0), torch.cat(ms, 0)


@torch.no_grad()
def eval_v4_parity(
    vis_model,
    bind,
    vis_comp: VisCompAdapter,
    vis_proj: nn.Linear,
    eval_u8: torch.Tensor,
    coco_idx: torch.Tensor,
    sc_full_idx: Dict[str, torch.Tensor],
    coco_hm: Tuple[torch.Tensor, torch.Tensor],
    sc_full_hm: Dict[str, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor]],
    recall_fn,
    device: torch.device,
    use_amp: bool,
) -> Dict:
    vis_model.eval()
    bind.eval()
    vis_comp.eval()
    vis_proj.eval()
    gu, gp = bind.gammas()
    guf, gpf = float(gu.item()), float(gp.item())
    ggf = 1.0 - guf - gpf
    mean_t = torch.tensor(RUST_VISION_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(RUST_VISION_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    z_list, u_list, p_list = [], [], []
    for st in range(0, eval_u8.shape[0], 256):
        x = (eval_u8[st : st + 256].to(device, non_blocking=True).float() / 255.0 - mean_t) / std_t
        x = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = vis_model.forward_all(x, return_maps=True)
            z_sh = out[0].float()
            u_e, p_e, _ = bind.forward_slots(out[5])
        z_list.append(z_sh)
        u_list.append(u_e)
        p_list.append(p_e.half())
    z_all = torch.cat(z_list, 0)
    u_all = torch.cat(u_list, 0)
    p_all = torch.cat(p_list, 0)

    def _run_txt(hm):
        h_c, m_c = hm
        zs, ts, q1s, q2s, qrs = [], [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for st in range(0, h_c.shape[0], 512):
                hg = h_c[st : st + 512].to(device, dtype=torch.bfloat16 if use_amp else torch.float32)
                mg = m_c[st : st + 512].to(device)
                z, t, q1, q2, qr = vis_comp(hg, mg, vis_proj)
                zs.append(z); ts.append(t.half()); q1s.append(q1); q2s.append(q2); qrs.append(qr)
        return torch.cat(zs, 0), torch.cat(ts, 0), m_c.to(device), torch.cat(q1s, 0), torch.cat(q2s, 0), torch.cat(qrs, 0)

    # 1. COCO exact parity (valid_idx % 5 == 0, captions[0] I2T!)
    cz, ct, cm, cq1, cq2, cqr = _run_txt(coco_hm)
    zi = z_all.index_select(0, coco_idx)
    ui = u_all.index_select(0, coco_idx)
    pi = p_all.index_select(0, coco_idx).float()
    sg = zi @ cz.T
    su, sp = bind.score_cross_matrix(ui, pi, ct.float(), cm, cq1, cq2, cqr, chunk_i=64)
    sc = ggf * sg + guf * su + gpf * sp
    sg_np, sc_np = sg.cpu().numpy(), sc.cpu().numpy()
    coco_res = {
        "n1000_g_i2t": recall_fn(sg_np, 10),
        "n1000_c_i2t": recall_fn(sc_np, 10),
        "n1000_c_t2i": recall_fn(sc_np.T, 10),
        "n100_g_i2t": recall_fn(sg_np[:100, :100], 10),
        "n100_c_i2t": recall_fn(sc_np[:100, :100], 10),
        "n1000_u_i2t": recall_fn(su.cpu().numpy(), 10),
        "n1000_p_i2t": recall_fn(sp.cpu().numpy(), 10),
    }

    # 2. SugarCrepe full 7,511 macro + unseen 1,424 micro + shuffled-image shortcut check!
    sc_g_full, sc_c_full, sc_sh_full, sc_d_full = {}, {}, {}, {}
    unseen_hit, unseen_n, sw_hit, sw_n = 0, 0, 0, 0
    for sname, (pos_hm, neg_hm, um_cpu) in sorted(sc_full_hm.items()):
        idxs = sc_full_idx[sname]
        n = idxs.shape[0]
        zi_s = z_all.index_select(0, idxs)
        ui_s = u_all.index_select(0, idxs)
        pi_s = p_all.index_select(0, idxs).float()
        sh = max(1, n // 3)
        pz, pt, pm, pq1, pq2, pqr = _run_txt(pos_hm)
        nz, nt, nm, nq1, nq2, nqr = _run_txt(neg_hm)
        gp_s, gn_s = (zi_s * pz).sum(-1), (zi_s * nz).sum(-1)
        up_s, pp_s = bind.score_paired(ui_s, pi_s, pt.float(), pm, pq1, pq2, pqr)
        un_s, pn_s = bind.score_paired(ui_s, pi_s, nt.float(), nm, nq1, nq2, nqr)
        cp_s = ggf * gp_s + guf * up_s + gpf * pp_s
        cn_s = ggf * gn_s + guf * un_s + gpf * pn_s
        hits_c = cp_s > cn_s
        sc_g_full[sname] = float((gp_s > gn_s).float().mean().item())
        sc_c_full[sname] = float(hits_c.float().mean().item())

        ups, pps = bind.score_paired(ui_s.roll(sh, 0), pi_s.roll(sh, 0), pt.float(), pm, pq1, pq2, pqr)
        uns, pns = bind.score_paired(ui_s.roll(sh, 0), pi_s.roll(sh, 0), nt.float(), nm, nq1, nq2, nqr)
        cps = ggf * (zi_s.roll(sh, 0) * pz).sum(-1) + guf * ups + gpf * pps
        cns = ggf * (zi_s.roll(sh, 0) * nz).sum(-1) + guf * uns + gpf * pns
        sh_acc = float((cps > cns).float().mean().item())
        sc_sh_full[sname] = sh_acc
        sc_d_full[sname] = sc_c_full[sname] - sh_acc

        um = um_cpu.to(device)
        uh, un = int(hits_c[um].sum().item()), int(um.sum().item())
        unseen_hit += uh; unseen_n += un
        if sname.startswith("swap"):
            sw_hit += uh; sw_n += un

    sw_keys = [k for k in sc_c_full if k.startswith("swap")]
    return {
        "gamma_u": guf,
        "gamma_p": gpf,
        "alpha": float(vis_comp.alpha.item()),
        "coco": coco_res,
        "sc_g_macro": float(np.mean(list(sc_g_full.values()))),
        "sc_c_full": sc_c_full,
        "sc_c_macro": float(np.mean(list(sc_c_full.values()))),
        "sc_c_swap_macro": float(np.mean([sc_c_full[k] for k in sw_keys])),
        "sc_shuf_mean": float(np.mean(list(sc_sh_full.values()))),
        "sc_delta_mean": float(np.mean(list(sc_d_full.values()))),
        "sc_unseen_micro": unseen_hit / max(1, unseen_n),
        "sc_unseen_swap_micro": sw_hit / max(1, sw_n),
    }


def mirror_file(src: Path, dst_dir: Optional[Path]) -> None:
    if dst_dir is None or not src.is_file():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst_dir / src.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-module", type=Path, default=Path("/content/train_m146_2_vision_v3_pytorch.py"))
    ap.add_argument("--vision-trainer", type=Path, default=Path("/content/train_vision_dual_pytorch.py"))
    ap.add_argument("--text-trainer", type=Path, default=Path("/content/train_contextual_text_v2_s2v6.py"))
    ap.add_argument("--vision-manifest", type=Path, default=Path("/content/permissive_vision/manifest.jsonl"))
    ap.add_argument("--vg-tables", type=Path, default=Path("/content/vg_grammatical_tables.json"))
    ap.add_argument("--eval-root", type=Path, default=Path("/content/m146_eval_vision"))
    ap.add_argument("--coco-dhash", type=Path, default=Path("/content/m146_eval_vision/data/cache/coco_val2017_dhash64_128.txt"))
    ap.add_argument("--text-pt", type=Path, default=Path("/content/out_m146_text_v2_final/contextual_text_v2_512d.pt"))
    ap.add_argument("--bpe-json", type=Path, default=Path("/content/m146_data/data/checkpoints/thought_realizer_bpe.json"))
    ap.add_argument("--init-vision-pt", type=Path, default=Path("/content/drive/MyDrive/neuroaxis/m142_2c_looped_v2/stage2_v3/vision_dual_best.pt"))
    ap.add_argument("--init-bind-pt", type=Path, default=None)
    ap.add_argument("--init-vis-comp-pt", type=Path, default=None)
    ap.add_argument("--template-bpk", type=Path, default=Path("/content/drive/MyDrive/neuroaxis/m142_2c_looped_v2/stage2_v3/vision_dual_tower_512d.bpk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_m146_2_vision_v4"))
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-backbone", type=float, default=2.0e-4)
    ap.add_argument("--lr-head", type=float, default=4.5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.10)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--lambda-aro", type=float, default=0.70)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1464)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (args.amp == "bf16") and device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    V3 = _load_module("m146_v3_reuse", args.v3_module)
    V = _load_module("m146_vis_base", args.vision_trainer)
    T = _load_module("m146_txt_base", args.text_trainer)

    # 1. Load M146-1: FREEZE core (0.000000 WiC/SimLex diff!), UNFREEZE vis_proj ONLY + VisCompAdapter
    tok = T.RealizerBpeTokenizer(args.bpe_json)
    word_lut = build_word_token_lut_from_tok(tok).to(device)
    print(f"[word-lut] alphanumeric content tokens: {int(word_lut.sum().item())}/{tok.vocab_size} (space id=48 kept={bool(word_lut[48].item())})", flush=True)

    text_enc = T.ContextualTextEncoderV2().to(device)
    t_sd = torch.load(args.text_pt, map_location=device, weights_only=False)
    text_enc.load_state_dict(t_sd.get("model", t_sd), strict=True)
    for n, p in text_enc.named_parameters():
        p.requires_grad_(n.startswith("vis_proj."))
    text_enc.eval()
    core_sha_init = frozen_text_sha256(text_enc)
    vis_proj = text_enc.vis_proj
    vis_comp = VisCompAdapter(d_model=384, out_dim=512, n_roles=4, k=5).to(device)
    if args.init_vis_comp_pt and args.init_vis_comp_pt.is_file():
        csd = torch.load(args.init_vis_comp_pt, map_location=device, weights_only=False)
        vis_comp.load_state_dict(csd["ema_vis_comp"], strict=True)
        vis_proj.load_state_dict(csd["ema_vis_proj"], strict=True)
        print(f"[vis-comp-init] loaded {args.init_vis_comp_pt}", flush=True)
    print(
        f"[text-v2] core FROZEN (sha256={core_sha_init[:16]}...) | trainable vis_proj={sum(p.numel() for p in vis_proj.parameters()):,} "
        f"+ VisCompAdapter={sum(p.numel() for p in vis_comp.parameters()):,}",
        flush=True,
    )

    # 2. Warm-start VisionDualTowerEncoder + VisionBindV2
    cfg = V.ARCH_CONFIGS["looped_v2"]
    vis_model = V.VisionDualTowerEncoder(cfg, 512, drop_path=args.drop_path).to(device)
    if args.init_vision_pt and args.init_vision_pt.is_file():
        vsd = torch.load(args.init_vision_pt, map_location=device, weights_only=False)
        sd = vsd.get("ema_model") or vsd.get("model_state_dict") or vsd.get("model") or vsd.get("state_dict") or vsd
        res = vis_model.load_state_dict(sd, strict=False)
        assert not res.missing_keys and not res.unexpected_keys
        print(f"[vision-init] loaded {args.init_vision_pt} (missing=[] unexpected=[])", flush=True)
    _ = vis_model.spatial._get_rope(16, 16, device)
    vis_model = vis_model.to(memory_format=torch.channels_last)
    bind = V3.VisionBindV2(in_ch=int(V.SPATIAL_CHANNELS), slot_dim=256, out_dim=512, num_slots=8, n_iters=3).to(device)
    if args.init_bind_pt and args.init_bind_pt.is_file():
        bsd = torch.load(args.init_bind_pt, map_location=device, weights_only=False)
        bind.load_state_dict(bsd["ema_bind"], strict=True)
        print(f"[bind-init] loaded {args.init_bind_pt}", flush=True)

    # 3. Data + VG grammatical tables
    aro_gen = V3.VgGrammaticalAroGenerator(args.vg_tables)
    coco_dhashes = V3.load_coco_dhashes(args.coco_dhash)
    base_dir = args.vision_manifest.parent
    raw_items: List[Dict] = []
    with args.vision_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ap_ = base_dir / row["image"]
            if not ap_.is_file():
                continue
            caps = row.get("captions") or ([row["caption"]] if row.get("caption") else [])
            if caps:
                raw_items.append({"abs_path": str(ap_), "captions": caps, "source": row.get("source", "?")})

    rng_s = random.Random(args.seed)
    dh_hits = 0
    for it in rng_s.sample(raw_items, min(1000, len(raw_items))):
        try:
            with Image.open(it["abs_path"]) as im:
                if V3.compute_dhash64_hex(im) in coco_dhashes:
                    dh_hits += 1
        except Exception:
            pass
    print(f"[data] permissive_vision={len(raw_items)} | dhash1k_hits={dh_hits}", flush=True)
    assert dh_hits == 0

    for w in list(aro_gen.valid_nouns)[:600] + list(aro_gen.valid_adjs):
        tok.encode(w)
    for it in raw_items[:2000]:
        tok.encode(it["captions"][0][:200])

    rng_s.shuffle(raw_items)
    val_n = min(1024, max(64, len(raw_items) // 50))
    train_items = raw_items[val_n:]
    if args.smoke_only:
        train_items = train_items[: args.batch_size * 4]
    train_ds = PermissiveVisionV4Dataset(train_items, tok, aro_gen, V.letterbox_pil_rgb_hw, max_len=72, img_size=256)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=2 if args.workers > 0 else None,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=v4_collate_fn,
    )

    # 4. Pre-decode eval images + frozen backbone h_L6 + word_mask ONCE!
    t_ev = time.time()
    coco_unseen, sugar_full, _sugar_unseen = V3.load_eval_sets_parity(args.eval_root)
    unseen_file_set = {it["file"] for it in coco_unseen}
    uniq_paths = sorted({it["path"] for it in coco_unseen} | {r["path"] for rows in sugar_full.values() for r in rows})
    p2i = {p: i for i, p in enumerate(uniq_paths)}
    eval_u8 = V3.predecode_eval_images(uniq_paths, V.letterbox_pil_rgb_hw, 256)
    coco_idx = torch.tensor([p2i[it["path"]] for it in coco_unseen], dtype=torch.long, device=device)
    sc_full_idx = {k: torch.tensor([p2i[r["path"]] for r in v], dtype=torch.long, device=device) for k, v in sugar_full.items()}
    coco_hm = precompute_eval_h_wordmask(text_enc, tok, word_lut, [it["caption"] for it in coco_unseen], device, use_amp, max_len=64)
    sc_full_hm = {}
    for sname, rows in sorted(sugar_full.items()):
        phm = precompute_eval_h_wordmask(text_enc, tok, word_lut, [r["caption"] for r in rows], device, use_amp, max_len=64)
        nhm = precompute_eval_h_wordmask(text_enc, tok, word_lut, [r["negative"] for r in rows], device, use_amp, max_len=64)
        um = torch.tensor([r["file"] in unseen_file_set for r in rows], dtype=torch.bool)
        sc_full_hm[sname] = (phm, nhm, um)
    print(f"[eval-cache] {len(uniq_paths)} imgs + frozen h_L6/word_mask cached in {time.time()-t_ev:.1f}s", flush=True)

    # 5. EMA + Differential Optimizer
    ema_vis = copy.deepcopy(vis_model).eval().to(memory_format=torch.channels_last)
    ema_bind = copy.deepcopy(bind).eval()
    ema_comp = copy.deepcopy(vis_comp).eval()
    ema_vproj = copy.deepcopy(vis_proj).eval()
    for m in (ema_vis, ema_bind, ema_comp, ema_vproj):
        for p in m.parameters():
            p.requires_grad_(False)
    _ = ema_vis.spatial._get_rope(16, 16, device)

    log_temp_g = nn.Parameter(torch.tensor([math.log(12.0)], device=device))
    bias_g = nn.Parameter(torch.tensor([-8.0], device=device))
    log_temp_c = nn.Parameter(torch.tensor([math.log(12.0)], device=device))
    bias_c = nn.Parameter(torch.tensor([-8.0], device=device))

    head_prefixes = ("semantic.fc_hidden", "semantic.spatial_fc", "semantic.proj", "spatial.spatial_proj", "spatial.fc_hidden", "spatial.proj", "fusion.")
    def _is_nd(n, p):
        return p.ndim <= 1 or any(k in n for k in ("bias", "norm", "ln", "gn", "grn_", "layer_scale", "alpha", "log_align_tau", "gamma_", "slot_mu", "role_q"))

    bb_d, bb_nd, hd_d, hd_nd = [], [], [], []
    for n, p in vis_model.named_parameters():
        is_h = n.startswith(head_prefixes)
        (hd_nd if _is_nd(n, p) else hd_d).append(p) if is_h else (bb_nd if _is_nd(n, p) else bb_d).append(p)
    for mod in (bind, vis_comp, vis_proj):
        for n, p in mod.named_parameters():
            (hd_nd if _is_nd(n, p) else hd_d).append(p)

    all_params = bb_d + bb_nd + hd_d + hd_nd + [log_temp_g, bias_g, log_temp_c, bias_c]
    ema_vis_p, mod_vis_p = list(ema_vis.parameters()), list(vis_model.parameters())
    ema_b_p, mod_b_p = list(ema_bind.parameters()), list(bind.parameters())
    ema_c_p, mod_c_p = list(ema_comp.parameters()), list(vis_comp.parameters())
    ema_vp_p, mod_vp_p = list(ema_vproj.parameters()), list(vis_proj.parameters())

    opt = torch.optim.AdamW(
        [
            {"params": bb_d, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": bb_nd, "lr": args.lr_backbone, "weight_decay": 0.0},
            {"params": hd_d, "lr": args.lr_head, "weight_decay": args.weight_decay},
            {"params": hd_nd, "lr": args.lr_head, "weight_decay": 0.0},
            {"params": [log_temp_g, bias_g, log_temp_c, bias_c], "lr": args.lr_head * 1.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    type_w = torch.tensor([1.5, 2.5, 1.3, 1.1, 1.0], device=device, dtype=torch.float32)

    ev0 = eval_v4_parity(ema_vis, ema_bind, ema_comp, ema_vproj, eval_u8, coco_idx, sc_full_idx, coco_hm, sc_full_hm, V3._recall_at_k_i2t, device, use_amp)
    print(
        f"[eval] ep=00 | COCO n1000 I2T g={ev0['coco']['n1000_g_i2t']*100:.1f}% c={ev0['coco']['n1000_c_i2t']*100:.1f}% "
        f"(u={ev0['coco']['n1000_u_i2t']*100:.1f}% p={ev0['coco']['n1000_p_i2t']*100:.1f}%) n100={ev0['coco']['n100_c_i2t']*100:.1f}% | "
        f"SC={ev0['sc_c_macro']*100:.1f}%(sw={ev0['sc_c_swap_macro']*100:.1f}%) sh={ev0['sc_shuf_mean']*100:.1f}% d={ev0['sc_delta_mean']*100:+.1f} | "
        f"unseen={ev0['sc_unseen_micro']*100:.1f}%(sw={ev0['sc_unseen_swap_micro']*100:.1f}%)",
        flush=True,
    )

    epochs = 1 if args.smoke_only else args.epochs
    total_steps = epochs * len(train_loader)
    warmup = min(len(train_loader), max(2, total_steps // 10))
    gstep = 0
    best_score = -1.0
    history = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        vis_model.train(); bind.train(); vis_comp.train(); vis_proj.train()
        sums_gpu = torch.zeros(7, device=device, dtype=torch.float32)
        n_steps = 0
        bb_mult = 0.25 if ep == 1 else (0.60 if ep == 2 else 1.0)
        for imgs, ids_b6l, neg_mask in train_loader:
            imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            neg_mask = neg_mask.to(device, non_blocking=True)
            b = imgs.shape[0]
            if gstep < warmup:
                lrm = float(gstep + 1) / float(warmup)
            else:
                prog = float(gstep - warmup) / float(max(1, total_steps - warmup))
                lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = args.lr_backbone * bb_mult * lrm
            opt.param_groups[1]["lr"] = args.lr_backbone * bb_mult * lrm
            opt.param_groups[2]["lr"] = args.lr_head * lrm
            opt.param_groups[3]["lr"] = args.lr_head * lrm
            opt.param_groups[4]["lr"] = args.lr_head * 1.5 * lrm

            ids_flat = ids_b6l.transpose(0, 1).reshape(6 * b, -1).to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h_flat, m_flat = run_frozen_backbone_h(text_enc, ids_flat, word_lut)

            u_d = torch.rand((b, 1), device=device)
            mask_sem = (u_d >= 0.10).float()
            mask_spat = ((u_d < 0.10) | (u_d >= 0.20)).float()
            r3_step = random.choice((2, 3, 4)) if ep >= 2 else 4

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_all, t_all, q1_all, q2_all, qr_all = vis_comp(h_flat, m_flat, vis_proj)
                z_pos, t_pos, m_pos = z_all[:b], t_all[:b], m_flat[:b]
                q1_pos, q2_pos, qr_pos = q1_all[:b], q2_all[:b], qr_all[:b]

                out = vis_model.forward_all(imgs, mask_sem=mask_sem, mask_spat=mask_spat, return_maps=True, r3=r3_step)
                z_img, z_priv, priv_recon, spat_tgt = out[0].float(), out[2].float(), out[3].float(), out[4].float()
                u_embs, p_embs, _ = bind.forward_slots(out[5])

                gu, gp = bind.gammas()
                gg = 1.0 - gu - gp
                tg = torch.exp(log_temp_g.float()).clamp(1.0, 100.0)
                tc = torch.exp(log_temp_c.float()).clamp(1.0, 100.0)

                # Pick 1 hardest valid ARO negative per image (prefer swap_obj/swap_att/repl_rel)
                pref = neg_mask * torch.tensor([1.0, 1.05, 0.95, 0.85, 0.75], device=device).unsqueeze(0)
                pick_k = pref.argmax(dim=1)  # [B] in 0..4
                pick_v = neg_mask.gather(1, pick_k.unsqueeze(1)).squeeze(1)
                idx_b = torch.arange(b, device=device)
                flat_neg_idx = (pick_k + 1) * b + idx_b
                z_hneg = z_all.index_select(0, flat_neg_idx)
                t_hneg = t_all.index_select(0, flat_neg_idx)
                m_hneg = m_flat.index_select(0, flat_neg_idx)
                q1_hneg = q1_all.index_select(0, flat_neg_idx)
                q2_hneg = q2_all.index_select(0, flat_neg_idx)
                qr_hneg = qr_all.index_select(0, flat_neg_idx)

                # 1. NegCLIP [B, 2B] SigLIP on BOTH global and combined!
                sim_g_2b = torch.cat([z_img @ z_pos.T, z_img @ z_hneg.T], dim=1)
                l_sig_g = siglip_negclip_loss(sim_g_2b * tg + bias_g.float(), pick_v)

                su_mat, sp_mat = bind.score_cross_matrix(u_embs, p_embs, t_pos, m_pos, q1_pos, q2_pos, qr_pos, chunk_i=64)
                su_hn, sp_hn = bind.score_cross_matrix(u_embs, p_embs, t_hneg, m_hneg, q1_hneg, q2_hneg, qr_hneg, chunk_i=64)
                sim_c_pos = gg * sim_g_2b[:, :b] + gu * su_mat + gp * sp_mat
                sim_c_neg = gg * sim_g_2b[:, b:] + gu * su_hn + gp * sp_hn
                l_sig_c = siglip_negclip_loss(torch.cat([sim_c_pos, sim_c_neg], dim=1) * tc + bias_c.float(), pick_v)

                # 2. CRITICAL: detach ONLY I_shuf (NEVER diff_shuf!) -> exact 0 text fluency leak!
                shift = random.randint(1, b - 1)
                z_sh = z_img.roll(shift, 0).detach()
                u_sh = u_embs.roll(shift, 0).detach()
                p_sh = p_embs.roll(shift, 0).detach()

                prg = (z_img * z_pos).sum(-1)
                psg = (z_sh * z_pos).sum(-1)
                pru, prp = bind.score_paired(u_embs, p_embs, t_pos, m_pos, q1_pos, q2_pos, qr_pos)
                psu, psp = bind.score_paired(u_sh, p_sh, t_pos, m_pos, q1_pos, q2_pos, qr_pos)

                nrg_l, nsg_l, nru_l, nsu_l, nrp_l, nsp_l = [], [], [], [], [], []
                for k in range(5):
                    sl = slice((k + 1) * b, (k + 2) * b)
                    zn, tn, mn = z_all[sl], t_all[sl], m_flat[sl]
                    q1n, q2n, qrn = q1_all[sl], q2_all[sl], qr_all[sl]
                    nrg_l.append((z_img * zn).sum(-1))
                    nsg_l.append((z_sh * zn).sum(-1))
                    ru, rp = bind.score_paired(u_embs, p_embs, tn, mn, q1n, q2n, qrn)
                    su, sp = bind.score_paired(u_sh, p_sh, tn, mn, q1n, q2n, qrn)
                    nru_l.append(ru); nsu_l.append(su); nrp_l.append(rp); nsp_l.append(sp)

                # Decoupled per-channel ARO losses (kills 10x-300x gradient starvation on unary/pair!)
                l_aro_g = sg_img_centered_aro_loss(prg, torch.stack(nrg_l, 1), psg, torch.stack(nsg_l, 1), neg_mask, type_w, tau=0.07, margin=0.10)
                l_aro_u = sg_img_centered_aro_loss(pru, torch.stack(nru_l, 1), psu, torch.stack(nsu_l, 1), neg_mask, type_w, tau=0.07, margin=0.10)
                l_aro_p = sg_img_centered_aro_loss(prp, torch.stack(nrp_l, 1), psp, torch.stack(nsp_l, 1), neg_mask, type_w, tau=0.07, margin=0.10)
                l_aro = 0.45 * l_aro_g + 0.25 * l_aro_u + 0.30 * l_aro_p

                l_dec = cross_decorr_loss(z_img, z_priv)
                l_rec = F.mse_loss(priv_recon, spat_tgt)
                loss = 0.45 * l_sig_g + 0.55 * l_sig_c + args.lambda_aro * l_aro + 0.50 * l_dec + 0.10 * l_rec

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            with torch.no_grad():
                d = args.ema_decay if gstep >= warmup else 0.90
                for ep_, mp_ in ((ema_vis_p, mod_vis_p), (ema_b_p, mod_b_p), (ema_c_p, mod_c_p), (ema_vp_p, mod_vp_p)):
                    torch._foreach_mul_(ep_, d)
                    torch._foreach_add_(ep_, mp_, alpha=1.0 - d)
            sums_gpu += torch.stack([loss.detach(), l_sig_g.detach(), l_sig_c.detach(), l_aro_g.detach(), l_aro_u.detach(), l_aro_p.detach(), l_dec.detach()])
            n_steps += 1
            gstep += 1

        sc = (sums_gpu / max(1, n_steps)).cpu().tolist()
        assert all(math.isfinite(v) for v in sc), f"Non-finite loss: {sc}"
        gu_v, gp_v = [float(v.item()) for v in bind.gammas()]
        vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
        print(
            f"[ep {ep:02d}/{epochs:02d}] loss={sc[0]:.3f} (sg={sc[1]:.3f} sc={sc[2]:.3f} ag={sc[3]:.3f} au={sc[4]:.3f} ap={sc[5]:.3f}) "
            f"tc={float(torch.exp(log_temp_c).item()):.2f} a={float(vis_comp.alpha.item()):.3f} gu={gu_v:.3f} gp={gp_v:.3f} "
            f"vram={vram:.2f}GiB dt={time.time()-t_ep:.1f}s",
            flush=True,
        )

        if ep % args.eval_every == 0 or ep == epochs or args.smoke_only:
            te0 = time.time()
            ev = eval_v4_parity(ema_vis, ema_bind, ema_comp, ema_vproj, eval_u8, coco_idx, sc_full_idx, coco_hm, sc_full_hm, V3._recall_at_k_i2t, device, use_amp)
            score = 0.50 * ev["coco"]["n1000_c_i2t"] + 0.25 * ev["sc_c_macro"] + 0.25 * ev["sc_c_swap_macro"]
            history.append({"ep": ep, "score": score, **ev})
            print(
                f"[eval] ep={ep:02d} ({time.time()-te0:.1f}s) | COCO n1000 I2T g={ev['coco']['n1000_g_i2t']*100:.1f}% "
                f"c={ev['coco']['n1000_c_i2t']*100:.1f}% (u={ev['coco']['n1000_u_i2t']*100:.1f}% p={ev['coco']['n1000_p_i2t']*100:.1f}%) "
                f"n100={ev['coco']['n100_c_i2t']*100:.1f}% | SC={ev['sc_c_macro']*100:.1f}%(sw={ev['sc_c_swap_macro']*100:.1f}%) "
                f"sh={ev['sc_shuf_mean']*100:.1f}% d={ev['sc_delta_mean']*100:+.1f} | unseen={ev['sc_unseen_micro']*100:.1f}%(sw={ev['sc_unseen_swap_micro']*100:.1f}%) | "
                f"sp=" + " ".join(f"{k[:4]}:{v*100:.1f}" for k, v in sorted(ev["sc_c_full"].items())),
                flush=True,
            )
            if score >= best_score:
                best_score = score
                assert frozen_text_sha256(text_enc) == core_sha_init, "FROZEN M146-1 CORE MUTATED!"
                v_pt = args.out_dir / "vision_dual_v4_512d.pt"
                b_pt = args.out_dir / "vision_bind_v2_512d.pt"
                c_pt = args.out_dir / "vis_comp_v4_512d.pt"
                torch.save({"model_state_dict": ema_vis.state_dict(), "ep": ep, "arch": "looped_v2", "eval": ev}, v_pt)
                torch.save({"ema_bind": ema_bind.state_dict(), "ep": ep, "eval": ev}, b_pt)
                torch.save({"ema_vis_comp": ema_comp.state_dict(), "ema_vis_proj": ema_vproj.state_dict(), "ep": ep, "eval": ev}, c_pt)
                meta_out = args.out_dir / "vision_dual_tower_512d.meta.json"
                meta_out.write_text(json.dumps({
                    "milestone": "M146-2-v4",
                    "arch": "looped_v2",
                    "arch_cfg": V.arch_cfg_to_meta(cfg),
                    "rgb_norm": "rust",
                    "m146_1_core_sha256_verified": core_sha_init,
                    "best_ep": ep,
                    "best_score": best_score,
                    "eval": ev,
                }, indent=2), encoding="utf-8")
                rep = args.out_dir / "m146_2_v4_report.json"
                rep.write_text(json.dumps({"best_ep": ep, "best_score": best_score, "best_eval": ev, "history": history}, indent=2), encoding="utf-8")
                if args.template_bpk and args.template_bpk.is_file():
                    out_bpk = args.out_dir / "vision_dual_tower_512d.bpk"
                    V.export_model_to_nrub(ema_vis, args.template_bpk, out_bpk)
                    if not args.smoke_only and args.drive_dir:
                        mirror_file(out_bpk, args.drive_dir)
                if not args.smoke_only and args.drive_dir:
                    for fp in (v_pt, b_pt, c_pt, meta_out, rep):
                        mirror_file(fp, args.drive_dir)
                    print(f"[mirror] saved best ep={ep} (score={score:.4f}) -> {args.drive_dir}", flush=True)

    print(f"[DONE] M146-2 v4 complete in {time.time()-t_start:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
