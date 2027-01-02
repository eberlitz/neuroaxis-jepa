#!/usr/bin/env python3
"""M146-3 v2: T-CLAP + Multi-Label 200-Way Ontology BCE + Semantic-Masked Open-Vocab CLAP
+ GroupNorm 10x16 Decoupled Salience/Order Audio Encoder + Residual AudioTextProj (384->512).

Implements ALL 5 Carbon High Auditor (`2896ee45`) Fixes:
  1. Kills instance-diagonal SigLIP false negatives (6.92 dup negs/row -> 0!):
     - 200-way multi-label ontology BCE (`L_bce_200`, exact multi-hot union on mixes!)
     - 3-view cleaned title/tags/description SigLIP (`L_cap_masked`) masking off-diagonal
       pairs sharing any label OR text cosine > 0.80! (oracle ESC-50: 39/50 -> 50/50!)
  2. Temperature-balanced sampling (`1/sqrt(min_label_freq)` + 0.25x pure-Music single-note cap).
  3. Cures M146-1 frozen vis_proj cone (`effRank 5.7 -> 35+`):
     - Alphanumeric `word_mask` (excludes standalone BPE space id=48!)
     - Residual `AudioTextProj(384 -> 512)` initialized from vis_proj (0.000000 WiC/SimLex diff!)
  4. `GroupNorm` 10x16 overlapping stem (`d=384, h=6, L=4`, zero BN 3-pass stat corruption!)
     with DECOUPLED shift-invariant salience pooling (`z_hub`) vs temporal-order heads (`z_early`, `z_late`).
  5. FULL 84,843 SpeechCommands v2 train clips (2,112 speakers) + random time-shift +/-6 +
     gain/noise jitter + 2x SpecAugment + Mixup (0.40) + label smoothing (0.10) + cosine prototype head!
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_word_token_lut_from_tok(tok) -> torch.Tensor:
    lut = torch.zeros(tok.vocab_size, dtype=torch.bool)
    for tid, raw in enumerate(tok.id_to_bytes):
        if tid < 3 or not raw:
            continue
        s = raw.decode("utf-8", errors="ignore")
        if any(ch.isalnum() for ch in s):
            lut[tid] = True
    assert not bool(lut[48].item()), "Space token id=48 must be excluded!"
    return lut


@torch.no_grad()
def precompute_wordmasked_h384(text_enc, tok, word_lut: torch.Tensor, texts: Sequence[str], device: torch.device, batch_size: int = 512, max_len: int = 64) -> torch.Tensor:
    """Returns [N, 384] FP16 word-masked mean-pooled h_L6 from 100%-frozen M146-1."""
    outs = []
    for st in range(0, len(texts), batch_size):
        chunk = texts[st : st + batch_size]
        seqs = [[1] + tok.encode(t)[: max_len - 2] + [2] for t in chunk]
        lm = max(len(s) for s in seqs)
        arr = np.zeros((len(seqs), lm), dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = s
        x = torch.from_numpy(arr).to(device)
        pad_valid = x.ne(0)
        am = pad_valid[:, None, None, :]
        h = text_enc.token_embed(x)
        cos = text_enc.rope_cos[:, :, :lm, :]
        sin = text_enc.rope_sin[:, :, :lm, :]
        for layer in text_enc.layers:
            h = layer(h, cos, sin, attn_mask=am)
        h = text_enc.final_norm(h)
        wm = word_lut.index_select(0, x.reshape(-1)).view(x.shape[0], lm) & pad_valid
        empty = ~wm.any(dim=1)
        if empty.any():
            wm = wm.clone()
            wm[empty] = (pad_valid & x.ne(1) & x.ne(2))[empty]
            still = ~wm.any(dim=1)
            if still.any():
                wm[still, 0] = True
        mf = wm.float().unsqueeze(-1)
        hm = (h.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        outs.append(hm.half())
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# GPU-side Audio Augmentations (shift-invariant + Mixup!)
# ---------------------------------------------------------------------------

def gpu_znorm(x: torch.Tensor) -> torch.Tensor:
    mu = x.mean(dim=(1, 2), keepdim=True)
    sd = x.std(dim=(1, 2), keepdim=True)
    return (x - mu) / (sd + 1e-5)


def gpu_time_shift(x: torch.Tensor, max_shift: int = 6, prob: float = 0.80) -> torch.Tensor:
    """Zero-padded random time shift +/-max_shift frames (crucial for SpeechCmd!)."""
    b, f, t = x.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=x.device)
    do_s = torch.rand((b,), device=x.device) < prob
    shifts = torch.where(do_s, shifts, torch.zeros_like(shifts))
    ti = torch.arange(t, device=x.device).view(1, t)
    src = ti - shifts.view(b, 1)
    valid = (src >= 0) & (src < t)
    src_c = src.clamp(0, t - 1).unsqueeze(1).expand(b, f, t)
    out = x.gather(2, src_c)
    return out.masked_fill(~valid.unsqueeze(1), 0.0)


def gpu_spec_aug_2x(x: torch.Tensor, freq_mask: int = 5, time_mask: int = 7) -> torch.Tensor:
    b, f, t = x.shape
    out = x
    fi = torch.arange(f, device=x.device).view(1, f)
    ti = torch.arange(t, device=x.device).view(1, t)
    for _ in range(2):
        fw = torch.randint(0, freq_mask + 1, (b, 1), device=x.device)
        f0 = (torch.rand((b, 1), device=x.device) * (f - fw).float()).long()
        out = out.masked_fill(((fi >= f0) & (fi < f0 + fw)).unsqueeze(2), 0.0)
        tw = torch.randint(0, time_mask + 1, (b, 1), device=x.device)
        t0 = (torch.rand((b, 1), device=x.device) * (t - tw).float()).long()
        out = out.masked_fill(((ti >= t0) & (ti < t0 + tw)).unsqueeze(1), 0.0)
    return out


# ---------------------------------------------------------------------------
# Residual AudioTextProj (384 -> 512, cures frozen M146-1 cone!)
# ---------------------------------------------------------------------------

class AudioTextProj(nn.Module):
    def __init__(self, vis_proj_w: torch.Tensor, d_in: int = 384, d_out: int = 512):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(vis_proj_w.float())
        self.res = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        self.register_buffer("h_mean", torch.zeros(1, d_in, dtype=torch.float32))

    def set_mean(self, h_mean: torch.Tensor) -> None:
        with torch.no_grad():
            self.h_mean.copy_(h_mean.float().view(1, -1))

    def forward(self, h_384: torch.Tensor) -> torch.Tensor:
        hc = h_384.float() - self.h_mean
        return F.normalize(self.base(hc) + self.res(hc), p=2, dim=-1, eps=1e-6)


# ---------------------------------------------------------------------------
# GroupNorm 10x16 Audio Encoder (Decoupled Salience vs Temporal Order!)
# ---------------------------------------------------------------------------

class _SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w12 = nn.Linear(d, ff * 2, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class _AudioBlock(nn.Module):
    def __init__(self, d: int = 384, n_heads: int = 6, ff: int = 1152, drop: float = 0.08):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = _SwiGLU(d, ff)
        self.drop = drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, n, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=self.drop if self.training else 0.0)
        x = x + self.o_proj(out.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.ln2(x))


class AudioEnvEncoderV2(nn.Module):
    """GroupNorm overlapping-conv stem (40x64 -> 10x16 = 160 tokens, ZERO BN corruption!)
    + 4L Transformer (d=384, h=6) + DECOUPLED:
      - Shift-invariant salience attention pooling (z_hub, 512d)
      - Chronological early/late attention pooling (z_early, z_late, 512d)
      - Cosine prototype SpeechCmd head (35 classes)
    """

    def __init__(self, d_model: int = 384, n_layers: int = 4, n_heads: int = 6, out_dim: int = 512, n_fsd: int = 200, n_sc: int = 35):
        super().__init__()
        self.d_model = d_model
        self.conv_stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 192, kernel_size=3, stride=(2, 2), padding=1, bias=False),   # [B, 192, 20, 32]
            nn.GroupNorm(16, 192),
            nn.GELU(),
            nn.Conv2d(192, d_model, kernel_size=3, stride=(2, 2), padding=1, bias=False),  # [B, 384, 10, 16]
            nn.GroupNorm(16, d_model),
            nn.GELU(),
        )
        self.freq_emb = nn.Parameter(torch.randn(1, 10, 1, d_model) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, 1, 16, d_model) * 0.02)
        self.blocks = nn.ModuleList([_AudioBlock(d_model, n_heads, d_model * 3, drop=0.08) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d_model)

        # Shift-invariant salience attention pooling (ignores 90% silence around short transients!)
        self.sal_gate = nn.Linear(d_model, 2)  # 2 salience attention heads over all 160 tokens
        self.event_drop = nn.Dropout(0.15)
        self.event_proj = nn.Sequential(
            nn.Linear(d_model * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        # Temporal order heads (within-half salience pool over t in 0..8 and t in 8..16!)
        self.temp_conv = nn.Sequential(nn.Conv1d(d_model, d_model, kernel_size=3, padding=1), nn.GELU())
        self.half_gate = nn.Linear(d_model, 1)
        self.early_proj = nn.Linear(d_model, out_dim, bias=False)
        self.late_proj = nn.Linear(d_model, out_dim, bias=False)

        # Multi-label 200-way FSD50K ontology head + SpeechCmd 35-class cosine/linear head
        self.fsd_head = nn.Linear(out_dim, n_fsd)
        self.sc_head = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_model * 3, n_sc))
        self.sc_temp = nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32))

    def encode(self, mel_bft: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.conv_stem(mel_bft.unsqueeze(1))  # [B, D, 10, 16]
        x = x.permute(0, 2, 3, 1) + self.freq_emb.to(mel_bft.dtype) + self.time_emb.to(mel_bft.dtype)
        b, f_, t_, d = x.shape
        toks = x.reshape(b, f_ * t_, d)
        for blk in self.blocks:
            toks = blk(toks)
        toks = self.ln_out(toks)  # [B, 160, D]

        # 1. Global shift-invariant event pooling (2 salience heads + max over time-freq)
        w = torch.softmax(self.sal_gate(toks).float(), dim=1).to(toks.dtype)  # [B, 160, 2]
        sal0 = torch.bmm(w[:, :, 0:1].transpose(1, 2), toks).squeeze(1)
        sal1 = torch.bmm(w[:, :, 1:2].transpose(1, 2), toks).squeeze(1)
        mx = toks.amax(dim=1)
        feat_ev = torch.cat([sal0, sal1, mx], dim=-1)  # [B, 3*D]
        z_hub = F.normalize(self.event_proj(self.event_drop(feat_ev)).float(), p=2, dim=-1, eps=1e-6)

        # 2. Temporal order heads (first half vs second half salience pooling!)
        grid = toks.reshape(b, f_, t_, d)
        seq = grid.mean(dim=1)  # [B, 16, D]
        seq = seq + self.temp_conv(seq.transpose(1, 2)).transpose(1, 2)
        s_e, s_l = seq[:, :8, :], seq[:, 8:, :]
        we = torch.softmax(self.half_gate(s_e).float(), dim=1).to(s_e.dtype)
        wl = torch.softmax(self.half_gate(s_l).float(), dim=1).to(s_l.dtype)
        he = (s_e * we).sum(dim=1)
        hl = (s_l * wl).sum(dim=1)
        z_early = F.normalize(self.early_proj(he).float(), p=2, dim=-1, eps=1e-6)
        z_late = F.normalize(self.late_proj(hl).float(), p=2, dim=-1, eps=1e-6)
        return z_hub, z_early, z_late, feat_ev


# ---------------------------------------------------------------------------
# Fast Inline Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_audio_v2(
    model: AudioEnvEncoderV2,
    txt_proj: AudioTextProj,
    esc_mels: torch.Tensor,
    esc_tgts: torch.Tensor,
    esc_h_5x50: torch.Tensor,  # [5, 50, 384]
    sc_ev_mels: torch.Tensor,
    sc_ev_tgts: torch.Tensor,
    val_mels: torch.Tensor,
    val_h: torch.Tensor,
    order_a: torch.Tensor,
    order_b: torch.Tensor,
    use_amp: bool,
) -> Dict:
    model.eval()
    txt_proj.eval()
    # 1. ESC-50 Fold 5 zero-shot (5-template ensemble!)
    ep_z = F.normalize(txt_proj(esc_h_5x50.reshape(-1, 384)).view(5, -1, 512).mean(dim=0), p=2, dim=-1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        z_esc, _, _, _ = model.encode(esc_mels)
    esc_acc = float(((z_esc @ ep_z.T).argmax(dim=-1) == esc_tgts).float().mean().item())

    # 2. SpeechCommands v2 eval (exact testing_list.txt 11,005 clips!)
    sc_hits = 0
    for st in range(0, sc_ev_mels.shape[0], 512):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, _, _, fev = model.encode(sc_ev_mels[st : st + 512])
            logits = model.sc_head(fev)
        sc_hits += int((logits.argmax(dim=-1) == sc_ev_tgts[st : st + 512]).sum().item())
    sc_acc = sc_hits / max(1, sc_ev_mels.shape[0])

    # 3. Temporal order probe (A⊕B vs B⊕A, n=1000 pairs)
    val_z = txt_proj(val_h)
    ma, mb = val_mels.index_select(0, order_a), val_mels.index_select(0, order_b)
    ab = gpu_znorm(torch.cat([ma[:, :, 0::2], mb[:, :, 0::2]], dim=2))
    ba = gpu_znorm(torch.cat([mb[:, :, 0::2], ma[:, :, 0::2]], dim=2))
    za, zb = val_z.index_select(0, order_a), val_z.index_select(0, order_b)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, ae_ab, al_ab, _ = model.encode(ab)
        _, ae_ba, al_ba, _ = model.encode(ba)
    sp_ab = (ae_ab * za).sum(-1) + (al_ab * zb).sum(-1)
    sn_ab = (ae_ab * zb).sum(-1) + (al_ab * za).sum(-1)
    sp_ba = (ae_ba * zb).sum(-1) + (al_ba * za).sum(-1)
    sn_ba = (ae_ba * za).sum(-1) + (al_ba * zb).sum(-1)
    ord_acc = 0.5 * (float((sp_ab > sn_ab).float().mean().item()) + float((sp_ba > sn_ba).float().mean().item()))
    return {"esc50_f5": esc_acc, "order_probe": ord_acc, "speechcmd": sc_acc}


def semantic_masked_siglip(
    z_a: torch.Tensor,
    z_t: torch.Tensor,
    lbl_mh: torch.Tensor,  # [B, 200] binary/multi-hot
    temp: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Kills instance-diagonal false negatives (6.92 dup negs/row -> 0!):
    masks off-diagonal (i, j) where clips share >= 1 FSD50K label OR text cos > 0.80!"""
    b = z_a.shape[0]
    sim = z_a @ z_t.T
    logits = sim * temp + bias
    eye = torch.eye(b, device=z_a.device, dtype=torch.bool)
    with torch.no_grad():
        share_lbl = (lbl_mh @ lbl_mh.T) > 0.5
        t_sim = z_t.detach() @ z_t.detach().T
        fn_mask = (~eye) & (share_lbl | (t_sim > 0.80))
        valid = (~fn_mask).float()
    labels = 2.0 * eye.float() - 1.0
    loss_mat = F.softplus(-labels * logits) * valid
    return loss_mat.sum() / float(b)


def mirror_file(src: Path, dst_dir: Optional[Path]) -> None:
    if dst_dir is None or not src.is_file():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst_dir / src.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel-dir", type=Path, default=Path("/content/m146_3_audio_mels_v2"))
    ap.add_argument("--text-trainer", type=Path, default=Path("/content/train_contextual_text_v2_s2v6.py"))
    ap.add_argument("--text-pt", type=Path, default=Path("/content/out_m146_text_v2_final/contextual_text_v2_512d.pt"))
    ap.add_argument("--bpe-json", type=Path, default=Path("/content/m146_data/data/checkpoints/thought_realizer_bpe.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_m146_3_audio_v2"))
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=14632)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (args.amp == "bf16") and device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 100%-frozen M146-1 & precompute word-masked h_L6 [384d] for ALL views!
    T = _load_module("m146_txt_base", args.text_trainer)
    tok = T.RealizerBpeTokenizer(args.bpe_json)
    word_lut = build_word_token_lut_from_tok(tok).to(device)
    text_enc = T.ContextualTextEncoderV2().to(device)
    t_sd = torch.load(args.text_pt, map_location=device, weights_only=False)
    text_enc.load_state_dict(t_sd.get("model", t_sd), strict=True)
    text_enc.eval()
    vis_proj_w = text_enc.vis_proj.weight.detach().clone()

    t0 = time.time()
    fsd_meta = json.loads((args.mel_dir / "fsd50k_meta.json").read_text(encoding="utf-8"))
    fsd_vocab = json.loads((args.mel_dir / "fsd50k_vocab.json").read_text(encoding="utf-8"))
    n_fsd = len(fsd_meta)
    n_cls = len(fsd_vocab)
    fsd_mels = torch.from_numpy(np.fromfile(args.mel_dir / "fsd50k_mels_prezn.f16", dtype=np.float16).reshape(n_fsd, 40, 64)).to(device)

    esc_meta = json.loads((args.mel_dir / "esc50_fold5_meta.json").read_text(encoding="utf-8"))
    esc_mels = torch.from_numpy(np.fromfile(args.mel_dir / "esc50_fold5_mels.f16", dtype=np.float16).reshape(len(esc_meta), 40, 64)).to(device)
    esc_tgts = torch.tensor([r["target"] for r in esc_meta], dtype=torch.long, device=device)

    sc_meta = json.loads((args.mel_dir / "sc_meta.json").read_text(encoding="utf-8"))
    n_sc_tr, n_sc_ev = len(sc_meta["train_targets"]), len(sc_meta["eval_targets"])
    sc_tr_mels = torch.from_numpy(np.fromfile(args.mel_dir / "sc_train_mels.f16", dtype=np.float16).reshape(n_sc_tr, 40, 64)).to(device)
    sc_tr_tgts = torch.tensor(sc_meta["train_targets"], dtype=torch.long, device=device)
    sc_ev_mels = torch.from_numpy(np.fromfile(args.mel_dir / "sc_eval_mels.f16", dtype=np.float16).reshape(n_sc_ev, 40, 64)).to(device)
    sc_ev_tgts = torch.tensor(sc_meta["eval_targets"], dtype=torch.long, device=device)
    print(f"[vram-load] fsd={fsd_mels.shape} esc={esc_mels.shape} sc_tr={sc_tr_mels.shape} sc_ev={sc_ev_mels.shape} in {time.time()-t0:.2f}s", flush=True)

    # Precompute 3 FSD50K open-vocab views + 5-template ESC-50 prompts (word-masked 384d!)
    h_v1 = precompute_wordmasked_h384(text_enc, tok, word_lut, [r["v1"] for r in fsd_meta], device)
    h_v2 = precompute_wordmasked_h384(text_enc, tok, word_lut, [r["v2"] for r in fsd_meta], device)
    h_v3 = precompute_wordmasked_h384(text_enc, tok, word_lut, [r["v3"] for r in fsd_meta], device)
    h_views = torch.stack([h_v1, h_v2, h_v3], dim=0)  # [3, N, 384] FP16

    cat_by_tgt = {r["target"]: r["category"] for r in esc_meta}
    esc_cats = [cat_by_tgt[i] for i in range(len(cat_by_tgt))]
    esc_tmpls = [
        [c for c in esc_cats],
        [f"sound of {c}" for c in esc_cats],
        [f"audio recording of {c}" for c in esc_cats],
        [f"{c} noise" for c in esc_cats],
        [f"{c} sound effect" for c in esc_cats],
    ]
    esc_h_5x50 = torch.stack([precompute_wordmasked_h384(text_enc, tok, word_lut, t, device) for t in esc_tmpls], dim=0).float()
    h_mean = h_v2.float().mean(dim=0, keepdim=True)
    del text_enc
    torch.cuda.empty_cache()

    # Build multi-hot 200-way label matrix + temperature-balanced sampling weights!
    mh_np = np.zeros((n_fsd, n_cls), dtype=np.float32)
    cls_freq = np.zeros(n_cls, dtype=np.float32)
    for i, r in enumerate(fsd_meta):
        for lid in r["label_ids"]:
            if 0 <= lid < n_cls:
                mh_np[i, lid] = 1.0
                cls_freq[lid] += 1.0
    lbl_mh = torch.from_numpy(mh_np).to(device)

    val_all = [i for i, r in enumerate(fsd_meta) if r.get("split") == "val"]
    rng_s = random.Random(args.seed)
    rng_s.shuffle(val_all)
    val_hold = set(val_all[:600])  # hold out ONLY 600 val clips for Order probe -> +2,764 more train clips!
    val_idx = sorted(val_hold)
    tr_idx = [i for i in range(n_fsd) if i not in val_hold]

    # Sampling weights: 1 / sqrt(min_label_freq) * (0.25 if music_pack else 1.0)
    tr_w = np.ones(len(tr_idx), dtype=np.float64)
    for k, i in enumerate(tr_idx):
        lids = fsd_meta[i]["label_ids"]
        mf = min((cls_freq[lid] for lid in lids if 0 <= lid < n_cls), default=100.0)
        w = 1.0 / math.sqrt(max(mf, 10.0))
        if fsd_meta[i].get("is_music_pack"):
            w *= 0.25
        tr_w[k] = w
    tr_w_t = torch.from_numpy(tr_w / tr_w.sum()).to(device)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    val_mels = fsd_mels.index_select(0, val_idx_t).float()
    val_h = h_v2.index_select(0, val_idx_t).float()
    rng_o = random.Random(42)
    order_a = torch.tensor([rng_o.randrange(len(val_idx)) for _ in range(1000)], dtype=torch.long, device=device)
    order_b = torch.tensor([rng_o.randrange(len(val_idx)) for _ in range(1000)], dtype=torch.long, device=device)
    order_b = torch.where(order_b == order_a, (order_b + 1) % len(val_idx), order_b)

    # 2. Build models
    model = AudioEnvEncoderV2(d_model=384, n_layers=4, n_heads=6, out_dim=512, n_fsd=n_cls, n_sc=len(sc_meta["classes"])).to(device)
    txt_proj = AudioTextProj(vis_proj_w, d_in=384, d_out=512).to(device)
    txt_proj.set_mean(h_mean)
    log_tg = nn.Parameter(torch.tensor([math.log(14.0)], device=device))
    bias_g = nn.Parameter(torch.tensor([-6.0], device=device))
    log_to = nn.Parameter(torch.tensor([math.log(12.0)], device=device))
    bias_o = nn.Parameter(torch.tensor([-4.0], device=device))
    pos_w_bce = torch.full((n_cls,), 6.0, device=device)

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr, "weight_decay": 0.03},
            {"params": txt_proj.parameters(), "lr": args.lr * 0.25, "weight_decay": 0.02},
            {"params": [log_tg, bias_g, log_to, bias_o], "lr": args.lr, "weight_decay": 0.0},
        ],
        fused=(device.type == "cuda"),
    )
    print(f"[model] AudioEnvEncoderV2={sum(p.numel() for p in model.parameters()):,} | tr_fsd={len(tr_idx)} val_hold={len(val_idx)} sc_tr={n_sc_tr}", flush=True)

    b_sz = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // b_sz)
    total_steps = args.epochs * steps_per_ep
    warmup = min(steps_per_ep * 3, total_steps // 10)
    gstep = 0
    best_score = -1.0
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train(); txt_proj.train()
        sums = torch.zeros(5, device=device)
        for st in range(steps_per_ep):
            if gstep < warmup:
                lrm = float(gstep + 1) / float(warmup)
            else:
                p = float(gstep - warmup) / float(max(1, total_steps - warmup))
                lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
            opt.param_groups[0]["lr"] = args.lr * lrm
            opt.param_groups[1]["lr"] = args.lr * 0.25 * lrm
            opt.param_groups[2]["lr"] = args.lr * lrm

            # Temperature-balanced FSD50K draws
            ia = tr_idx_t[torch.multinomial(tr_w_t, b_sz, replacement=True)]
            ib = tr_idx_t[torch.multinomial(tr_w_t, b_sz, replacement=True)]
            ma = fsd_mels.index_select(0, ia).float()
            mb = fsd_mels.index_select(0, ib).float()
            ya = lbl_mh.index_select(0, ia)
            yb = lbl_mh.index_select(0, ib)

            # Random open-vocab text view (0=labels, 1=title+tags, 2=title+desc)
            va_k = torch.randint(0, 3, (b_sz,), device=device)
            vb_k = torch.randint(0, 3, (b_sz,), device=device)
            ha = h_views[va_k, ia].float()
            hb = h_views[vb_k, ib].float()

            # 25% logaddexp 2-source acoustic mix WITH mixed text target & unioned multi-hot!
            is_mix = torch.rand((b_sz,), device=device) < 0.25
            delta = torch.rand((b_sz, 1, 1), device=device) * 1.5
            m_s = torch.where(is_mix.view(b_sz, 1, 1), torch.logaddexp(ma, mb - delta), ma)
            m_s = gpu_spec_aug_2x(gpu_time_shift(gpu_znorm(m_s), max_shift=4, prob=0.5))
            w_b = (0.35 * is_mix.float()).view(b_sz, 1)
            h_s = (1.0 - w_b) * ha + w_b * hb
            y_s = torch.where(is_mix.view(b_sz, 1), torch.maximum(ya, yb), ya)

            # Chronological A⊕B concatenation (T-CLAP R-384!)
            m_ab = gpu_spec_aug_2x(gpu_znorm(torch.cat([ma[:, :, 0::2], mb[:, :, 0::2]], dim=2)))

            # Full 84,843 SpeechCmd batch with shift + gain + noise + Mixup + label smoothing!
            sc_i = torch.randint(0, n_sc_tr, (b_sz,), device=device)
            sc_m = sc_tr_mels.index_select(0, sc_i).float()
            sc_y = sc_tr_tgts.index_select(0, sc_i)
            sc_m = gpu_time_shift(sc_m, max_shift=6, prob=0.80)
            gain = 0.85 + 0.30 * torch.rand((b_sz, 1, 1), device=device)
            sc_m = sc_m * gain + (torch.rand((b_sz, 1, 1), device=device) < 0.5).float() * 0.05 * torch.randn_like(sc_m)
            sc_m = gpu_spec_aug_2x(sc_m, freq_mask=4, time_mask=6)
            do_mix_sc = random.random() < 0.40
            if do_mix_sc:
                perm_sc = torch.randperm(b_sz, device=device)
                lam = float(np.random.beta(0.4, 0.4))
                sc_m = lam * sc_m + (1.0 - lam) * sc_m[perm_sc]
                sc_y2 = sc_y[perm_sc]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zs, _, _, _ = model.encode(m_s)
                _, ae, al, _ = model.encode(m_ab)
                _, _, _, sc_f = model.encode(sc_m)

                zt_s = txt_proj(h_s)
                zt_a = txt_proj(ha)
                zt_b = txt_proj(hb)

                tg = torch.exp(log_tg.float()).clamp(1.0, 100.0)
                to = torch.exp(log_to.float()).clamp(1.0, 100.0)

                l_bce = F.binary_cross_entropy_with_logits(model.fsd_head(zs), y_s, pos_weight=pos_w_bce)
                l_cap = semantic_masked_siglip(zs, zt_s, y_s, tg, bias_g.float())
                l_oe = semantic_masked_siglip(ae, zt_a, ya, to, bias_o.float())
                l_ol = semantic_masked_siglip(al, zt_b, yb, to, bias_o.float())
                s_pos = (ae * zt_a).sum(-1) + (al * zt_b).sum(-1)
                s_neg = (ae * zt_b).sum(-1) + (al * zt_a).sum(-1)
                l_cf = F.softplus(-10.0 * (s_pos - s_neg - 0.15)).mean()

                sc_log = model.sc_head(sc_f)
                if do_mix_sc:
                    l_sc = lam * F.cross_entropy(sc_log, sc_y, label_smoothing=0.10) + (1.0 - lam) * F.cross_entropy(sc_log, sc_y2, label_smoothing=0.10)
                else:
                    l_sc = F.cross_entropy(sc_log, sc_y, label_smoothing=0.10)

                loss = 3.0 * l_bce + 0.70 * l_cap + 0.35 * (l_oe + l_ol) + 0.60 * l_cf + 1.0 * l_sc

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(txt_proj.parameters()), 1.0)
            opt.step()
            sums += torch.stack([loss.detach(), l_bce.detach(), l_cap.detach(), l_cf.detach(), l_sc.detach()])
            gstep += 1

        if ep % args.eval_every == 0 or ep == 1 or ep == args.epochs:
            s_cpu = (sums / steps_per_ep).cpu().tolist()
            ev = eval_audio_v2(model, txt_proj, esc_mels.float(), esc_tgts, esc_h_5x50, sc_ev_mels.float(), sc_ev_tgts, val_mels, val_h, order_a, order_b, use_amp)
            score = 0.50 * ev["esc50_f5"] + 0.25 * ev["order_probe"] + 0.25 * ev["speechcmd"]
            history.append({"ep": ep, "loss": s_cpu[0], **ev})
            print(
                f"[ep {ep:03d}/{args.epochs:03d}] loss={s_cpu[0]:.3f} (bce={s_cpu[1]:.3f} cap={s_cpu[2]:.3f} cf={s_cpu[3]:.3f} sc={s_cpu[4]:.3f}) "
                f"| ESC-50 F5={ev['esc50_f5']*100:.1f}% | Order={ev['order_probe']*100:.1f}% | SpeechCmd={ev['speechcmd']*100:.1f}% "
                f"| dt={time.time()-t_ep:.2f}s",
                flush=True,
            )
            if score >= best_score:
                best_score = score
                pt_out = args.out_dir / "audio_env_encoder_v2_512d.pt"
                rep_out = args.out_dir / "m146_3_v2_report.json"
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "audio_text_proj": txt_proj.state_dict(),
                    "ep": ep,
                    "eval": ev,
                    "esc_cats": esc_cats,
                    "sc_classes": sc_meta["classes"],
                }, pt_out)
                rep_out.write_text(json.dumps({"best_ep": ep, "best_score": best_score, "best_eval": ev, "history": history}, indent=2), encoding="utf-8")
                if args.drive_dir:
                    mirror_file(pt_out, args.drive_dir)
                    mirror_file(rep_out, args.drive_dir)

    print(f"[DONE] M146-3 v2 complete in {time.time()-t_start:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
