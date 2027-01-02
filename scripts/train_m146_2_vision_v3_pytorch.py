#!/usr/bin/env python3
"""M146-2 v3: Direct Frozen-Hub ARO Vision (Warm-Start M142-2c s2v3 Looped ConvNeXt V2)
+ Token-Grounded Ordered-Pair VisionBindV2 on 100%-frozen M146-1 ContextualTextEncoderV2.

Fixes ALL 4 root causes audited by Carbon High (`M146-2 SugarCrepe & COCO Gap Auditor`):
  1. ZERO VisTextCompositionHead (3.16M free text params deleted!): aligns directly to
     frozen M146-1 z_txt = L2(vis_proj(mean_pool(h_L6))) and t_tok = L2(vis_proj(h_L6)).
     Zero hub rotation, 0.0000 M146-1 regression, exact Rust parity!
  2. Warm-start VisionDualTowerEncoder from promoted M142-2c s2v3 with differential LRs,
     restored l_decorr + l_sp_sem + drop_sem/drop_spat + adaptive r3 + gentle RRC/cutout.
  3. Token-grounded VisionBindV2 (orthogonal slot_mu + 18d Fourier coords):
     - Unary ColBERT Token-Slot MaxSim (zero trainable text params!)
     - Asymmetric Ordered Pair Binding (early/late entity queries q1, q2 -> a1, a2 -> p_ij)
     - Trained with FULL B x B cross-image SigLIP on S_comb + IMAGE-CENTERED ARO margin
       (any image-blind fluency vector cancels to exact 0.0000!).
  4. VG-verified (CC BY 4.0, coco_id==None) grammatical counterfactuals with per-sample
     validity masks (ZERO random-word swaps, ZERO boilerplate suffixes, ZERO sentence-initial
     "In"->"beside", boilerplate caption stripping, sync left/right flip guard).
  5. Exact eval.rs parity metrics logged every eval (valid_idx % 5 == 0, captions[0] I2T,
     unseen 1,424 / 740 micro-avg SugarCrepe) PLUS real-vs-shuffled delta!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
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


# ---------------------------------------------------------------------------
# dHash verification against COCO val2017 (zero leakage guard)
# ---------------------------------------------------------------------------

def load_coco_dhashes(path: Optional[Path]) -> set:
    hashes = set()
    if path is None or not path.is_file():
        return hashes
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip().split()
            if s:
                hashes.add(s[0].lower())
    return hashes


def compute_dhash64_hex(im: Image.Image) -> str:
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


# ---------------------------------------------------------------------------
# Caption Cleaning & VG-Verified Grammatical ARO Counterfactuals
# ---------------------------------------------------------------------------

_BOILERPLATE_RE = re.compile(
    r"^(?:here\s+)?(?:in\s+this\s+(?:image|picture|photo|photograph|scene|shot|illustration|painting|drawing)\s*,?\s*(?:we\s+can\s+see|there\s+(?:is|are)|it\s+shows)?\s*"
    r"|this\s+(?:is\s+an?\s+)?(?:image|picture|photo|photograph|close[- ]?up)\s+(?:of|shows|depicts|features)\s*"
    r"|the\s+(?:image|picture|photo|photograph)\s+(?:shows|depicts|features|captures)\s*)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_SPAN_RE = re.compile(r"\b[a-zA-Z]{3,16}\b")
_DIR_RE = re.compile(r"\b(?:left|right|west|east)\b", re.IGNORECASE)

REL_SWAP_MAP: Dict[str, List[str]] = {
    "sitting on top of": ["standing on", "under", "next to"],
    "standing on top of": ["sitting on", "under", "next to"],
    "on top of": ["under", "below", "next to"],
    "in front of": ["behind", "next to", "beside"],
    "leaning against": ["standing on", "behind", "next to"],
    "hanging from": ["lying on", "sitting on", "under"],
    "looking at": ["behind", "holding", "next to"],
    "walking on": ["sitting on", "standing on", "next to"],
    "sitting on": ["standing on", "under", "next to"],
    "standing on": ["sitting on", "under", "next to"],
    "lying on": ["standing on", "sitting on", "under"],
    "flying over": ["walking on", "under", "behind"],
    "jumping over": ["walking on", "under", "behind"],
    "next to": ["behind", "under", "on top of"],
    "underneath": ["on top of", "above", "beside"],
    "above": ["below", "under", "beside"],
    "below": ["above", "on top of", "beside"],
    "under": ["on top of", "above", "beside"],
    "behind": ["in front of", "next to", "under"],
    "inside": ["outside", "next to", "on top of"],
    "outside": ["inside", "behind", "under"],
    "beside": ["behind", "under", "on top of"],
    "near": ["behind", "under", "on top of"],
    "holding": ["looking at", "standing near", "behind"],
    "wearing": ["holding", "standing near", "next to"],
    "riding": ["standing next to", "walking near", "behind"],
    "chasing": ["behind", "looking at", "walking near"],
    "carrying": ["looking at", "behind", "under"],
    "touching": ["behind", "above", "under"],
    "with": ["without"],
    "without": ["with"],
}
# Note: bare "in"/"on" intentionally excluded from first-match blind replacement to avoid
# "In this image" -> "beside this image" and compound breakage.
_REL_SWAP_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(REL_SWAP_MAP, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _norm_w(w: str) -> str:
    w = w.lower()
    if w == "grey":
        return "gray"
    if w == "blond":
        return "blonde"
    return w


def clean_caption(captions: Sequence[str], rng: random.Random, is_val: bool = False) -> str:
    raw = captions[0] if is_val else rng.choice(captions)
    raw = " ".join(raw.strip().split())
    if not raw:
        return "an object in a scene"
    if is_val:
        return raw[:260]
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if len(s.strip()) >= 10]
    if sents:
        # Always include sentence 0 (primary foreground subjects!)
        if len(sents) >= 2 and rng.random() < 0.45:
            out = f"{sents[0]} {sents[1]}"
        else:
            out = sents[0]
    else:
        out = raw
    if rng.random() < 0.75:
        stripped = _BOILERPLATE_RE.sub("", out).strip(" ,.")
        if len(stripped) >= 12:
            out = stripped[0].upper() + stripped[1:] if len(stripped) > 1 else stripped
    return out[:240]


class VgGrammaticalAroGenerator:
    """Strictly grammatical VG-verified counterfactual generator with per-sample masks.
    Returns (5_neg_strings, 5_valid_mask_floats). Zero random-word fallbacks!"""

    def __init__(self, tables_path: Path):
        data = json.loads(tables_path.read_text(encoding="utf-8"))
        self.valid_nouns = set(data["valid_nouns"])
        self.valid_adjs = set(data["valid_adjs"])
        self.attr_groups: Dict[str, List[str]] = data["attr_groups"]
        self.attr_to_grp: Dict[str, str] = {
            a: g for g, vals in self.attr_groups.items() for a in vals
        }
        self.noun_to_attrs: Dict[str, Dict[str, List[str]]] = data["noun_to_attrs"]
        self.noun_to_alts: Dict[str, List[str]] = data["noun_to_alts"]
        self.pred_alts: Dict[str, List[str]] = data["pred_alts"]
        self._adj_noun_re = re.compile(
            r"\b(" + "|".join(re.escape(a) for a in sorted(self.valid_adjs | {"grey", "blond"}, key=len, reverse=True)) + r")\s+"
            r"([a-z]{3,16})\b",
            re.IGNORECASE,
        )

    def _match_case(self, src: str, dst: str) -> str:
        if src[:1].isupper():
            return dst[:1].upper() + dst[1:]
        return dst

    def generate(self, cap: str, rng: random.Random) -> Tuple[List[str], List[float]]:
        """5 slots: [swap_obj, swap_att, replace_rel, replace_att, replace_obj]."""
        negs = [cap, cap, cap, cap, cap]
        mask = [0.0, 0.0, 0.0, 0.0, 0.0]

        # All VG-verified noun hits in caption
        noun_hits = [
            m for m in _WORD_SPAN_RE.finditer(cap)
            if _norm_w(m.group(0)) in self.valid_nouns
        ]
        # 0. swap_obj: swap two distinct VG-verified noun heads (never verbs/pronouns!)
        uniq_nouns: List[re.Match] = []
        seen_n = set()
        for m in noun_hits:
            nw = _norm_w(m.group(0))
            if nw not in seen_n:
                uniq_nouns.append(m)
                seen_n.add(nw)
        if len(uniq_nouns) >= 2:
            i, j = sorted(rng.sample(range(len(uniq_nouns)), 2))
            m1, m2 = uniq_nouns[i], uniq_nouns[j]
            w1, w2 = m1.group(0), m2.group(0)
            negs[0] = (
                cap[: m1.start()] + self._match_case(w1, w2.lower())
                + cap[m1.end() : m2.start()] + self._match_case(w2, w1.lower())
                + cap[m2.end() :]
            )[:240]
            mask[0] = 1.0

        # 1. swap_att: swap two distinct (VG_adj, VG_noun) modifiers (normalize grey==gray)
        an_hits = [
            m for m in self._adj_noun_re.finditer(cap)
            if _norm_w(m.group(2)) in self.valid_nouns
        ]
        if len(an_hits) >= 2:
            pairs = [
                (a, b)
                for ii, a in enumerate(an_hits)
                for b in an_hits[ii + 1 :]
                if _norm_w(a.group(1)) != _norm_w(b.group(1))
                and _norm_w(a.group(2)) != _norm_w(b.group(2))
            ]
            if pairs:
                m1, m2 = rng.choice(pairs)
                a1, n1 = m1.group(1), m1.group(2)
                a2, n2 = m2.group(1), m2.group(2)
                negs[1] = (
                    cap[: m1.start()] + f"{self._match_case(a1, a2.lower())} {n1}"
                    + cap[m1.end() : m2.start()] + f"{self._match_case(a2, a1.lower())} {n2}"
                    + cap[m2.end() :]
                )[:240]
                mask[1] = 1.0

        # 2. replace_rel: multi-word spatial/action predicates strictly NOT sentence-initial
        rel_hits = [m for m in _REL_SWAP_RE.finditer(cap) if m.start() >= 4]
        if rel_hits:
            m = rng.choice(rel_hits)
            k = m.group(1).lower()
            alts = list(REL_SWAP_MAP.get(k, [])) + [p for p in self.pred_alts.get(k, []) if p != k]
            if alts:
                repl = self._match_case(m.group(1), rng.choice(alts))
                negs[2] = (cap[: m.start()] + repl + cap[m.end() :])[:240]
                mask[2] = 1.0

        # 3. replace_att: VG-verified same-group compatible adjective replacement (grey!=gray)
        if an_hits:
            m = rng.choice(an_hits)
            a_raw, n_raw = m.group(1), m.group(2)
            a_n, n_n = _norm_w(a_raw), _norm_w(n_raw)
            grp = self.attr_to_grp.get(a_n)
            pool: List[str] = []
            if grp and n_n in self.noun_to_attrs and grp in self.noun_to_attrs[n_n]:
                pool = [x for x in self.noun_to_attrs[n_n][grp] if x != a_n]
            if not pool and grp:
                pool = [x for x in self.attr_groups.get(grp, []) if x != a_n]
            if pool:
                repl = self._match_case(a_raw, rng.choice(pool))
                negs[3] = (cap[: m.start(1)] + repl + cap[m.end(1) :])[:240]
                mask[3] = 1.0

        # 4. replace_obj: VG-verified context-compatible noun replacement
        alt_hits = [m for m in noun_hits if _norm_w(m.group(0)) in self.noun_to_alts]
        if alt_hits:
            m = rng.choice(alt_hits)
            old_w = m.group(0)
            old_n = _norm_w(old_w)
            pool = [x for x in self.noun_to_alts[old_n] if x != old_n]
            if pool:
                repl = self._match_case(old_w, rng.choice(pool))
                negs[4] = (cap[: m.start()] + repl + cap[m.end() :])[:240]
                mask[4] = 1.0

        return negs, mask


# ---------------------------------------------------------------------------
# Frozen ContextualTextEncoderV2 Sentence + Token Projection (ZERO train params!)
# ---------------------------------------------------------------------------

def run_frozen_text_vis(text_enc, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs 6 frozen layers + final_norm + frozen vis_proj.
    Returns:
      z_sent: [B, 512] L2-normalized mean-pooled sentence vector (exact Rust parity!)
      t_tok:  [B, L, 512] L2-normalized token vectors
      c_mask: [B, L] bool content token mask
    """
    b, l = input_ids.shape
    pad_valid = input_ids.ne(0)
    attn_mask = pad_valid[:, None, None, :]
    x = text_enc.token_embed(input_ids)
    cos = text_enc.rope_cos[:, :, :l, :]
    sin = text_enc.rope_sin[:, :, :l, :]
    for layer in text_enc.layers:
        x = layer(x, cos, sin, attn_mask=attn_mask)
    h = text_enc.final_norm(x)
    c_mask = pad_valid & input_ids.ne(1) & input_ids.ne(2)
    empty_row = ~c_mask.any(dim=1)
    if empty_row.any():
        c_mask = c_mask.clone()
        c_mask[empty_row, 0] = True
    mf = c_mask.float().unsqueeze(-1)
    h_mean = (h.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
    z_sent = F.normalize(text_enc.vis_proj(h_mean.to(text_enc.vis_proj.weight.dtype)).float(), p=2, dim=-1, eps=1e-6)
    t_tok = F.normalize(text_enc.vis_proj(h.to(text_enc.vis_proj.weight.dtype)).float(), p=2, dim=-1, eps=1e-6)
    return z_sent, t_tok, c_mask


def build_role_queries(t_tok: torch.Tensor, c_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-parameter monotonic early/late entity queries (q1, q2) & relation vector (q_rel)
    from frozen t_tok [B, L, 512]. Swapping 'dog chasing cat' <-> 'cat chasing dog' swaps (q1, q2)!"""
    b, l, d = t_tok.shape
    pos = torch.arange(l, device=t_tok.device, dtype=torch.float32).unsqueeze(0).expand(b, l)
    mf = c_mask.float()
    cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
    # Relative position u in [0, 1] across valid content tokens
    cumsum = mf.cumsum(dim=1) - 0.5
    u = (cumsum / cnt).clamp(0.0, 1.0)
    w1 = mf * (1.0 - u).clamp_min(0.0) ** 2  # front-weighted entity 1
    w2 = mf * u.clamp_min(0.0) ** 2          # back-weighted entity 2
    wr = mf * (4.0 * u * (1.0 - u)).clamp_min(0.0)  # middle-weighted predicate/relation
    q1 = F.normalize((t_tok * w1.unsqueeze(-1)).sum(dim=1), p=2, dim=-1, eps=1e-6)
    q2 = F.normalize((t_tok * w2.unsqueeze(-1)).sum(dim=1), p=2, dim=-1, eps=1e-6)
    qr = F.normalize((t_tok * (0.5 * wr + 0.5 * mf).unsqueeze(-1)).sum(dim=1), p=2, dim=-1, eps=1e-6)
    return q1, q2, qr


# ---------------------------------------------------------------------------
# Token-Grounded VisionBindV2 (Orthogonal slots + 18d Fourier coords + pairs)
# ---------------------------------------------------------------------------

def _make_fourier_coords_18d(gh: int = 16, gw: int = 16) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, gh)
    xs = torch.linspace(-1.0, 1.0, gw)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    feats = [xx, yy]
    for f in (1.0, 2.0, 4.0, 8.0):
        feats.extend([torch.sin(math.pi * f * xx), torch.cos(math.pi * f * xx),
                      torch.sin(math.pi * f * yy), torch.cos(math.pi * f * yy)])
    return torch.stack(feats, dim=-1).reshape(1, gh * gw, 18)  # [1, 256, 18]


class VisionBindV2(nn.Module):
    """M=8 Slot Attention with orthogonal slot_mu + 18d multiscale Fourier coords.
    Outputs BOTH:
      - unary slots s_m [B, 8, 512] for ColBERT token-slot MaxSim
      - ordered pairs p_ij [B, 56, 512] for asymmetric (q1, q2, q_rel) binding
    """

    def __init__(self, in_ch: int = 320, slot_dim: int = 256, out_dim: int = 512, num_slots: int = 8, n_iters: int = 3, gh: int = 16, gw: int = 16):
        super().__init__()
        self.num_slots = num_slots
        self.n_iters = n_iters
        self.slot_dim = slot_dim
        self.in_norm = nn.LayerNorm(in_ch + 18)
        self.in_proj = nn.Linear(in_ch + 18, slot_dim)
        mu = torch.empty(num_slots, slot_dim)
        nn.init.orthogonal_(mu)
        self.slot_mu = nn.Parameter(mu.unsqueeze(0) * 0.5)
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.k_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.v_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.slot_norm = nn.LayerNorm(slot_dim)
        self.slot_gru = nn.GRUCell(slot_dim, slot_dim)
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, slot_dim * 2),
            nn.GELU(),
            nn.Linear(slot_dim * 2, slot_dim),
        )
        self.unary_proj = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, out_dim),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(slot_dim * 3 + 2, slot_dim * 2),
            nn.GELU(),
            nn.LayerNorm(slot_dim * 2),
            nn.Linear(slot_dim * 2, out_dim),
        )
        # Learnable clamped weights for (unary, pair) vs global
        self.gamma_u_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))   # -> ~0.225 in [0.10, 0.35]
        self.gamma_p_logit = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))  # -> ~0.106 in [0.05, 0.20]
        self.log_align_tau = nn.Parameter(torch.tensor(math.log(0.15), dtype=torch.float32))

        ii, jj = [], []
        for i in range(num_slots):
            for j in range(num_slots):
                if i != j:
                    ii.append(i)
                    jj.append(j)
        self.register_buffer("idx_i", torch.tensor(ii, dtype=torch.long), persistent=False)
        self.register_buffer("idx_j", torch.tensor(jj, dtype=torch.long), persistent=False)
        f18 = _make_fourier_coords_18d(gh, gw)
        self.register_buffer("coords_18d", f18, persistent=False)
        self.register_buffer("coords_xy", f18[..., :2].contiguous(), persistent=False)

    def gammas(self) -> Tuple[torch.Tensor, torch.Tensor]:
        gu = 0.10 + 0.25 * torch.sigmoid(self.gamma_u_logit.float())
        gp = 0.05 + 0.15 * torch.sigmoid(self.gamma_p_logit.float())
        return gu, gp

    def align_tau(self) -> torch.Tensor:
        return torch.exp(self.log_align_tau.float()).clamp(0.06, 0.35)

    def forward_slots(self, spatial_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          u_embs: [B, 8, 512] L2-normed unary slot vectors
          p_embs: [B, 56, 512] L2-normed ordered pair vectors
          xy:     [B, 8, 2] slot spatial centroids
        """
        b, _c, _gh, _gw = spatial_map.shape
        f18 = self.coords_18d.to(dtype=spatial_map.dtype).expand(b, -1, -1)
        cxy = self.coords_xy.to(dtype=spatial_map.dtype).expand(b, -1, -1)
        feat = spatial_map.flatten(2).transpose(1, 2)  # [B, 256, C]
        x = self.in_proj(self.in_norm(torch.cat([feat, f18], dim=-1)))
        k = self.k_proj(x)
        v = self.v_proj(x)
        scale = 1.0 / math.sqrt(self.slot_dim)

        slots = self.slot_mu.to(dtype=x.dtype).expand(b, -1, -1)
        attn_norm = None
        for _ in range(self.n_iters):
            slots_prev = slots
            q = self.q_proj(self.slot_norm(slots))
            dots = torch.bmm(q, k.transpose(1, 2)) * scale
            attn = dots.softmax(dim=1) + 1e-8
            attn_norm = attn / attn.sum(dim=-1, keepdim=True)
            upd = torch.bmm(attn_norm, v)
            slots_flat = self.slot_gru(
                upd.reshape(b * self.num_slots, self.slot_dim).float(),
                slots_prev.reshape(b * self.num_slots, self.slot_dim).float(),
            ).to(dtype=x.dtype)
            slots = slots_flat.reshape(b, self.num_slots, self.slot_dim)
            slots = slots + self.slot_mlp(slots)

        xy = torch.bmm(attn_norm, cxy)
        u_embs = F.normalize(self.unary_proj(slots).float(), p=2, dim=-1, eps=1e-6)
        si = slots.index_select(1, self.idx_i)
        sj = slots.index_select(1, self.idx_j)
        dxy = xy.index_select(1, self.idx_j) - xy.index_select(1, self.idx_i)
        p_embs = F.normalize(self.pair_mlp(torch.cat([si, sj, si - sj, dxy], dim=-1)).float(), p=2, dim=-1, eps=1e-6)
        return u_embs, p_embs, xy.float()

    def score_paired(
        self,
        u_embs: torch.Tensor,  # [B, M, D]
        p_embs: torch.Tensor,  # [B, M*(M-1), D]
        t_tok: torch.Tensor,   # [B, L, D]
        c_mask: torch.Tensor,  # [B, L] bool
        q1: torch.Tensor,      # [B, D]
        q2: torch.Tensor,      # [B, D]
        qr: torch.Tensor,      # [B, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact paired scoring (S_unary, S_pair) both shape [B]."""
        # Unary ColBERT MaxSim: mean over valid content tokens of max_m <s_m, t_tok_t>
        sim_tm = torch.bmm(t_tok.float(), u_embs.float().transpose(1, 2))  # [B, L, M]
        max_m = sim_tm.max(dim=-1).values  # [B, L]
        mf = c_mask.float()
        s_unary = (max_m * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)

        # Asymmetric ordered pair score
        tau = self.align_tau()
        a1 = torch.softmax(torch.bmm(u_embs.float(), q1.float().unsqueeze(-1)).squeeze(-1) / tau, dim=-1)  # [B, M]
        a2 = torch.softmax(torch.bmm(u_embs.float(), q2.float().unsqueeze(-1)).squeeze(-1) / tau, dim=-1)  # [B, M]
        w_ij = a1.index_select(1, self.idx_i) * a2.index_select(1, self.idx_j)  # [B, 56]
        w_ij = w_ij / w_ij.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pr_dot = torch.bmm(p_embs.float(), qr.float().unsqueeze(-1)).squeeze(-1)  # [B, 56]
        s_pair = (w_ij * pr_dot).sum(dim=-1)
        return s_unary, s_pair

    def score_cross_matrix(
        self,
        u_embs: torch.Tensor,   # [Bi, M, D]
        p_embs: torch.Tensor,   # [Bi, 56, D]
        t_tok: torch.Tensor,    # [Bt, L, D]
        c_mask: torch.Tensor,   # [Bt, L] bool
        q1: torch.Tensor,       # [Bt, D]
        q2: torch.Tensor,       # [Bt, D]
        qr: torch.Tensor,       # [Bt, D]
        chunk_i: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full [Bi, Bt] cross-image (S_unary, S_pair) matrices, chunked over Bi for low VRAM."""
        bi, m, d = u_embs.shape
        bt, l, _ = t_tok.shape
        su_out = torch.empty((bi, bt), device=u_embs.device, dtype=torch.float32)
        sp_out = torch.empty((bi, bt), device=u_embs.device, dtype=torch.float32)
        mf = c_mask.float()
        denom = mf.sum(dim=1).clamp_min(1.0)
        tau = self.align_tau()
        tf = t_tok.float()
        q1f, q2f, qrf = q1.float(), q2.float(), qr.float()

        for st in range(0, bi, chunk_i):
            en = min(st + chunk_i, bi)
            bc = en - st
            uc = u_embs[st:en].float()  # [bc, M, D]
            pc = p_embs[st:en].float()  # [bc, 56, D]
            # Unary MaxSim: [bc*M, D] @ [D, bt*L] -> [bc, M, bt, L] -> max over M
            dots = (uc.reshape(bc * m, d) @ tf.reshape(bt * l, d).T).view(bc, m, bt, l)
            max_m = dots.max(dim=1).values  # [bc, bt, L]
            su_out[st:en] = (max_m * mf.unsqueeze(0)).sum(dim=-1) / denom.unsqueeze(0)

            # Asymmetric pair: a1/a2 [bc, bt, M]
            a1 = torch.softmax((uc.reshape(bc * m, d) @ q1f.T).view(bc, m, bt).transpose(1, 2) / tau, dim=-1)
            a2 = torch.softmax((uc.reshape(bc * m, d) @ q2f.T).view(bc, m, bt).transpose(1, 2) / tau, dim=-1)
            w_ij = a1.index_select(2, self.idx_i) * a2.index_select(2, self.idx_j)  # [bc, bt, 56]
            w_ij = w_ij / w_ij.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            pr_dot = (pc.reshape(bc * 56, d) @ qrf.T).view(bc, 56, bt).transpose(1, 2)  # [bc, bt, 56]
            sp_out[st:en] = (w_ij * pr_dot).sum(dim=-1)
        return su_out, sp_out


# ---------------------------------------------------------------------------
# Dataset (Rust norm + letterbox + gentle RRC + directional flip guard)
# ---------------------------------------------------------------------------

def _apply_cutout(img_t: torch.Tensor, rng: random.Random) -> torch.Tensor:
    _, h, w = img_t.shape
    ch = rng.randint(h // 10, h // 5)
    cw = rng.randint(w // 10, w // 5)
    y0 = rng.randint(0, h - ch)
    x0 = rng.randint(0, w - cw)
    img_t[:, y0 : y0 + ch, x0 : x0 + cw] = 0.0
    return img_t


class PermissiveVisionV3Dataset(Dataset):
    def __init__(
        self,
        items: Sequence[Dict],
        tok,
        aro_gen: VgGrammaticalAroGenerator,
        letterbox_fn,
        max_len: int = 80,
        img_size: int = 256,
    ):
        self.items = list(items)
        self.tok = tok
        self.aro_gen = aro_gen
        self.letterbox_fn = letterbox_fn
        self.max_len = max_len
        self.img_size = img_size
        self._rng: Optional[random.Random] = None
        self.rrc = transforms.RandomResizedCrop(
            img_size, scale=(0.80, 1.0), ratio=(0.85, 1.18), interpolation=transforms.InterpolationMode.BILINEAR
        )
        self.jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03)
        self.to_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(RUST_VISION_MEAN, RUST_VISION_STD),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        if self._rng is None:
            self._rng = random.Random(1463000 + os.getpid())
        rng = self._rng
        tok = self.tok
        n = len(self.items)
        for attempt in range(4):
            row = self.items[(idx + attempt) % n]
            try:
                pos_txt = clean_caption(row["captions"], rng, is_val=False)
                negs, neg_mask = self.aro_gen.generate(pos_txt, rng)
                with Image.open(row["abs_path"]) as im:
                    rgb = im.convert("RGB")
                    lb = self.letterbox_fn(rgb, self.img_size, self.img_size)
                    # Only flip horizontally if caption has NO directional tokens!
                    if not _DIR_RE.search(pos_txt) and rng.random() < 0.5:
                        lb = lb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if rng.random() < 0.65:
                        lb = self.rrc(lb)
                    lb = self.jitter(lb)
                    img_t = self.to_norm(lb)
                    if rng.random() < 0.50:
                        img_t = _apply_cutout(img_t, rng)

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


def v3_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    raw_max = max(int(b[3]) for b in batch)
    l_max = min(80, max(16, ((raw_max + 15) // 16) * 16))
    ids = torch.from_numpy(np.stack([b[1][:, :l_max] for b in batch], axis=0))
    masks = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
    return imgs, ids, masks


# ---------------------------------------------------------------------------
# Exact eval.rs-Parity + Full SugarCrepe Eval (cached u8 images + frozen text!)
# ---------------------------------------------------------------------------

def _recall_at_k_i2t(sim: np.ndarray, k: int = 10) -> float:
    n = sim.shape[0]
    k_eff = min(k, sim.shape[1])
    hits = 0
    for i in range(n):
        topk = np.argpartition(-sim[i], k_eff - 1)[:k_eff]
        if i in topk:
            hits += 1
    return hits / max(n, 1)


def load_eval_sets_parity(eval_root: Path):
    """Loads BOTH eval.rs-exact unseen split (valid_idx % 5 == 0, captions[0] I2T)
    AND full SugarCrepe (7,511 pairs)."""
    coco_dir = eval_root / "data" / "eval" / "coco2017"
    caps_json = json.loads((coco_dir / "annotations" / "captions_val2017.json").read_text(encoding="utf-8"))
    id_to_file = {im["id"]: im["file_name"] for im in caps_json["images"]}
    caps_by_id: Dict[int, List[str]] = {}
    for ann in caps_json["annotations"]:
        caps_by_id.setdefault(ann["image_id"], []).append(ann["caption"].strip())

    # Exact valid_idx % 5 == 0 unseen split matching neural_encoders.rs:2519-2571
    coco_unseen = []
    unseen_files = set()
    valid_idx = 0
    for img_id in sorted(caps_by_id.keys()):
        fn = id_to_file.get(img_id)
        if not fn:
            continue
        p = coco_dir / "val2017" / fn
        if not p.is_file():
            continue
        if valid_idx % 5 == 0:
            coco_unseen.append({"id": img_id, "file": fn, "path": str(p), "caption": caps_by_id[img_id][0]})
            unseen_files.add(fn)
        valid_idx += 1

    sc_dir = eval_root / "data" / "eval" / "sugarcrepe"
    sugar_full: Dict[str, List[Dict]] = {}
    sugar_unseen: Dict[str, List[Dict]] = {}
    for sname in ("replace_obj", "replace_att", "replace_rel", "swap_obj", "swap_att", "add_obj", "add_att"):
        sp = sc_dir / f"{sname}.json"
        if not sp.is_file():
            continue
        raw = json.loads(sp.read_text(encoding="utf-8"))
        vals = raw.values() if isinstance(raw, dict) else raw
        rows_f, rows_u = [], []
        for obj in vals:
            fn = obj.get("filename") or obj.get("image")
            p = coco_dir / "val2017" / fn
            if p.is_file():
                rec = {"file": fn, "path": str(p), "caption": obj["caption"], "negative": obj["negative_caption"]}
                rows_f.append(rec)
                if fn in unseen_files:
                    rows_u.append(rec)
        sugar_full[sname] = rows_f
        sugar_unseen[sname] = rows_u
    return coco_unseen[:1000], sugar_full, sugar_unseen


def predecode_eval_images(paths: Sequence[str], letterbox_fn, img_size: int = 256) -> torch.Tensor:
    def _one(p: str) -> np.ndarray:
        with Image.open(p) as im:
            lb = letterbox_fn(im.convert("RGB"), img_size, img_size)
            return np.asarray(lb, dtype=np.uint8).transpose(2, 0, 1).copy()

    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(ex.map(_one, paths))
    return torch.from_numpy(np.stack(arrs, axis=0))


@torch.no_grad()
def precompute_frozen_eval_text(text_enc, tok, texts: Sequence[str], device: torch.device, use_amp: bool, max_len: int = 64):
    seqs = [[1] + tok.encode(t)[: max_len - 2] + [2] for t in texts]
    raw_max = max((len(s) for s in seqs), default=2)
    l_max = min(max_len, max(16, ((raw_max + 15) // 16) * 16))
    arr = np.zeros((len(seqs), l_max), dtype=np.int64)
    for i, s in enumerate(seqs):
        n = min(l_max, len(s))
        arr[i, :n] = s[:n]
    zs, ts, ms, q1s, q2s, qrs = [], [], [], [], [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for st in range(0, len(seqs), 512):
            x = torch.from_numpy(arr[st : st + 512]).to(device, non_blocking=True)
            z, t, m = run_frozen_text_vis(text_enc, x)
            q1, q2, qr = build_role_queries(t, m)
            zs.append(z.cpu())
            ts.append(t.half().cpu())
            ms.append(m.cpu())
            q1s.append(q1.cpu())
            q2s.append(q2.cpu())
            qrs.append(qr.cpu())
    return (
        torch.cat(zs, 0),
        torch.cat(ts, 0),
        torch.cat(ms, 0),
        torch.cat(q1s, 0),
        torch.cat(q2s, 0),
        torch.cat(qrs, 0),
    )


@torch.no_grad()
def eval_v3_parity(
    vis_model,
    bind: VisionBindV2,
    eval_u8: torch.Tensor,
    coco_idx: torch.Tensor,
    sc_full_idx: Dict[str, torch.Tensor],
    sc_unseen_idx: Dict[str, torch.Tensor],
    coco_txt,
    sc_full_txt: Dict,
    device: torch.device,
    use_amp: bool,
) -> Dict:
    vis_model.eval()
    bind.eval()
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

    # 1. COCO val2017 EXACT eval.rs parity (valid_idx % 5 == 0, captions[0] I2T!)
    cz, ct, cm, cq1, cq2, cqr = [t.to(device) for t in coco_txt]
    zi = z_all.index_select(0, coco_idx)
    ui = u_all.index_select(0, coco_idx)
    pi = p_all.index_select(0, coco_idx).float()
    sg = (zi @ cz.T)
    su, sp = bind.score_cross_matrix(ui, pi, ct.float(), cm, cq1, cq2, cqr, chunk_i=64)
    sc = ggf * sg + guf * su + gpf * sp
    sg_np = sg.cpu().numpy()
    sc_np = sc.cpu().numpy()

    coco_res = {
        "n1000_g_i2t": _recall_at_k_i2t(sg_np, 10),
        "n1000_g_t2i": _recall_at_k_i2t(sg_np.T, 10),
        "n1000_c_i2t": _recall_at_k_i2t(sc_np, 10),
        "n1000_c_t2i": _recall_at_k_i2t(sc_np.T, 10),
        "n100_g_i2t": _recall_at_k_i2t(sg_np[:100, :100], 10),
        "n100_c_i2t": _recall_at_k_i2t(sc_np[:100, :100], 10),
        "n100_c_t2i": _recall_at_k_i2t(sc_np[:100, :100].T, 10),
        "n1000_u_i2t": _recall_at_k_i2t(su.cpu().numpy(), 10),
        "n1000_p_i2t": _recall_at_k_i2t(sp.cpu().numpy(), 10),
    }

    # 2. SugarCrepe: full 7,511 macro + unseen 1,424 micro + real-vs-shuffled delta!
    sc_g_full, sc_c_full, sc_d_full = {}, {}, {}
    unseen_tot_hit, unseen_tot_n = 0, 0
    unseen_sw_hit, unseen_sw_n = 0, 0
    for sname, (pos_t, neg_t, unseen_mask_cpu) in sorted(sc_full_txt.items()):
        idxs = sc_full_idx[sname]
        n = idxs.shape[0]
        zi_s = z_all.index_select(0, idxs)
        ui_s = u_all.index_select(0, idxs)
        pi_s = p_all.index_select(0, idxs).float()
        shift = max(1, n // 3)
        zi_sh = zi_s.roll(shifts=shift, dims=0)
        ui_sh = ui_s.roll(shifts=shift, dims=0)
        pi_sh = pi_s.roll(shifts=shift, dims=0)

        pz, pt, pm, pq1, pq2, pqr = [t.to(device) for t in pos_t]
        nz, nt, nm, nq1, nq2, nqr = [t.to(device) for t in neg_t]

        gp_s = (zi_s * pz).sum(-1)
        gn_s = (zi_s * nz).sum(-1)
        up_s, pp_s = bind.score_paired(ui_s, pi_s, pt.float(), pm, pq1, pq2, pqr)
        un_s, pn_s = bind.score_paired(ui_s, pi_s, nt.float(), nm, nq1, nq2, nqr)
        cp_s = ggf * gp_s + guf * up_s + gpf * pp_s
        cn_s = ggf * gn_s + guf * un_s + gpf * pn_s
        hits_c = (cp_s > cn_s)
        sc_g_full[sname] = float((gp_s > gn_s).float().mean().item())
        sc_c_full[sname] = float(hits_c.float().mean().item())

        # Shuffled-image sanity check (shortcut must be ~50%, delta must be strongly +!)
        gps = (zi_sh * pz).sum(-1)
        gns = (zi_sh * nz).sum(-1)
        ups, pps = bind.score_paired(ui_sh, pi_sh, pt.float(), pm, pq1, pq2, pqr)
        uns, pns = bind.score_paired(ui_sh, pi_sh, nt.float(), nm, nq1, nq2, nqr)
        sh_acc = float(((ggf * gps + guf * ups + gpf * pps) > (ggf * gns + guf * uns + gpf * pns)).float().mean().item())
        sc_d_full[sname] = sc_c_full[sname] - sh_acc

        um = unseen_mask_cpu.to(device)
        uh = int(hits_c[um].sum().item())
        un = int(um.sum().item())
        unseen_tot_hit += uh
        unseen_tot_n += un
        if sname.startswith("swap"):
            unseen_sw_hit += uh
            unseen_sw_n += un

    sw_keys = [k for k in sc_c_full if k.startswith("swap")]
    return {
        "gamma_u": guf,
        "gamma_p": gpf,
        "align_tau": float(bind.align_tau().item()),
        "coco": coco_res,
        "sc_g_full": sc_g_full,
        "sc_c_full": sc_c_full,
        "sc_delta_full": sc_d_full,
        "sc_g_macro": float(np.mean(list(sc_g_full.values()))),
        "sc_c_macro": float(np.mean(list(sc_c_full.values()))),
        "sc_c_swap_macro": float(np.mean([sc_c_full[k] for k in sw_keys])),
        "sc_delta_mean": float(np.mean(list(sc_d_full.values()))),
        "sc_unseen_micro": unseen_tot_hit / max(1, unseen_tot_n),
        "sc_unseen_swap_micro": unseen_sw_hit / max(1, unseen_sw_n),
        "sc_unseen_n": unseen_tot_n,
    }


# ---------------------------------------------------------------------------
# Losses & Mirror
# ---------------------------------------------------------------------------

def siglip_loss_from_logits(logits: torch.Tensor) -> torch.Tensor:
    b = logits.shape[0]
    labels = 2.0 * torch.eye(b, device=logits.device, dtype=torch.float32) - 1.0
    return F.softplus(-labels * logits).sum() / float(b)


def img_centered_aro_loss(
    pos_real: torch.Tensor,  # [B]
    neg_real: torch.Tensor,  # [B, 5]
    pos_shuf: torch.Tensor,  # [B]
    neg_shuf: torch.Tensor,  # [B, 5]
    valid_mask: torch.Tensor,  # [B, 5]
    type_w: torch.Tensor,      # [5]
    tau: float = 0.08,
    margin: float = 0.12,
) -> torch.Tensor:
    """Mathematically zeroes any image-blind text-fluency shortcut!
    delta_tilde(b, k) = [S(I_b, T+) - S(I_b, T-)] - [S(I_pi(b), T+) - S(I_pi(b), T-)]"""
    diff_real = pos_real.unsqueeze(1) - neg_real
    diff_shuf = pos_shuf.unsqueeze(1) - neg_shuf
    delta_tilde = diff_real - diff_shuf.detach()
    # Combine centered (primary, shortcut-proof) + small real margin anchor
    eff_w = valid_mask * type_w.unsqueeze(0)
    w_sum = eff_w.sum().clamp_min(1.0)
    l_cent = (F.softplus(-delta_tilde / tau) + 0.5 * F.relu(margin - delta_tilde)) * eff_w
    return l_cent.sum() / w_sum


def decorr_loss(z_shared: torch.Tensor, z_private: torch.Tensor) -> torch.Tensor:
    b = z_shared.shape[0]
    if b < 2:
        return z_shared.new_zeros(())
    zs = z_shared.float() - z_shared.float().mean(dim=0, keepdim=True)
    zp = z_private.float() - z_private.float().mean(dim=0, keepdim=True)
    zs = zs / zs.std(dim=0, keepdim=True).clamp_min(1e-4)
    zp = zp / zp.std(dim=0, keepdim=True).clamp_min(1e-4)
    cov = (zs.T @ zp) / float(b)
    return (cov * cov).mean()


def mirror_file(src: Path, dst_dir: Optional[Path]) -> None:
    if dst_dir is None or not src.is_file():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir / (src.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst_dir / src.name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-trainer", type=Path, default=Path("/content/train_vision_dual_pytorch.py"))
    ap.add_argument("--text-trainer", type=Path, default=Path("/content/train_contextual_text_v2_s2v6.py"))
    ap.add_argument("--vision-manifest", type=Path, default=Path("/content/permissive_vision/manifest.jsonl"))
    ap.add_argument("--vg-tables", type=Path, default=Path("/content/vg_grammatical_tables.json"))
    ap.add_argument("--eval-root", type=Path, default=Path("/content/m146_eval_vision"))
    ap.add_argument("--coco-dhash", type=Path, default=Path("/content/m146_eval_vision/data/cache/coco_val2017_dhash64_128.txt"))
    ap.add_argument("--text-pt", type=Path, default=Path("/content/out_m146_text_v2_final/contextual_text_v2_512d.pt"))
    ap.add_argument("--bpe-json", type=Path, default=Path("/content/m146_data/data/checkpoints/thought_realizer_bpe.json"))
    ap.add_argument("--init-vision-bpk", type=Path, default=Path("/content/drive/MyDrive/neuroaxis/m142_2c_looped_v2/stage2_v3/vision_dual_tower_512d.bpk"))
    ap.add_argument("--init-vision-pt", type=Path, default=None)
    ap.add_argument("--template-bpk", type=Path, default=Path("/content/drive/MyDrive/neuroaxis/m142_2c_looped_v2/stage2_v3/vision_dual_tower_512d.bpk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_m146_2_vision_v3"))
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-4)
    ap.add_argument("--lr-head", type=float, default=4.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.10)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--lambda-aro", type=float, default=0.60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1463)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (args.amp == "bf16") and device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    V = _load_module("m146_vis_base", args.vision_trainer)
    T = _load_module("m146_txt_base", args.text_trainer)

    # 1. Load 100%-FROZEN M146-1 ContextualTextEncoderV2 (ZERO trainable text params!)
    tok = T.RealizerBpeTokenizer(args.bpe_json)
    text_enc = T.ContextualTextEncoderV2().to(device)
    t_sd = torch.load(args.text_pt, map_location=device, weights_only=False)
    text_enc.load_state_dict(t_sd.get("model", t_sd), strict=True)
    text_enc.eval()
    for p in text_enc.parameters():
        p.requires_grad_(False)
    print("[text-v2] 100% FROZEN (ZERO trainable text params! Exact Rust vis_proj parity)", flush=True)

    # 2. Warm-start VisionDualTowerEncoder (M142-2c s2v3) + VisionBindV2
    cfg = V.ARCH_CONFIGS["looped_v2"]
    vis_model = V.VisionDualTowerEncoder(cfg, 512, drop_path=args.drop_path).to(device)
    if args.init_vision_pt and args.init_vision_pt.is_file():
        vsd = torch.load(args.init_vision_pt, map_location=device, weights_only=False)
        sd = vsd.get("ema_model") or vsd.get("model_state_dict") or vsd.get("model") or vsd.get("state_dict") or vsd
        res = vis_model.load_state_dict(sd, strict=False)
        print(f"[vision-init-pt] {args.init_vision_pt} | missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)}", flush=True)
        assert not res.missing_keys and not res.unexpected_keys
    elif args.init_vision_bpk and args.init_vision_bpk.is_file():
        V.load_model_from_nrub(vis_model, args.init_vision_bpk)
        print(f"[vision-init-bpk] Warm-started M142-2c s2v3 from {args.init_vision_bpk}", flush=True)
    else:
        print("[vision-init] WARNING: scratch init!", flush=True)

    _ = vis_model.spatial._get_rope(16, 16, device)
    vis_model = vis_model.to(memory_format=torch.channels_last)
    bind = VisionBindV2(in_ch=int(V.SPATIAL_CHANNELS), slot_dim=256, out_dim=512, num_slots=8, n_iters=3).to(device)
    print(
        f"[models] VisionDualTower={sum(p.numel() for p in vis_model.parameters()):,} "
        f"| VisionBindV2={sum(p.numel() for p in bind.parameters()):,} | B={args.batch_size} | amp={use_amp}",
        flush=True,
    )

    # 3. Load VG grammatical tables + permissive vision manifest (0 COCO val2017 dHash overlap)
    aro_gen = VgGrammaticalAroGenerator(args.vg_tables)
    coco_dhashes = load_coco_dhashes(args.coco_dhash)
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
    dhash_hits = 0
    for it in rng_s.sample(raw_items, min(1000, len(raw_items))):
        try:
            with Image.open(it["abs_path"]) as im:
                if compute_dhash64_hex(im) in coco_dhashes:
                    dhash_hits += 1
        except Exception:
            pass
    print(f"[data] permissive_vision={len(raw_items)} | dhash1k_hits={dhash_hits}", flush=True)
    assert dhash_hits == 0

    # Pre-warm BPE chunk cache before fork
    t_w = time.time()
    for w in list(aro_gen.valid_nouns)[:600] + list(aro_gen.valid_adjs):
        tok.encode(w)
    for it in raw_items[:2000]:
        tok.encode(it["captions"][0][:220])
    print(f"[bpe] pre-warmed ({len(getattr(tok, '_chunk_cache', {}))} entries) in {time.time()-t_w:.2f}s", flush=True)

    # Audit ARO grammar yield on 500 samples
    rng_demo = random.Random(11)
    mask_sums = np.zeros(5, dtype=np.float64)
    for ii in range(min(500, len(raw_items))):
        pos = clean_caption(raw_items[ii]["captions"], rng_demo, is_val=False)
        negs, mk = aro_gen.generate(pos, rng_demo)
        mask_sums += np.asarray(mk)
        if ii < 4:
            print(f"[aro-{ii}] mk={mk} POS: {pos[:85]}", flush=True)
            for k, lbl in enumerate(("SWO", "SWA", "RRL", "RAT", "ROB")):
                if mk[k] > 0:
                    print(f"    {lbl}: {negs[k][:95]}", flush=True)
    print("[aro-yield/500]", dict(zip(("swap_obj", "swap_att", "repl_rel", "repl_att", "repl_obj"), (mask_sums / 500.0).round(3).tolist())), flush=True)

    rng_s.shuffle(raw_items)
    val_n = min(1024, max(64, len(raw_items) // 50))
    train_items = raw_items[val_n:]
    if args.smoke_only:
        train_items = train_items[: args.batch_size * 4]

    train_ds = PermissiveVisionV3Dataset(train_items, tok=tok, aro_gen=aro_gen, letterbox_fn=V.letterbox_pil_rgb_hw, max_len=80, img_size=256)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=2 if args.workers > 0 else None,
        persistent_workers=args.workers > 0,
        drop_last=True,
        collate_fn=v3_collate_fn,
    )

    # 4. Pre-decode eval images + frozen eval text vectors ONCE
    t_ev = time.time()
    coco_unseen, sugar_full, sugar_unseen = load_eval_sets_parity(args.eval_root)
    unseen_file_set = {it["file"] for it in coco_unseen}
    uniq_paths = sorted({it["path"] for it in coco_unseen} | {r["path"] for rows in sugar_full.values() for r in rows})
    p2i = {p: i for i, p in enumerate(uniq_paths)}
    eval_u8 = predecode_eval_images(uniq_paths, V.letterbox_pil_rgb_hw, 256)
    coco_idx = torch.tensor([p2i[it["path"]] for it in coco_unseen], dtype=torch.long, device=device)
    sc_full_idx = {k: torch.tensor([p2i[r["path"]] for r in v], dtype=torch.long, device=device) for k, v in sugar_full.items()}
    sc_unseen_idx = {k: torch.tensor([p2i[r["path"]] for r in v], dtype=torch.long, device=device) for k, v in sugar_unseen.items()}

    coco_txt = precompute_frozen_eval_text(text_enc, tok, [it["caption"] for it in coco_unseen], device, use_amp, max_len=64)
    sc_full_txt = {}
    for sname, rows in sorted(sugar_full.items()):
        pt = precompute_frozen_eval_text(text_enc, tok, [r["caption"] for r in rows], device, use_amp, max_len=64)
        nt = precompute_frozen_eval_text(text_enc, tok, [r["negative"] for r in rows], device, use_amp, max_len=64)
        um = torch.tensor([r["file"] in unseen_file_set for r in rows], dtype=torch.bool)
        sc_full_txt[sname] = (pt, nt, um)
    print(f"[eval-cache] {len(uniq_paths)} imgs ({eval_u8.numel()/1024**2:.1f} MiB) + frozen text (COCO={len(coco_unseen)} exact valid%5==0) in {time.time()-t_ev:.1f}s", flush=True)

    # 5. EMA + Differential LR Optimizer (fused=True)
    ema_vis = copy.deepcopy(vis_model).eval().to(memory_format=torch.channels_last)
    ema_bind = copy.deepcopy(bind).eval()
    for m in (ema_vis, ema_bind):
        for p in m.parameters():
            p.requires_grad_(False)
    _ = ema_vis.spatial._get_rope(16, 16, device)

    log_temp_g = nn.Parameter(torch.tensor([math.log(12.0)], device=device))
    bias_g = nn.Parameter(torch.tensor([-8.0], device=device))
    log_temp_c = nn.Parameter(torch.tensor([math.log(12.0)], device=device))
    bias_c = nn.Parameter(torch.tensor([-8.0], device=device))

    head_prefixes = ("semantic.fc_hidden", "semantic.spatial_fc", "semantic.proj", "spatial.spatial_proj", "spatial.fc_hidden", "spatial.proj", "fusion.")
    def _is_no_decay(name: str, p: torch.Tensor) -> bool:
        if p.ndim <= 1:
            return True
        return any(k in name for k in ("bias", "norm", "ln", "gn", "grn_", "layer_scale", "alpha_raw", "log_align_tau", "gamma_", "slot_mu"))

    bb_d, bb_nd, hd_d, hd_nd = [], [], [], []
    for n, p in vis_model.named_parameters():
        is_head = n.startswith(head_prefixes)
        if is_head:
            (hd_nd if _is_no_decay(n, p) else hd_d).append(p)
        else:
            (bb_nd if _is_no_decay(n, p) else bb_d).append(p)
    for n, p in bind.named_parameters():
        (hd_nd if _is_no_decay(n, p) else hd_d).append(p)

    all_params = bb_d + bb_nd + hd_d + hd_nd + [log_temp_g, bias_g, log_temp_c, bias_c]
    ema_vis_p, mod_vis_p = list(ema_vis.parameters()), list(vis_model.parameters())
    ema_b_p, mod_b_p = list(ema_bind.parameters()), list(bind.parameters())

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

    class _VisFwd(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x, mask_sem: Optional[torch.Tensor] = None, mask_spat: Optional[torch.Tensor] = None, r3: Optional[int] = None):
            return self.m.forward_all(x, mask_sem=mask_sem, mask_spat=mask_spat, return_maps=True, r3=r3)

    vis_fwd = _VisFwd(vis_model)
    txt_fwd = lambda ids: run_frozen_text_vis(text_enc, ids)
    if args.compile and device.type == "cuda" and not args.smoke_only:
        try:
            txt_fwd = torch.compile(txt_fwd, dynamic=False)
            print("[compile] txt_fwd enabled (5 static buckets)", flush=True)
        except Exception as e:
            print(f"[compile] txt_fwd skipped: {e}", flush=True)
        try:
            vis_model_c = torch.compile(vis_model, mode="default")
            vis_fwd = _VisFwd(vis_model_c)
            print("[compile] vis_model enabled", flush=True)
        except Exception as e:
            print(f"[compile] vis_model skipped: {e}", flush=True)

    # Extra weight on rarer clean grammatical swap_att / swap_obj / replace_rel
    type_w = torch.tensor([1.5, 2.5, 1.3, 1.1, 1.0], device=device, dtype=torch.float32)

    # Ep 0 baseline eval
    ev0 = eval_v3_parity(ema_vis, ema_bind, eval_u8, coco_idx, sc_full_idx, sc_unseen_idx, coco_txt, sc_full_txt, device, use_amp)
    print(
        f"[eval] ep=00 | COCO exact-parity n1000 I2T g={ev0['coco']['n1000_g_i2t']*100:.1f}% c={ev0['coco']['n1000_c_i2t']*100:.1f}% "
        f"(u={ev0['coco']['n1000_u_i2t']*100:.1f}% p={ev0['coco']['n1000_p_i2t']*100:.1f}%) n100={ev0['coco']['n100_c_i2t']*100:.1f}% | "
        f"SC full={ev0['sc_c_macro']*100:.1f}%(sw={ev0['sc_c_swap_macro']*100:.1f}%) delta={ev0['sc_delta_mean']*100:+.1f} | "
        f"unseen={ev0['sc_unseen_micro']*100:.1f}%(sw={ev0['sc_unseen_swap_micro']*100:.1f}%) gu={ev0['gamma_u']:.3f} gp={ev0['gamma_p']:.3f}",
        flush=True,
    )

    epochs = 1 if args.smoke_only else args.epochs
    total_steps = epochs * len(train_loader)
    warmup_steps = min(len(train_loader), max(2, total_steps // 10))
    global_step = 0
    best_score = -1.0
    history = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        vis_model.train()
        bind.train()
        sums_gpu = torch.zeros(6, device=device, dtype=torch.float32)
        n_steps = 0
        # Gentle backbone warmup during ep 1-2 so warm-started features don't get shocked!
        bb_ep_mult = 0.25 if ep == 1 else (0.60 if ep == 2 else 1.0)
        for imgs, ids_b6l, neg_mask in train_loader:
            imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            neg_mask = neg_mask.to(device, non_blocking=True)
            b = imgs.shape[0]

            if global_step < warmup_steps:
                lrm = float(global_step + 1) / float(warmup_steps)
            else:
                prog = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = args.lr_backbone * bb_ep_mult * lrm
            opt.param_groups[1]["lr"] = args.lr_backbone * bb_ep_mult * lrm
            opt.param_groups[2]["lr"] = args.lr_head * lrm
            opt.param_groups[3]["lr"] = args.lr_head * lrm
            opt.param_groups[4]["lr"] = args.lr_head * 1.5 * lrm

            ids_flat = ids_b6l.transpose(0, 1).reshape(6 * b, -1).to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_all, t_all, m_all = txt_fwd(ids_flat)
                q1_all, q2_all, qr_all = build_role_queries(t_all, m_all)
                z_pos = z_all[:b]
                t_pos, m_pos = t_all[:b], m_all[:b]
                q1_pos, q2_pos, qr_pos = q1_all[:b], q2_all[:b], qr_all[:b]

            # Per-sample stochastic modality-tower dropout (20% total: 10% sem, 10% spat)
            u_d = torch.rand((b, 1), device=device)
            mask_sem = (u_d >= 0.10).float()
            mask_spat = ((u_d < 0.10) | (u_d >= 0.20)).float()
            r3_step = random.choice((2, 3, 4)) if ep >= 2 else 4

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = vis_model.forward_all(imgs, mask_sem=mask_sem, mask_spat=mask_spat, return_maps=True, r3=r3_step)
                z_img = out[0].float()
                z_priv = out[2].float()
                priv_recon = out[3].float()
                spat_tgt = out[4].float()
                u_embs, p_embs, _ = bind.forward_slots(out[5])

                gu, gp = bind.gammas()
                gg = 1.0 - gu - gp

                # 1. FULL B x B cross-image SigLIP on GLOBAL + COMBINED (kills constant-ranking!)
                tg = torch.exp(log_temp_g.float()).clamp(1.0, 100.0)
                tc = torch.exp(log_temp_c.float()).clamp(1.0, 100.0)
                sim_g = z_img @ z_pos.float().T
                l_sig_g = siglip_loss_from_logits(sim_g * tg + bias_g.float())

                su_mat, sp_mat = bind.score_cross_matrix(u_embs, p_embs, t_pos.float(), m_pos, q1_pos, q2_pos, qr_pos, chunk_i=64)
                sim_c = gg * sim_g + gu * su_mat + gp * sp_mat
                l_sig_c = siglip_loss_from_logits(sim_c * tc + bias_c.float())

                # 2. IMAGE-CENTERED ARO hard-negative margin (image-blind shortcuts cancel to 0!)
                shift = random.randint(1, b - 1)
                u_sh = u_embs.roll(shifts=shift, dims=0)
                p_sh = p_embs.roll(shifts=shift, dims=0)
                z_sh = z_img.roll(shifts=shift, dims=0)

                pr_g = (z_img * z_pos.float()).sum(-1)
                ps_g = (z_sh * z_pos.float()).sum(-1)
                pr_u, pr_p = bind.score_paired(u_embs, p_embs, t_pos.float(), m_pos, q1_pos, q2_pos, qr_pos)
                ps_u, ps_p = bind.score_paired(u_sh, p_sh, t_pos.float(), m_pos, q1_pos, q2_pos, qr_pos)
                pos_r = gg * pr_g + gu * pr_u + gp * pr_p
                pos_s = gg * ps_g + gu * ps_u + gp * ps_p

                neg_r_list, neg_s_list = [], []
                for k in range(5):
                    sl = slice((k + 1) * b, (k + 2) * b)
                    zn = z_all[sl].float()
                    tn, mn = t_all[sl].float(), m_all[sl]
                    q1n, q2n, qrn = q1_all[sl], q2_all[sl], qr_all[sl]
                    nrg = (z_img * zn).sum(-1)
                    nsg = (z_sh * zn).sum(-1)
                    nru, nrp = bind.score_paired(u_embs, p_embs, tn, mn, q1n, q2n, qrn)
                    nsu, nsp = bind.score_paired(u_sh, p_sh, tn, mn, q1n, q2n, qrn)
                    neg_r_list.append(gg * nrg + gu * nru + gp * nrp)
                    neg_s_list.append(gg * nsg + gu * nsu + gp * nsp)
                neg_r = torch.stack(neg_r_list, dim=1)
                neg_s = torch.stack(neg_s_list, dim=1)
                l_aro = img_centered_aro_loss(pos_r, neg_r, pos_s, neg_s, neg_mask, type_w, tau=0.08, margin=0.10)

                # 3. Dual-tower decorrelation (shared vs private) & private reconstruction (M142-2c s2v3!)
                l_dec = decorr_loss(z_img, z_priv)
                l_rec = F.mse_loss(priv_recon, spat_tgt)
                loss = 0.45 * l_sig_g + 0.55 * l_sig_c + args.lambda_aro * l_aro + 0.50 * l_dec + 0.10 * l_rec

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            with torch.no_grad():
                d = args.ema_decay if global_step >= warmup_steps else 0.90
                torch._foreach_mul_(ema_vis_p, d)
                torch._foreach_add_(ema_vis_p, mod_vis_p, alpha=1.0 - d)
                torch._foreach_mul_(ema_b_p, d)
                torch._foreach_add_(ema_b_p, mod_b_p, alpha=1.0 - d)

            sums_gpu += torch.stack([loss.detach(), l_sig_g.detach(), l_sig_c.detach(), l_aro.detach(), l_dec.detach(), l_rec.detach()])
            n_steps += 1
            global_step += 1

        sc = (sums_gpu / max(1, n_steps)).cpu().tolist()
        assert all(math.isfinite(v) for v in sc), f"Non-finite loss: {sc}"
        gu_v, gp_v = [float(v.item()) for v in bind.gammas()]
        vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
        print(
            f"[ep {ep:02d}/{epochs:02d}] loss={sc[0]:.4f} (sg={sc[1]:.3f} sc={sc[2]:.3f} aro={sc[3]:.3f} dec={sc[4]:.3f} sps={sc[5]:.3f}) "
            f"tc={float(torch.exp(log_temp_c).item()):.2f} gu={gu_v:.3f} gp={gp_v:.3f} tau={float(bind.align_tau().item()):.3f} "
            f"vram={vram:.2f}GiB dt={time.time()-t_ep:.1f}s",
            flush=True,
        )

        if ep % args.eval_every == 0 or ep == epochs or args.smoke_only:
            te0 = time.time()
            ev = eval_v3_parity(ema_vis, ema_bind, eval_u8, coco_idx, sc_full_idx, sc_unseen_idx, coco_txt, sc_full_txt, device, use_amp)
            score = 0.50 * ev["coco"]["n1000_c_i2t"] + 0.25 * ev["sc_c_macro"] + 0.25 * ev["sc_c_swap_macro"]
            history.append({"ep": ep, "score": score, **ev})
            print(
                f"[eval] ep={ep:02d} ({time.time()-te0:.1f}s) | COCO n1000 I2T g={ev['coco']['n1000_g_i2t']*100:.1f}% "
                f"c={ev['coco']['n1000_c_i2t']*100:.1f}% (u={ev['coco']['n1000_u_i2t']*100:.1f}% p={ev['coco']['n1000_p_i2t']*100:.1f}%) "
                f"n100={ev['coco']['n100_c_i2t']*100:.1f}% | SC full={ev['sc_c_macro']*100:.1f}%(sw={ev['sc_c_swap_macro']*100:.1f}%) "
                f"d={ev['sc_delta_mean']*100:+.1f} | unseen={ev['sc_unseen_micro']*100:.1f}%(sw={ev['sc_unseen_swap_micro']*100:.1f}%) | "
                f"sp=" + " ".join(f"{k[:4]}:{v*100:.1f}" for k, v in sorted(ev["sc_c_full"].items())),
                flush=True,
            )
            if score >= best_score:
                best_score = score
                v_pt = args.out_dir / "vision_dual_v3_512d.pt"
                b_pt = args.out_dir / "vision_bind_v2_512d.pt"
                torch.save({"model_state_dict": ema_vis.state_dict(), "ep": ep, "arch": "looped_v2", "eval": ev}, v_pt)
                torch.save({"ema_bind": ema_bind.state_dict(), "ep": ep, "eval": ev}, b_pt)
                meta_out = args.out_dir / "vision_dual_tower_512d.meta.json"
                meta_out.write_text(json.dumps({
                    "milestone": "M146-2-v3",
                    "arch": "looped_v2",
                    "arch_cfg": V.arch_cfg_to_meta(cfg),
                    "rgb_norm": "rust",
                    "frozen_text_hub": "contextual_text_v2_512d.bpk (zero text params trained)",
                    "best_ep": ep,
                    "best_score": best_score,
                    "coco_n1000_i2t_parity": ev["coco"]["n1000_c_i2t"],
                    "coco_n100_i2t_parity": ev["coco"]["n100_c_i2t"],
                    "sugar_full_macro": ev["sc_c_macro"],
                    "sugar_full_swap_macro": ev["sc_c_swap_macro"],
                    "sugar_unseen_micro": ev["sc_unseen_micro"],
                    "sugar_unseen_swap_micro": ev["sc_unseen_swap_micro"],
                    "sugar_real_minus_shuf_delta": ev["sc_delta_mean"],
                    "eval": ev,
                }, indent=2), encoding="utf-8")
                rep = args.out_dir / "m146_2_v3_report.json"
                rep.write_text(json.dumps({"best_ep": ep, "best_score": best_score, "best_eval": ev, "history": history}, indent=2), encoding="utf-8")
                if args.template_bpk and args.template_bpk.is_file():
                    out_bpk = args.out_dir / "vision_dual_tower_512d.bpk"
                    V.export_model_to_nrub(ema_vis, args.template_bpk, out_bpk)
                    if not args.smoke_only and args.drive_dir:
                        mirror_file(out_bpk, args.drive_dir)
                if not args.smoke_only and args.drive_dir:
                    for fp in (v_pt, b_pt, meta_out, rep):
                        mirror_file(fp, args.drive_dir)
                    print(f"[mirror] saved best ep={ep} (score={score:.4f}) -> {args.drive_dir}", flush=True)

    print(f"[DONE] M146-2 v3 complete in {time.time()-t_start:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
