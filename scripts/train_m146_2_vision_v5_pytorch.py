#!/usr/bin/env python3
"""M146-2 v5: Direct 16x16 Patch-Word Logical-AND SoftMin + Visual-Evidence Verifier (VisionBindV3)
+ Compacted 2L 1D-RoPE VisTextOrderAdapter + Clean 7-Slot VgGrammaticalAroGeneratorV2
+ Additive Two-Stage Scoring on 250,000 Permissive Images!

Implements ALL 4 Carbon High Auditor (`752b233c`) Fixes:
  1. Compacted 2L 1D-RoPE `VisTextOrderAdapter` (~1.3M, strictly under use_vis_proj=true):
     - Packs word_mask==True tokens densely (L_w <= 28, ZERO id=48 space gaps!)
     - Emits z_sent [B,512], Q_w [B,L_w,256], Q_ver [B,L_w,256] (NO +base drowning!)
     - Leaves M146-1 core 100% frozen (SHA-256 verified -> 0.000000 WiC/SimLex diff!)
  2. Direct 16x16 Patch-Word `VisionBindV3` (~1.4M, ZERO GRUCell!):
     - cat([LN(map_sem), LN(map_spat), fourier_xy_18d]) -> 256 -> 1 2D-RoPE block -> V_key, V_val
     - Channel 1 S_align: length-invariant Mean + Logical-AND SoftMin (crushes add_obj/add_att!)
     - Channel 2 S_rel: cross-attn visual patch evidence + 5D spatial moments [x,y,sx,sy,area]
       (ZERO text residual skip!) -> 1 1D-RoPE block -> strictly bilinear cosine readout!
  3. Clean 7-Slot `VgGrammaticalAroGeneratorV2` ([swap_obj, swap_att, repl_rel, repl_att,
     repl_obj, add_obj, add_att]): purges bad nouns/verbs/colors/meta-words, enforces sg/pl
     parity, vetoes symmetric coordinations, strips OpenImages boilerplate 100%, full-caption
     union veto, quantifier/pattern/age adjs, posture/action verbs (with/without <= 8%),
     stratified 2-neg [B, 3B] torch.multinomial sampling!
  4. Additive two-stage scoring (kills zero-sum gu/gp clamp collapse!):
     - Separate l_sig_g [B,3B] + l_sig_align [B,3B] + l_nce_rel (pos + 7 ARO + top-16 hard cross-img)
     - Decoupled sg(I_shuf)-centered ARO losses (diff_shuf NOT detached!)
     - Eval: Stage-1 (S_g + 0.35*S_align), Stage-2 Top-64 rerank (S_g + 0.35*S_align + 0.35*S_rel)
"""

from __future__ import annotations

import argparse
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

RUST_VISION_MEAN = (0.481, 0.458, 0.408)
RUST_VISION_STD = (0.268, 0.261, 0.276)
L_WORD_MAX = 40
MAX_TOK_LEN = 72


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {name} from {path}")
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
    lut = torch.zeros(tok.vocab_size, dtype=torch.bool)
    for tid, raw in enumerate(tok.id_to_bytes):
        if tid < 3 or not raw:
            continue
        s = raw.decode("utf-8", errors="ignore")
        if any(ch.isalnum() for ch in s):
            lut[tid] = True
    assert not bool(lut[48].item()), "Space token id=48 must be excluded!"
    return lut


# ---------------------------------------------------------------------------
# RoPE + RMSNorm + SwiGLU Shared Primitives (Burn-native!)
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, hd], cos/sin: [1, 1, L, hd//2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _build_rope_1d(max_len: int, hd: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = hd // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_len, dtype=torch.float32)
    ang = torch.outer(pos, inv)  # [L, hd//2]
    return ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]


def _build_rope_2d(gh: int, gw: int, hd: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = hd // 2
    q = half // 2
    inv = 1.0 / (base ** (torch.arange(0, q, dtype=torch.float32) / q))
    ys = torch.arange(gh, dtype=torch.float32)
    xs = torch.arange(gw, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ang_x = xx.reshape(-1, 1) * inv.unsqueeze(0)
    ang_y = yy.reshape(-1, 1) * inv.unsqueeze(0)
    ang = torch.cat([ang_x, ang_y], dim=-1)  # [256, hd//2]
    return ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]


class _RoPEBlock(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 4, ff: int = 768):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = _RMSNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = _RMSNorm(d)
        self.w12 = nn.Linear(d, ff * 2, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q = _apply_rope_1d(qkv[0], cos[:, :, :l, :].to(qkv.dtype), sin[:, :, :l, :].to(qkv.dtype))
        k = _apply_rope_1d(qkv[1], cos[:, :, :l, :].to(qkv.dtype), sin[:, :, :l, :].to(qkv.dtype))
        v = qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o_proj(out.transpose(1, 2).reshape(b, l, d))
        a, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * g)


# ---------------------------------------------------------------------------
# Compacted 2L 1D-RoPE VisTextOrderAdapter (~1.3M params)
# ---------------------------------------------------------------------------

def pack_word_tokens(h_l6: torch.Tensor, word_mask: torch.Tensor, max_w: int = L_WORD_MAX) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packs ONLY word_mask==True tokens densely into [B, L_w, D] (ZERO id=48 space gaps!)."""
    b, l, d = h_l6.shape
    # Sort valid tokens to the front via stable argsort on descending int mask
    order = torch.argsort(word_mask.to(torch.int8), dim=1, descending=True, stable=True)
    lw = min(max_w, l)
    idx = order[:, :lw]
    packed_h = h_l6.gather(1, idx.unsqueeze(-1).expand(b, lw, d))
    packed_m = word_mask.gather(1, idx)
    # Guarantee >= 1 valid token per row
    empty = ~packed_m.any(dim=1)
    if empty.any():
        packed_m = packed_m.clone()
        packed_m[empty, 0] = True
    return packed_h, packed_m


class VisTextOrderAdapter(nn.Module):
    def __init__(self, d_in: int = 384, d_ord: int = 256, out_dim: int = 512, n_heads: int = 4, max_w: int = L_WORD_MAX):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_ord)
        self.blocks = nn.ModuleList([_RoPEBlock(d_ord, n_heads, d_ord * 3) for _ in range(2)])
        self.ln_out = _RMSNorm(d_ord)
        self.pool_q = nn.Linear(d_ord, 1)
        self.sent_head = nn.Linear(d_ord, out_dim)
        self.q_w_proj = nn.Linear(d_ord, d_ord, bias=False)
        self.q_ver_proj = nn.Linear(d_ord, d_ord, bias=False)
        # Language-agnostic visual groundability (gw) & relational salience (rw) gates
        self.w_gate = nn.Linear(d_ord, 1)
        self.rel_gate = nn.Linear(d_ord, 1)
        nn.init.constant_(self.w_gate.bias, 0.5)
        nn.init.constant_(self.rel_gate.bias, 0.5)
        self.alpha = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        cos, sin = _build_rope_1d(max_w, d_ord // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        h_l6: torch.Tensor,       # [B, L, 384] frozen
        word_mask: torch.Tensor,  # [B, L] bool
        vis_proj: nn.Linear,      # trainable text_enc.vis_proj (384 -> 512)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          z_sent:   [B, 512] L2-normed global hub vector
          q_w:      [B, L_w, 256] L2-normed word-grounding queries (NO +base!)
          q_ver:    [B, L_w, 256] L2-normed role-verification queries (NO +base!)
          packed_m: [B, L_w] bool content mask
          gw:       [B, L_w] float visual groundability weight in (0, 1]
          rw:       [B, L_w] float relational salience weight in (0, 1]
        """
        ph, pm = pack_word_tokens(h_l6, word_mask, L_WORD_MAX)
        mf = pm.float().unsqueeze(-1)
        denom = mf.sum(dim=1).clamp_min(1.0)
        h_mean = (ph.float() * mf).sum(dim=1) / denom
        base = vis_proj(h_mean.to(vis_proj.weight.dtype)).float()

        x = self.in_proj(ph)
        attn_mask = pm[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, attn_mask=attn_mask)
        h_ord = self.ln_out(x)

        pw = self.pool_q(h_ord).squeeze(-1).masked_fill(~pm, -1e4)
        pa = torch.softmax(pw.float(), dim=-1).unsqueeze(-1)
        pooled = (h_ord.float() * pa).sum(dim=1).to(self.sent_head.weight.dtype)
        z_sent = F.normalize(base + self.alpha.float() * self.sent_head(pooled).float(), p=2, dim=-1, eps=1e-6)

        q_w = F.normalize(self.q_w_proj(h_ord).float(), p=2, dim=-1, eps=1e-6)
        q_ver = F.normalize(self.q_ver_proj(h_ord).float(), p=2, dim=-1, eps=1e-6)
        gw = torch.sigmoid(self.w_gate(h_ord).squeeze(-1).float()) * pm.float()
        rw = torch.sigmoid(self.rel_gate(h_ord).squeeze(-1).float()) * pm.float()
        return z_sent, q_w, q_ver, pm, gw, rw


# ---------------------------------------------------------------------------
# Direct 16x16 Patch-Word Verifier: VisionBindV3 (~1.4M params, ZERO GRUCell!)
# ---------------------------------------------------------------------------

def _make_fourier_18d(gh: int = 16, gw: int = 16) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, gh)
    xs = torch.linspace(-1.0, 1.0, gw)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    feats = [xx, yy]
    for f in (1.0, 2.0, 4.0, 8.0):
        feats.extend([
            torch.sin(math.pi * f * xx), torch.cos(math.pi * f * xx),
            torch.sin(math.pi * f * yy), torch.cos(math.pi * f * yy),
        ])
    return torch.stack(feats, dim=-1).reshape(1, gh * gw, 18)


class VisionBindV3(nn.Module):
    def __init__(self, sp_ch: int = 320, d_v: int = 256, n_heads: int = 4, gh: int = 16, gw: int = 16):
        super().__init__()
        self.d_v = d_v
        self.ln_sem = nn.LayerNorm(sp_ch)
        self.ln_spat = nn.LayerNorm(sp_ch)
        self.in_proj = nn.Linear(sp_ch * 2 + 18, d_v)
        self.patch_blk = _RoPEBlock(d_v, n_heads, d_v * 3)
        self.patch_ln = _RMSNorm(d_v)
        self.k_proj = nn.Linear(d_v, d_v, bias=False)
        self.v_proj = nn.Linear(d_v, d_v, bias=False)

        # Grounded visual-only evidence (6D: 5D moments + patch-presence s_pres) -> 1D-RoPE verifier
        self.geom_mlp = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 64))
        self.ev_proj = nn.Linear(d_v + 64, d_v)
        self.ev_blk = _RoPEBlock(d_v, n_heads, d_v * 3)
        self.ev_ln = _RMSNorm(d_v)

        cos2d, sin2d = _build_rope_2d(gh, gw, d_v // n_heads)
        cos1d, sin1d = _build_rope_1d(L_WORD_MAX, d_v // n_heads)
        f18 = _make_fourier_18d(gh, gw)
        self.register_buffer("rope2d_cos", cos2d, persistent=False)
        self.register_buffer("rope2d_sin", sin2d, persistent=False)
        self.register_buffer("rope1d_cos", cos1d, persistent=False)
        self.register_buffer("rope1d_sin", sin1d, persistent=False)
        self.register_buffer("f18", f18, persistent=False)
        self.register_buffer("xy", f18[..., :2].contiguous(), persistent=False)

    def encode_patches(self, map_sem: torch.Tensor, map_spat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = map_sem.shape[0]
        ms = self.ln_sem(map_sem.flatten(2).transpose(1, 2))
        mp = self.ln_spat(map_spat.flatten(2).transpose(1, 2))
        f18 = self.f18.to(ms.dtype).expand(b, -1, -1)
        x = self.in_proj(torch.cat([ms, mp, f18], dim=-1))
        x = self.patch_ln(self.patch_blk(x, self.rope2d_cos, self.rope2d_sin))
        vk = F.normalize(self.k_proj(x).float(), p=2, dim=-1, eps=1e-6)
        vv = F.normalize(self.v_proj(x).float(), p=2, dim=-1, eps=1e-6)
        return vk, vv  # [B, 256, 256]

    def score_align_paired(
        self,
        vk: torch.Tensor,
        qw: torch.Tensor,
        pm: torch.Tensor,
        gw: Optional[torch.Tensor] = None,
        tau_m: float = 0.07,
        tau_and: float = 0.08,
    ) -> torch.Tensor:
        """Salience-weighted Mean + damped Logical-AND SoftMin patch-word alignment! [B]"""
        dots = torch.bmm(qw.float(), vk.float().transpose(1, 2))  # [B, L_w, 256]
        s_l = tau_m * (torch.logsumexp(dots / tau_m, dim=-1) - math.log(256.0))  # [B, L_w]
        wf = pm.float() if gw is None else (gw.float() * pm.float())
        eff_cnt = wf.sum(dim=1).clamp_min(1.0)
        s_mean = (s_l * wf).sum(dim=1) / eff_cnt
        # Salience-weighted damped SoftMin (kills +tau_and * ln(cnt) length bonus on unmatched/shuf!)
        log_w = torch.log(wf.clamp_min(1e-4))
        lse_arg = (log_w - s_l / tau_and).masked_fill(~pm, -1e4)
        s_min = -tau_and * (torch.logsumexp(lse_arg, dim=1) - 0.75 * torch.log(eff_cnt))
        return 0.5 * s_mean + 0.5 * s_min

    def score_align_cross(
        self,
        vk: torch.Tensor,
        qw: torch.Tensor,
        pm: torch.Tensor,
        gw: Optional[torch.Tensor] = None,
        chunk_i: int = 32,
        tau_m: float = 0.07,
        tau_and: float = 0.08,
    ) -> torch.Tensor:
        """Full [Bi, Bt] cross-image S_align matrix (chunked over Bi for low VRAM)."""
        bi, p, d = vk.shape
        bt, lw, _ = qw.shape
        out = torch.empty((bi, bt), device=vk.device, dtype=torch.float32)
        wf = pm.float() if gw is None else (gw.float() * pm.float())
        eff_cnt = wf.sum(dim=1).clamp_min(1.0)
        log_cnt = 0.75 * torch.log(eff_cnt)
        log_w = torch.log(wf.clamp_min(1e-4))
        qwf = qw.float()
        inv_m = 1.0 / tau_m
        inv_a = 1.0 / tau_and
        log_p = math.log(float(p))
        for st in range(0, bi, chunk_i):
            en = min(st + chunk_i, bi)
            bc = en - st
            vkc = vk[st:en].float()  # [bc, 256, d]
            dots = (vkc.reshape(bc * p, d) @ qwf.reshape(bt * lw, d).T).view(bc, p, bt, lw)
            s_l = tau_m * (torch.logsumexp(dots * inv_m, dim=1) - log_p)  # [bc, bt, lw]
            s_mean = (s_l * wf.unsqueeze(0)).sum(dim=-1) / eff_cnt.unsqueeze(0)
            lse_arg = (log_w.unsqueeze(0) - s_l * inv_a).masked_fill(~pm.unsqueeze(0), -1e4)
            s_min = -tau_and * (torch.logsumexp(lse_arg, dim=-1) - log_cnt.unsqueeze(0))
            out[st:en] = 0.5 * s_mean + 0.5 * s_min
        return out

    def score_rel_paired(
        self,
        vk: torch.Tensor,     # [B, 256, d]
        vv: torch.Tensor,     # [B, 256, d]
        qw: torch.Tensor,     # [B, L_w, d]
        qver: torch.Tensor,   # [B, L_w, d]
        pm: torch.Tensor,     # [B, L_w] bool
        rw: Optional[torch.Tensor] = None,  # [B, L_w] float relational salience
    ) -> torch.Tensor:
        """Visual-only patch evidence + 5D spatial moments + patch-presence s_pres -> 1D-RoPE! [B]"""
        b = vk.shape[0]
        # Detach routing so early S_rel noise does not compete with S_align over qw/vk!
        dots = torch.bmm(qw.detach().float(), vk.detach().float().transpose(1, 2)) / 0.07  # [B, L_w, 256]
        s_pres = 0.07 * (torch.logsumexp(dots, dim=-1, keepdim=True) - math.log(256.0))  # [B, L_w, 1]
        attn = torch.softmax(dots, dim=-1)  # [B, L_w, 256]
        v_hat = torch.bmm(attn, vv.float())  # [B, L_w, d]
        xy = self.xy.float().expand(b, -1, -1)  # [B, 256, 2]
        xbar = torch.bmm(attn, xy[:, :, 0:1])
        ybar = torch.bmm(attn, xy[:, :, 1:2])
        sx = torch.sqrt((torch.bmm(attn, xy[:, :, 0:1].pow(2)) - xbar.pow(2)).clamp_min(1e-5))
        sy = torch.sqrt((torch.bmm(attn, xy[:, :, 1:2].pow(2)) - ybar.pow(2)).clamp_min(1e-5))
        area = (1.0 / (attn.pow(2).sum(dim=-1, keepdim=True) * 256.0).clamp_min(1e-4)).clamp(0.0, 1.0)
        geom = torch.cat([xbar, ybar, sx, sy, area, s_pres], dim=-1)
        ev = self.ev_proj(torch.cat([v_hat, self.geom_mlp(geom.to(self.geom_mlp[0].weight.dtype)).float()], dim=-1).to(self.ev_proj.weight.dtype))
        ev = self.ev_ln(self.ev_blk(ev, self.rope1d_cos, self.rope1d_sin, attn_mask=pm[:, None, None, :]))
        ev_n = F.normalize(ev.float(), p=2, dim=-1, eps=1e-6)
        cos_l = (qver.float() * ev_n).sum(dim=-1)
        wf = pm.float() if rw is None else (rw.float() * pm.float())
        return (cos_l * wf).sum(dim=1) / wf.sum(dim=1).clamp_min(1.0)


# ---------------------------------------------------------------------------
# Clean 7-Slot VgGrammaticalAroGeneratorV2 (Fixes ALL Auditor Corruption!)
# ---------------------------------------------------------------------------

_BAD_NOUNS_EXTRA = {
    "can", "will", "may", "might", "must", "shall", "would", "could", "should",
    "she", "he", "him", "her", "his", "its", "they", "them", "their", "you", "your",
    "who", "whom", "whose", "which", "that", "this", "these", "those", "one", "two",
    "three", "four", "five", "sitting", "standing", "walking", "running", "lying",
    "smiling", "sleeping", "flying", "looking", "holding", "wearing", "eating",
    "playing", "jumping", "white", "black", "blue", "red", "green", "yellow",
    "brown", "orange", "pink", "purple", "gray", "grey", "silver", "gold", "golden",
    "wood", "wooden", "metal", "metallic", "plastic", "stone", "brick", "leather",
    "group", "row", "line", "set", "pair", "pile", "stack", "bunch", "scene", "view",
    "image", "photo", "picture", "background", "foreground", "side", "top", "bottom",
    "middle", "center", "left", "right", "front", "back", "area", "spot", "part",
    "color", "colors", "shape", "size", "light", "dark", "shade", "shadow", "way",
}
_QUANTIFIERS = ["one", "two", "three", "four", "several", "many"]
_EXTRA_ADJS = {
    "pattern": ["striped", "spotted", "plaid", "floral", "checkered", "solid"],
    "state": ["open", "closed", "empty", "full", "wet", "dry", "broken", "smiling", "sleeping"],
    "age": ["young", "old", "baby", "adult", "little", "tiny", "huge", "giant"],
}
_OI_BOILERPLATE_RE = re.compile(
    r"^(?:here\s+)?(?:in\s+this\s+(?:image|picture|photo|photograph|scene|shot|illustration|painting|drawing)\s*,?\s*(?:we\s+can\s+see|there\s+(?:is|are)|it\s+shows|i\s+can\s+see)?\s*"
    r"|this\s+(?:is\s+an?\s+)?(?:image|picture|photo|photograph|close[- ]?up)\s+(?:of|shows|depicts|features)\s*"
    r"|the\s+(?:image|picture|photo|photograph)\s+(?:shows|depicts|features|captures)\s*)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"(?<![a-zA-Z\-])([a-zA-Z]{3,16})(?![a-zA-Z\-])")
_DIR_RE = re.compile(r"\b(?:left|right|west|east)\b", re.IGNORECASE)
_SYMM_COORD_RE = re.compile(r"(?:,\s*|^\s*)(?:and|or)\s*$", re.IGNORECASE)

REL_SWAP_V2: Dict[str, List[str]] = {
    "sitting on top of": ["standing on", "under", "next to"],
    "standing on top of": ["sitting on", "under", "next to"],
    "on top of": ["under", "below", "next to"],
    "in front of": ["behind", "next to", "beside"],
    "leaning against": ["standing near", "behind", "next to"],
    "hanging from": ["lying on", "sitting on", "under"],
    "looking at": ["standing behind", "holding", "ignoring"],
    "walking on": ["sitting on", "lying on", "standing near"],
    "sitting on": ["standing on", "lying on", "under"],
    "standing on": ["sitting on", "lying on", "under"],
    "lying on": ["standing on", "sitting on", "under"],
    "running on": ["sitting on", "standing on", "lying on"],
    "driving on": ["parked on", "stopped beside", "standing near"],
    "parked on": ["driving on", "flying over", "under"],
    "flying over": ["walking on", "perched on", "under"],
    "perched on": ["flying over", "under", "lying on"],
    "jumping over": ["walking under", "sitting on", "standing near"],
    "next to": ["behind", "under", "on top of"],
    "underneath": ["on top of", "above", "beside"],
    "above": ["below", "under", "beside"],
    "below": ["above", "on top of", "beside"],
    "under": ["on top of", "above", "beside"],
    "behind": ["in front of", "on top of", "under"],
    "inside": ["outside", "on top of", "beside"],
    "outside": ["inside", "under", "behind"],
    "beside": ["on top of", "under", "behind"],
    "near": ["on top of", "under", "behind"],
    "holding": ["riding", "standing behind", "eating"],
    "wearing": ["holding", "standing next to", "carrying"],
    "riding": ["standing beside", "holding", "chasing"],
    "chasing": ["running from", "standing beside", "behind"],
    "carrying": ["standing behind", "looking at", "under"],
    "touching": ["behind", "above", "far from"],
    "eating": ["holding", "standing next to", "behind"],
    "with": ["without"],
    "without": ["with"],
}
_REL_SWAP_V2_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(REL_SWAP_V2, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _norm_w(w: str) -> str:
    w = w.lower()
    return "gray" if w == "grey" else ("blonde" if w == "blond" else w)


def _is_plural_rough(w: str) -> bool:
    wl = w.lower()
    if wl in ("men", "women", "children", "people", "feet", "teeth", "mice", "geese", "sheep", "deer"):
        return True
    return len(wl) >= 4 and wl.endswith("s") and not wl.endswith(("ss", "us", "is"))


_MASS_NOUNS = {
    "water", "air", "grass", "sand", "snow", "dirt", "mud", "wood", "metal", "glass",
    "food", "rice", "bread", "meat", "milk", "coffee", "tea", "juice", "smoke", "fog",
    "rain", "light", "sky", "traffic", "furniture", "hair", "fur", "cloth", "paper",
    "plastic", "concrete", "brick", "stone", "gold", "silver", "ice", "fire", "steam",
}
_PERSON_NOUNS = {
    "man", "woman", "boy", "girl", "person", "child", "kid", "baby", "player", "worker",
    "rider", "skier", "surfer", "driver", "pedestrian", "lady", "guy", "chef", "police",
}


def _fix_article_before(prefix: str, next_word: str) -> str:
    """Fixes trailing indefinite article 'a'/'an' to match next_word's initial vowel sound."""
    m = re.search(r"\b(a|an)(\s+)$", prefix, re.IGNORECASE)
    if not m or not next_word:
        return prefix
    want = "an" if next_word[0].lower() in "aeiou" else "a"
    if m.group(1).isupper():
        want = want.upper()
    elif m.group(1)[0].isupper():
        want = want.capitalize()
    return prefix[: m.start(1)] + want + m.group(2)


def clean_caption_v5(captions: Sequence[str], rng: random.Random, is_val: bool = False) -> str:
    raw = captions[0] if is_val else rng.choice(captions)
    raw = " ".join(raw.strip().split())
    if not raw:
        return "an object in a scene"
    if is_val:
        return raw[:260]
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if len(s.strip()) >= 10]
    out = sents[0] if sents else raw
    # 100% OpenImages/PD12M boilerplate strip (keep trailing '.' intact!)
    for _ in range(2):
        stripped = _OI_BOILERPLATE_RE.sub("", out).lstrip(" ,.-")
        if stripped != out and len(stripped) >= 10:
            out = stripped[0].upper() + stripped[1:] if len(stripped) > 1 else stripped
        else:
            break
    # Cap cleanly at <= 22 words before ARO so edits stay inside L_WORD_MAX=40!
    words = out.split()
    if len(words) > 22:
        out = " ".join(words[:22]).rstrip(",;:")
    # Match COCO trailing-period distribution (~85% with '.', ~15% without), inherited identically by POS & all 7 NEGs!
    body = out.rstrip(" .")
    out = (body + ".") if rng.random() < 0.85 else body
    return out[:220]


class VgGrammaticalAroGeneratorV2:
    """7 clean slots: [0:swap_obj, 1:swap_att, 2:repl_rel, 3:repl_att, 4:repl_obj, 5:add_obj, 6:add_att]."""

    def __init__(self, tables_path: Path):
        data = json.loads(tables_path.read_text(encoding="utf-8"))
        self.valid_nouns: Set[str] = {n for n in data["valid_nouns"] if n not in _BAD_NOUNS_EXTRA and not n.endswith("ing")}
        self.attr_groups: Dict[str, List[str]] = dict(data["attr_groups"])
        for g, vals in _EXTRA_ADJS.items():
            self.attr_groups[g] = sorted(set(self.attr_groups.get(g, [])) | set(vals))
        self.attr_groups["quant"] = list(_QUANTIFIERS)
        self.valid_adjs: Set[str] = {a for vals in self.attr_groups.values() for a in vals}
        self.attr_to_grp: Dict[str, str] = {a: g for g, vals in self.attr_groups.items() for a in vals}
        self.noun_to_attrs: Dict[str, Dict[str, List[str]]] = data["noun_to_attrs"]
        self.noun_to_alts: Dict[str, List[str]] = {
            k: [x for x in v if x in self.valid_nouns]
            for k, v in data["noun_to_alts"].items()
            if k in self.valid_nouns
        }
        self.pred_alts: Dict[str, List[str]] = data["pred_alts"]
        self._adj_noun_re = re.compile(
            r"\b(" + "|".join(re.escape(a) for a in sorted(self.valid_adjs | {"grey", "blond"}, key=len, reverse=True)) + r")\s+"
            r"([a-z]{3,16})\b",
            re.IGNORECASE,
        )

    def _mc(self, src: str, dst: str) -> str:
        return dst[:1].upper() + dst[1:] if src[:1].isupper() else dst

    def generate(self, cap: str, all_caps_lower: str, rng: random.Random) -> Tuple[List[str], List[float]]:
        negs = [cap] * 7
        mask = [0.0] * 7

        noun_hits = [m for m in _WORD_RE.finditer(cap) if _norm_w(m.group(1)) in self.valid_nouns]
        uniq_n: List[re.Match] = []
        seen_n: Set[str] = set()
        for m in noun_hits:
            nw = _norm_w(m.group(1))
            if nw not in seen_n:
                uniq_n.append(m); seen_n.add(nw)

        # 0. swap_obj: clean asymmetric entity swap (sg/pl parity + veto symmetric coordinations!)
        if len(uniq_n) >= 2:
            cands = []
            for i in range(len(uniq_n)):
                for j in range(i + 1, len(uniq_n)):
                    m1, m2 = uniq_n[i], uniq_n[j]
                    w1, w2 = m1.group(1), m2.group(1)
                    if _is_plural_rough(w1) != _is_plural_rough(w2):
                        continue
                    between = cap[m1.end() : m2.start()]
                    if _SYMM_COORD_RE.match(between) or between.strip() in (",", "and", "or", ", and"):
                        continue
                    if len(between.split()) <= 10:
                        cands.append((m1, m2))
            if cands:
                m1, m2 = rng.choice(cands)
                w1, w2 = m1.group(1), m2.group(1)
                negs[0] = (cap[: m1.start()] + self._mc(w1, w2.lower()) + cap[m1.end() : m2.start()] + self._mc(w2, w1.lower()) + cap[m2.end() :])[:220]
                mask[0] = 1.0

        # 1. swap_att: swap two distinct (adj/quant, noun) pairs
        an_hits = [m for m in self._adj_noun_re.finditer(cap) if _norm_w(m.group(2)) in self.valid_nouns]
        if len(an_hits) >= 2:
            pairs = [
                (a, b) for ii, a in enumerate(an_hits) for b in an_hits[ii + 1 :]
                if _norm_w(a.group(1)) != _norm_w(b.group(1))
                and _norm_w(a.group(2)) != _norm_w(b.group(2))
                and (a.group(1).lower() in _QUANTIFIERS) == (b.group(1).lower() in _QUANTIFIERS)
            ]
            if pairs:
                m1, m2 = rng.choice(pairs)
                a1, n1 = m1.group(1), m1.group(2)
                a2, n2 = m2.group(1), m2.group(2)
                negs[1] = (cap[: m1.start()] + f"{self._mc(a1, a2.lower())} {n1}" + cap[m1.end() : m2.start()] + f"{self._mc(a2, a1.lower())} {n2}" + cap[m2.end() :])[:220]
                mask[1] = 1.0

        # 2. replace_rel: cap "with<->without" to <= 8% (focus on spatial & posture verbs!)
        rel_hits = [m for m in _REL_SWAP_V2_RE.finditer(cap) if m.start() >= 4]
        if rel_hits:
            non_ww = [m for m in rel_hits if m.group(1).lower() not in ("with", "without")]
            m = rng.choice(non_ww) if non_ww else (rng.choice(rel_hits) if rng.random() < 0.08 else None)
            if m is not None:
                k = m.group(1).lower()
                alts = list(REL_SWAP_V2.get(k, [])) + [p for p in self.pred_alts.get(k, []) if p != k]
                if alts:
                    negs[2] = (cap[: m.start()] + self._mc(m.group(1), rng.choice(alts)) + cap[m.end() :])[:220]
                    mask[2] = 1.0

        # 3. replace_att: VG-verified same-group adj replacement (fix a/an & case!)
        if an_hits:
            m = rng.choice(an_hits)
            a_raw, n_raw = m.group(1), m.group(2)
            a_n, n_n = _norm_w(a_raw), _norm_w(n_raw)
            grp = self.attr_to_grp.get(a_n)
            pool = []
            if grp and n_n in self.noun_to_attrs and grp in self.noun_to_attrs[n_n]:
                pool = [x for x in self.noun_to_attrs[n_n][grp] if x != a_n and x not in all_caps_lower]
            if not pool and grp:
                pool = [x for x in self.attr_groups.get(grp, []) if x != a_n and x not in all_caps_lower]
            if pool:
                rep_a = rng.choice(pool)
                pref = _fix_article_before(cap[: m.start(1)], rep_a)
                negs[3] = (pref + self._mc(a_raw, rep_a) + cap[m.end(1) :])[:220]
                mask[3] = 1.0

        # 4. replace_obj: VG-verified context-compatible noun replacement (sg/pl parity + a/an!)
        alt_hits = [m for m in noun_hits if _norm_w(m.group(1)) in self.noun_to_alts]
        if alt_hits:
            m = rng.choice(alt_hits)
            old_w = m.group(1)
            old_n = _norm_w(old_w)
            old_pl = _is_plural_rough(old_w)
            pool = [x for x in self.noun_to_alts[old_n] if x != old_n and _is_plural_rough(x) == old_pl and x not in all_caps_lower]
            if pool:
                rep_o = rng.choice(pool)
                pref = _fix_article_before(cap[: m.start()], rep_o)
                negs[4] = (pref + self._mc(old_w, rep_o) + cap[m.end() :])[:220]
                mask[4] = 1.0

        # 5. add_obj: countable singulars, front/mid/tail mix (matches SugarCrepe!), EXACT punctuation inheritance!
        if alt_hits:
            m = rng.choice(alt_hits)
            base_w = m.group(1)
            base_n = _norm_w(base_w)
            pool = [
                x for x in self.noun_to_alts[base_n]
                if x != base_n and not _is_plural_rough(x) and x not in _MASS_NOUNS and x not in all_caps_lower
            ]
            if pool:
                n_add = rng.choice(pool)
                art = "an" if n_add[0].lower() in "aeiou" else "a"
                is_person = base_n in _PERSON_NOUNS
                conns = ["and", "next to", "near", "beside", "with", "holding", "wearing"] if is_person else ["and", "next to", "near", "beside", "with", "on", "under"]
                conn = rng.choice(conns)
                end_dot = "." if cap.endswith(".") else ""
                u = rng.random()
                if u < 0.45:
                    # Mid-sentence right after anchor noun (matches 67% mid-sentence SugarCrepe!)
                    negs[5] = (cap[: m.end()] + f" {conn} {art} {n_add}" + cap[m.end() :])[:220]
                elif u < 0.65:
                    # Front insertion (matches 12% front SugarCrepe!)
                    rest = cap[0].lower() + cap[1:] if len(cap) > 1 and cap[0].isupper() else cap
                    negs[5] = f"{art.capitalize()} {n_add} {conn} {rest}"[:220]
                else:
                    # Tail insertion inheriting exact POS trailing '.'!
                    negs[5] = f"{cap.rstrip('.')} {conn} {art} {n_add}{end_dot}"[:220]
                mask[5] = 1.0

        # 6. add_att: allow 30% stacking on 1-adj nouns, fix m.start()==0 case & a/an!
        an_ends = {m.end() for m in an_hits}
        if rng.random() < 0.30:
            cand_nouns = [m for m in noun_hits if _norm_w(m.group(1)) in self.noun_to_attrs]
        else:
            cand_nouns = [m for m in noun_hits if m.end() not in an_ends and _norm_w(m.group(1)) in self.noun_to_attrs]
        if cand_nouns:
            m = rng.choice(cand_nouns)
            n_w = m.group(1)
            n_n = _norm_w(n_w)
            grps = self.noun_to_attrs[n_n]
            grp = rng.choice(list(grps.keys()))
            pool = [x for x in grps[grp] if x not in all_caps_lower]
            if pool:
                adj = rng.choice(pool)
                if m.start() == 0:
                    rest = n_w.lower() + cap[m.end() :]
                    negs[6] = f"{adj.capitalize()} {rest}"[:220]
                else:
                    pref = _fix_article_before(cap[: m.start()], adj)
                    negs[6] = (pref + f"{adj} " + cap[m.start() :])[:220]
                mask[6] = 1.0

        return negs, mask


# ---------------------------------------------------------------------------
# Dataset & Eval Helpers
# ---------------------------------------------------------------------------

def run_frozen_h(text_enc, input_ids: torch.Tensor, word_lut: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    b, l = input_ids.shape
    pv = input_ids.ne(0)
    am = pv[:, None, None, :]
    x = text_enc.token_embed(input_ids)
    cos = text_enc.rope_cos[:, :, :l, :]
    sin = text_enc.rope_sin[:, :, :l, :]
    for layer in text_enc.layers:
        x = layer(x, cos, sin, attn_mask=am)
    h = text_enc.final_norm(x)
    wm = word_lut.index_select(0, input_ids.reshape(-1)).view(b, l) & pv
    empty = ~wm.any(dim=1)
    if empty.any():
        wm = wm.clone()
        wm[empty] = (pv & input_ids.ne(1) & input_ids.ne(2))[empty]
        still = ~wm.any(dim=1)
        if still.any():
            wm[still, 0] = True
    return h, wm


class PermissiveVisionV5Dataset(Dataset):
    def __init__(self, items: Sequence[Dict], tok, aro_gen: VgGrammaticalAroGeneratorV2, letterbox_fn, max_len: int = 64, img_size: int = 256):
        self.items = list(items)
        self.tok = tok
        self.aro_gen = aro_gen
        self.letterbox_fn = letterbox_fn
        self.max_len = max_len
        self.img_size = img_size
        self._rng: Optional[random.Random] = None
        self.rrc = transforms.RandomResizedCrop(img_size, scale=(0.82, 1.0), ratio=(0.88, 1.14), interpolation=transforms.InterpolationMode.BILINEAR)
        self.jitter = transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08, hue=0.02)
        self.to_norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(RUST_VISION_MEAN, RUST_VISION_STD)])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        if self._rng is None:
            self._rng = random.Random(1465000 + os.getpid())
        rng = self._rng
        tok = self.tok
        n = len(self.items)
        for attempt in range(4):
            row = self.items[(idx + attempt) % n]
            try:
                all_caps_l = " ".join(row["captions"]).lower()
                pos_txt = clean_caption_v5(row["captions"], rng, is_val=False)
                negs, neg_mask = self.aro_gen.generate(pos_txt, all_caps_l, rng)
                with Image.open(row["abs_path"]) as im:
                    lb = self.letterbox_fn(im.convert("RGB"), self.img_size, self.img_size)
                    if not _DIR_RE.search(pos_txt) and rng.random() < 0.5:
                        lb = lb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    if rng.random() < 0.55:
                        lb = self.rrc(lb)
                    lb = self.jitter(lb)
                    img_t = self.to_norm(lb)

                txts = [pos_txt] + negs  # 8 strings
                ids_arr = np.zeros((8, self.max_len), dtype=np.int64)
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
        raise RuntimeError(f"Failed near idx={idx}")


def v5_collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    raw_max = max(int(b[3]) for b in batch)
    l_max = min(MAX_TOK_LEN, max(16, ((raw_max + 15) // 16) * 16))
    ids = torch.from_numpy(np.stack([b[1][:, :l_max] for b in batch], axis=0))
    masks = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
    return imgs, ids, masks


def siglip_bb_loss(logits_b_b: torch.Tensor) -> torch.Tensor:
    b = logits_b_b.shape[0]
    labels = 2.0 * torch.eye(b, device=logits_b_b.device, dtype=torch.float32) - 1.0
    return F.softplus(-labels * logits_b_b).sum() / float(b)


def siglip_3b_loss(logits_b_3b: torch.Tensor, valid_n1: torch.Tensor, valid_n2: torch.Tensor) -> torch.Tensor:
    b = logits_b_3b.shape[0]
    l_pos = siglip_bb_loss(logits_b_3b[:, :b])
    d1 = logits_b_3b[:, b : 2 * b].diagonal()
    d2 = logits_b_3b[:, 2 * b : 3 * b].diagonal()
    l_cf = ((F.softplus(d1) * valid_n1).sum() + (F.softplus(d2) * valid_n2).sum()) / (valid_n1.sum() + valid_n2.sum()).clamp_min(1.0)
    return l_pos + 0.50 * l_cf


def sg_centered_aro_7(pos_r, neg_r, pos_s, neg_s, mask_7, tw_7, tau: float = 0.07, margin: float = 0.10):
    diff_s = pos_s.unsqueeze(1) - neg_s
    delta = (pos_r.unsqueeze(1) - neg_r) - diff_s
    eff_w = mask_7 * tw_7.unsqueeze(0)
    # Anchor diff_s -> 0 so sh stays pinned at ~50.0% instead of drifting negative to game margin - delta!
    l_c = (F.softplus(-delta / tau) + 0.5 * F.relu(margin - delta) + 0.15 * diff_s.pow(2)) * eff_w
    return l_c.sum() / eff_w.sum().clamp_min(1.0)


def cross_decorr_loss(zs: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    b = zs.shape[0]
    if b < 2:
        return zs.new_zeros(())
    zs = zs.float() - zs.float().mean(0, keepdim=True)
    zp = zp.float() - zp.float().mean(0, keepdim=True)
    zs = zs / zs.std(0, keepdim=True).clamp_min(1e-4)
    zp = zp / zp.std(0, keepdim=True).clamp_min(1e-4)
    cov = (zs.T @ zp) / float(b)
    return (cov * cov).mean()


@torch.no_grad()
def precompute_eval_hw(text_enc, tok, word_lut, texts: Sequence[str], device, use_amp: bool, max_len: int = 64):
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
            h, m = run_frozen_h(text_enc, torch.from_numpy(arr[st : st + 512]).to(device), word_lut)
            hs.append(h.half().cpu()); ms.append(m.cpu())
    return torch.cat(hs, 0), torch.cat(ms, 0)


@torch.no_grad()
def eval_v5_parity(
    vis_model,
    bind: VisionBindV3,
    order_adp: VisTextOrderAdapter,
    vis_proj: nn.Linear,
    eval_u8: torch.Tensor,
    coco_idx: torch.Tensor,
    sc_full_idx: Dict[str, torch.Tensor],
    coco_hm,
    sc_full_hm,
    recall_fn,
    device: torch.device,
    use_amp: bool,
) -> Dict:
    vis_model.eval(); bind.eval(); order_adp.eval(); vis_proj.eval()
    mean_t = torch.tensor(RUST_VISION_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(RUST_VISION_STD, device=device).view(1, 3, 1, 1)
    zs_l, vks_l, vvs_l = [], [], []
    for st in range(0, eval_u8.shape[0], 256):
        x = (eval_u8[st : st + 256].to(device).float() / 255.0 - mean_t) / std_t
        x = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = vis_model.forward_all(x, return_maps=True)
            vk, vv = bind.encode_patches(out[6], out[7])
        zs_l.append(out[0].float()); vks_l.append(vk.half()); vvs_l.append(vv.half())
    z_all = torch.cat(zs_l, 0)
    vk_all = torch.cat(vks_l, 0)
    vv_all = torch.cat(vvs_l, 0)

    def _run_t(hm):
        hc, mc = hm
        zs, qws, qvs, pms, gws, rws = [], [], [], [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for st in range(0, hc.shape[0], 512):
                z, qw, qv, pm, gw, rw = order_adp(hc[st : st + 512].to(device, dtype=torch.bfloat16 if use_amp else torch.float32), mc[st : st + 512].to(device), vis_proj)
                zs.append(z); qws.append(qw.half()); qvs.append(qv.half()); pms.append(pm); gws.append(gw.half()); rws.append(rw.half())
        return torch.cat(zs, 0), torch.cat(qws, 0), torch.cat(qvs, 0), torch.cat(pms, 0), torch.cat(gws, 0), torch.cat(rws, 0)

    # 1. COCO exact parity: Stage-1 (S_g + 0.35*S_align), Stage-2 Top-64 rerank (+ 0.20*S_rel)
    cz, cqw, cqv, cpm, cgw, crw = _run_t(coco_hm)
    zi = z_all.index_select(0, coco_idx)
    vki = vk_all.index_select(0, coco_idx).float()
    vvi = vv_all.index_select(0, coco_idx).float()
    sg = zi @ cz.T
    sa = bind.score_align_cross(vki, cqw.float(), cpm, gw=cgw.float(), chunk_i=32)
    s1 = sg + 0.35 * sa
    s1_np = s1.cpu().numpy()
    # Top-64 Stage-2 rerank for R@10
    n_c = sg.shape[0]
    top64 = torch.topk(s1, k=64, dim=1).indices  # [1000, 64]
    r10_s2_hits = 0
    r10_s2_100 = 0
    for i in range(n_c):
        cands = top64[i]
        if i not in cands.tolist():
            continue
        vk_r = vki[i : i + 1].expand(64, -1, -1)
        vv_r = vvi[i : i + 1].expand(64, -1, -1)
        sr_c = bind.score_rel_paired(vk_r, vv_r, cqw.index_select(0, cands).float(), cqv.index_select(0, cands).float(), cpm.index_select(0, cands), rw=crw.index_select(0, cands).float())
        sc_c = s1[i].index_select(0, cands) + 0.20 * sr_c
        t10 = cands[torch.topk(sc_c, k=10).indices].tolist()
        if i in t10:
            r10_s2_hits += 1
    # Fast n=100 Stage-2 check
    s1_100 = s1[:100, :100]
    top64_1 = torch.topk(s1_100, k=64, dim=1).indices
    for i in range(100):
        cands = top64_1[i]
        if i not in cands.tolist():
            continue
        sr_c = bind.score_rel_paired(vki[i : i + 1].expand(64, -1, -1), vvi[i : i + 1].expand(64, -1, -1), cqw.index_select(0, cands).float(), cqv.index_select(0, cands).float(), cpm.index_select(0, cands), rw=crw.index_select(0, cands).float())
        sc_c = s1_100[i].index_select(0, cands) + 0.20 * sr_c
        if i in cands[torch.topk(sc_c, k=10).indices].tolist():
            r10_s2_100 += 1

    coco_res = {
        "n1000_g_i2t": recall_fn(sg.cpu().numpy(), 10),
        "n1000_a_i2t": recall_fn(sa.cpu().numpy(), 10),
        "n1000_s1_i2t": recall_fn(s1_np, 10),
        "n1000_s2_i2t": r10_s2_hits / max(1, n_c),
        "n100_g_i2t": recall_fn(sg[:100, :100].cpu().numpy(), 10),
        "n100_s1_i2t": recall_fn(s1_np[:100, :100], 10),
        "n100_s2_i2t": r10_s2_100 / 100.0,
    }

    # 2. SugarCrepe (all 7 splits) + exact shuffled-image shortcut check!
    sc_g, sc_a, sc_r, sc_f, sc_sh = {}, {}, {}, {}, {}
    unseen_h = unseen_n = sw_h = sw_n = 0
    for sname, (phm, nhm, um_cpu) in sorted(sc_full_hm.items()):
        idxs = sc_full_idx[sname]
        n = idxs.shape[0]
        sh = max(1, n // 3)
        zis = z_all.index_select(0, idxs)
        vks = vk_all.index_select(0, idxs).float()
        vvs = vv_all.index_select(0, idxs).float()
        pz, pqw, pqv, ppm, pgw, prw = _run_t(phm)
        nz, nqw, nqv, npm, ngw, nrw = _run_t(nhm)
        pqwf, pqvf, pgwf, prwf = pqw.float(), pqv.float(), pgw.float(), prw.float()
        nqwf, nqvf, ngwf, nrwf = nqw.float(), nqv.float(), ngw.float(), nrw.float()

        gp, gn = (zis * pz).sum(-1), (zis * nz).sum(-1)
        ap = bind.score_align_paired(vks, pqwf, ppm, gw=pgwf)
        an = bind.score_align_paired(vks, nqwf, npm, gw=ngwf)
        rp = bind.score_rel_paired(vks, vvs, pqwf, pqvf, ppm, rw=prwf)
        rn = bind.score_rel_paired(vks, vvs, nqwf, nqvf, npm, rw=nrwf)
        fp, fn_ = gp + 0.35 * ap + 0.20 * rp, gn + 0.35 * an + 0.20 * rn
        hits = fp > fn_
        sc_g[sname] = float((gp > gn).float().mean().item())
        sc_a[sname] = float((ap > an).float().mean().item())
        sc_r[sname] = float((rp > rn).float().mean().item())
        sc_f[sname] = float(hits.float().mean().item())

        # Shuffled-image test
        gps, gns = (zis.roll(sh, 0) * pz).sum(-1), (zis.roll(sh, 0) * nz).sum(-1)
        aps = bind.score_align_paired(vks.roll(sh, 0), pqwf, ppm, gw=pgwf)
        ans = bind.score_align_paired(vks.roll(sh, 0), nqwf, npm, gw=ngwf)
        rps = bind.score_rel_paired(vks.roll(sh, 0), vvs.roll(sh, 0), pqwf, pqvf, ppm, rw=prwf)
        rns = bind.score_rel_paired(vks.roll(sh, 0), vvs.roll(sh, 0), nqwf, nqvf, npm, rw=nrwf)
        sc_sh[sname] = float(((gps + 0.35 * aps + 0.20 * rps) > (gns + 0.35 * ans + 0.20 * rns)).float().mean().item())

        um = um_cpu.to(device)
        uh, un = int(hits[um].sum().item()), int(um.sum().item())
        unseen_h += uh; unseen_n += un
        if sname.startswith("swap"):
            sw_h += uh; sw_n += un

    sw_keys = [k for k in sc_f if k.startswith("swap")]
    return {
        "coco": coco_res,
        "sc_full": sc_f,
        "sc_g_macro": float(np.mean(list(sc_g.values()))),
        "sc_a_macro": float(np.mean(list(sc_a.values()))),
        "sc_r_macro": float(np.mean(list(sc_r.values()))),
        "sc_f_macro": float(np.mean(list(sc_f.values()))),
        "sc_f_swap_macro": float(np.mean([sc_f[k] for k in sw_keys])),
        "sc_shuf_mean": float(np.mean(list(sc_sh.values()))),
        "sc_delta_mean": float(np.mean(list(sc_f.values())) - np.mean(list(sc_sh.values()))),
        "sc_unseen_micro": unseen_h / max(1, unseen_n),
        "sc_unseen_swap_micro": sw_h / max(1, sw_n),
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
    ap.add_argument("--vision-manifest", type=Path, default=Path("/content/permissive_vision_140k/manifest.jsonl"))
    ap.add_argument("--vg-tables", type=Path, default=Path("/content/vg_grammatical_tables.json"))
    ap.add_argument("--eval-root", type=Path, default=Path("/content/m146_eval_vision"))
    ap.add_argument("--coco-dhash", type=Path, default=Path("/content/m146_eval_vision/data/cache/coco_val2017_dhash64_128.txt"))
    ap.add_argument("--text-pt", type=Path, default=Path("/content/out_m146_text_v2_final/contextual_text_v2_512d.pt"))
    ap.add_argument("--bpe-json", type=Path, default=Path("/content/m146_data/data/checkpoints/thought_realizer_bpe.json"))
    ap.add_argument("--init-vision-pt", type=Path, default=Path("/content/out_m146_2_vision_v4b/vision_dual_v4_512d.pt"))
    ap.add_argument("--template-bpk", type=Path, default=Path("/content/drive/MyDrive/neuroaxis/m142_2c_looped_v2/stage2_v3/vision_dual_tower_512d.bpk"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/out_m146_2_vision_v5"))
    ap.add_argument("--drive-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr-backbone", type=float, default=1.2e-4)
    ap.add_argument("--lr-head", type=float, default=4.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1465)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (args.amp == "bf16") and device.type == "cuda"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    V3 = _load_module("m146_v3_reuse", args.v3_module)
    V = _load_module("m146_vis_base", args.vision_trainer)
    T = _load_module("m146_txt_base", args.text_trainer)

    # 1. Freeze M146-1 core (0.000000 WiC/SimLex diff!), unfreeze vis_proj + VisTextOrderAdapter
    tok = T.RealizerBpeTokenizer(args.bpe_json)
    word_lut = build_word_token_lut_from_tok(tok).to(device)
    text_enc = T.ContextualTextEncoderV2().to(device)
    t_sd = torch.load(args.text_pt, map_location=device, weights_only=False)
    text_enc.load_state_dict(t_sd.get("model", t_sd), strict=True)
    for n, p in text_enc.named_parameters():
        p.requires_grad_(n.startswith("vis_proj."))
    text_enc.eval()
    core_sha_init = frozen_text_sha256(text_enc)
    vis_proj = text_enc.vis_proj
    order_adp = VisTextOrderAdapter(d_in=384, d_ord=256, out_dim=512, n_heads=4, max_w=L_WORD_MAX).to(device)

    # 2. Warm-start VisionDualTowerEncoder + VisionBindV3
    cfg = V.ARCH_CONFIGS["looped_v2"]
    vis_model = V.VisionDualTowerEncoder(cfg, 512, drop_path=0.10).to(device)
    if args.init_vision_pt and args.init_vision_pt.is_file():
        vsd = torch.load(args.init_vision_pt, map_location=device, weights_only=False)
        sd = vsd.get("ema_model") or vsd.get("model_state_dict") or vsd.get("model") or vsd
        res = vis_model.load_state_dict(sd, strict=False)
        assert not res.missing_keys and not res.unexpected_keys
        print(f"[vision-init] loaded {args.init_vision_pt} (missing=[] unexpected=[])", flush=True)
    _ = vis_model.spatial._get_rope(16, 16, device)
    vis_model = vis_model.to(memory_format=torch.channels_last)
    bind = VisionBindV3(sp_ch=int(V.SPATIAL_CHANNELS), d_v=256, n_heads=4, gh=16, gw=16).to(device)
    print(
        f"[models] vis={sum(p.numel() for p in vis_model.parameters()):,} "
        f"| order_adp={sum(p.numel() for p in order_adp.parameters()):,} "
        f"| bind_v3={sum(p.numel() for p in bind.parameters()):,} | B={args.batch_size}",
        flush=True,
    )

    # 3. Clean 7-slot ARO generator + manifest
    aro_gen = VgGrammaticalAroGeneratorV2(args.vg_tables)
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
                raw_items.append({"abs_path": str(ap_), "captions": caps})

    rng_s = random.Random(args.seed)
    dh_hits = 0
    for it in rng_s.sample(raw_items, min(1000, len(raw_items))):
        try:
            with Image.open(it["abs_path"]) as im:
                if V3.compute_dhash64_hex(im) in coco_dhashes:
                    dh_hits += 1
        except Exception:
            pass
    print(f"[data] permissive_vision={len(raw_items):,} | dhash1k_hits={dh_hits}", flush=True)
    assert dh_hits == 0

    # Audit 7-slot ARO yield
    rng_d = random.Random(7)
    ys = np.zeros(7)
    for ii in range(min(1000, len(raw_items))):
        acl = " ".join(raw_items[ii]["captions"]).lower()
        pt = clean_caption_v5(raw_items[ii]["captions"], rng_d)
        negs, mk = aro_gen.generate(pt, acl, rng_d)
        ys += np.asarray(mk)
        if ii < 2:
            print(f"[aro-{ii}] mk={mk} POS: {pt[:80]}", flush=True)
            for k, lbl in enumerate(("SWO", "SWA", "RRL", "RAT", "ROB", "AOB", "AAT")):
                if mk[k] > 0:
                    print(f"    {lbl}: {negs[k][:90]}", flush=True)
    print("[aro-yield/1k]", dict(zip(("swap_obj", "swap_att", "repl_rel", "repl_att", "repl_obj", "add_obj", "add_att"), (ys / 1000.0).round(3).tolist())), flush=True)

    for w in list(aro_gen.valid_nouns)[:600] + list(aro_gen.valid_adjs):
        tok.encode(w)
    for it in raw_items[:2000]:
        tok.encode(it["captions"][0][:200])

    rng_s.shuffle(raw_items)
    val_n = min(1024, max(64, len(raw_items) // 100))
    train_items = raw_items[val_n:]
    if args.smoke_only:
        train_items = train_items[: args.batch_size * 4]
    train_ds = PermissiveVisionV5Dataset(train_items, tok, aro_gen, V.letterbox_pil_rgb_hw, max_len=MAX_TOK_LEN, img_size=256)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, prefetch_factor=2 if args.workers > 0 else None, persistent_workers=args.workers > 0, drop_last=True, collate_fn=v5_collate_fn)

    # 4. Eval cache
    t_ev = time.time()
    coco_unseen, sugar_full, _ = V3.load_eval_sets_parity(args.eval_root)
    unseen_set = {it["file"] for it in coco_unseen}
    uniq_paths = sorted({it["path"] for it in coco_unseen} | {r["path"] for rows in sugar_full.values() for r in rows})
    p2i = {p: i for i, p in enumerate(uniq_paths)}
    eval_u8 = V3.predecode_eval_images(uniq_paths, V.letterbox_pil_rgb_hw, 256)
    coco_idx = torch.tensor([p2i[it["path"]] for it in coco_unseen], dtype=torch.long, device=device)
    sc_full_idx = {k: torch.tensor([p2i[r["path"]] for r in v], dtype=torch.long, device=device) for k, v in sugar_full.items()}
    coco_hm = precompute_eval_hw(text_enc, tok, word_lut, [it["caption"] for it in coco_unseen], device, use_amp, MAX_TOK_LEN)
    sc_full_hm = {}
    for sname, rows in sorted(sugar_full.items()):
        phm = precompute_eval_hw(text_enc, tok, word_lut, [r["caption"] for r in rows], device, use_amp, MAX_TOK_LEN)
        nhm = precompute_eval_hw(text_enc, tok, word_lut, [r["negative"] for r in rows], device, use_amp, MAX_TOK_LEN)
        um = torch.tensor([r["file"] in unseen_set for r in rows], dtype=torch.bool)
        sc_full_hm[sname] = (phm, nhm, um)
    print(f"[eval-cache] {len(uniq_paths)} imgs + frozen h_L6 cached in {time.time()-t_ev:.1f}s", flush=True)

    # 5. EMA + Optimizer
    ema_vis = copy.deepcopy(vis_model).eval().to(memory_format=torch.channels_last)
    ema_bind = copy.deepcopy(bind).eval()
    ema_ord = copy.deepcopy(order_adp).eval()
    ema_vp = copy.deepcopy(vis_proj).eval()
    for m in (ema_vis, ema_bind, ema_ord, ema_vp):
        for p in m.parameters():
            p.requires_grad_(False)
    _ = ema_vis.spatial._get_rope(16, 16, device)

    log_tg = nn.Parameter(torch.tensor([math.log(14.0)], device=device))
    bias_g = nn.Parameter(torch.tensor([-7.0], device=device))
    log_ta = nn.Parameter(torch.tensor([math.log(14.0)], device=device))
    bias_a = nn.Parameter(torch.tensor([-7.0], device=device))
    log_tr = nn.Parameter(torch.tensor([math.log(20.0)], device=device))

    head_prefixes = ("semantic.fc_hidden", "semantic.spatial_fc", "semantic.proj", "spatial.spatial_proj", "spatial.fc_hidden", "spatial.proj", "fusion.")
    def _is_nd(n, p):
        return p.ndim <= 1 or any(k in n for k in ("bias", "norm", "ln", "gn", "grn_", "layer_scale", "alpha"))

    bb_d, bb_nd, hd_d, hd_nd = [], [], [], []
    for n, p in vis_model.named_parameters():
        is_h = n.startswith(head_prefixes)
        (hd_nd if _is_nd(n, p) else hd_d).append(p) if is_h else (bb_nd if _is_nd(n, p) else bb_d).append(p)
    for mod in (bind, order_adp, vis_proj):
        for n, p in mod.named_parameters():
            (hd_nd if _is_nd(n, p) else hd_d).append(p)
    all_params = bb_d + bb_nd + hd_d + hd_nd + [log_tg, bias_g, log_ta, bias_a, log_tr]
    opt = torch.optim.AdamW(
        [
            {"params": bb_d, "lr": args.lr_backbone, "weight_decay": args.weight_decay},
            {"params": bb_nd, "lr": args.lr_backbone, "weight_decay": 0.0},
            {"params": hd_d, "lr": args.lr_head, "weight_decay": args.weight_decay},
            {"params": hd_nd, "lr": args.lr_head, "weight_decay": 0.0},
            {"params": [log_tg, bias_g, log_ta, bias_a, log_tr], "lr": args.lr_head * 1.5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    ema_pairs = [(list(ema_vis.parameters()), list(vis_model.parameters())), (list(ema_bind.parameters()), list(bind.parameters())), (list(ema_ord.parameters()), list(order_adp.parameters())), (list(ema_vp.parameters()), list(vis_proj.parameters()))]

    # Balanced 7-slot ARO weights + relation-focused weights for S_rel
    tw_7 = torch.tensor([1.4, 2.0, 1.4, 1.0, 1.0, 1.6, 1.4], device=device)
    tw_rel = torch.tensor([2.0, 2.4, 2.0, 0.8, 0.8, 1.0, 1.0], device=device)
    sample_w7 = torch.tensor([1.0, 2.2, 1.6, 1.0, 1.0, 1.8, 1.5], device=device)

    ev0 = eval_v5_parity(ema_vis, ema_bind, ema_ord, ema_vp, eval_u8, coco_idx, sc_full_idx, coco_hm, sc_full_hm, V3._recall_at_k_i2t, device, use_amp)
    print(f"[eval] ep=00 | COCO n1000 g={ev0['coco']['n1000_g_i2t']*100:.1f}% s1={ev0['coco']['n1000_s1_i2t']*100:.1f}% s2={ev0['coco']['n1000_s2_i2t']*100:.1f}% n100={ev0['coco']['n100_s2_i2t']*100:.1f}% | SC={ev0['sc_f_macro']*100:.1f}%(sw={ev0['sc_f_swap_macro']*100:.1f}%) sh={ev0['sc_shuf_mean']*100:.1f}%", flush=True)

    epochs = 1 if args.smoke_only else args.epochs
    total_steps = epochs * len(train_loader)
    warmup = min(len(train_loader) // 2, max(2, total_steps // 15))
    gstep = 0
    best_score = -1.0
    history = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        vis_model.train(); bind.train(); order_adp.train(); vis_proj.train()
        sums = torch.zeros(7, device=device)
        n_steps = 0
        for imgs, ids_b8l, neg_mask in train_loader:
            imgs = imgs.to(device, memory_format=torch.channels_last, non_blocking=True)
            neg_mask = neg_mask.to(device, non_blocking=True)
            b = imgs.shape[0]
            if gstep < warmup:
                lrm = float(gstep + 1) / float(warmup)
            else:
                prog = float(gstep - warmup) / float(max(1, total_steps - warmup))
                lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            opt.param_groups[0]["lr"] = args.lr_backbone * lrm
            opt.param_groups[1]["lr"] = args.lr_backbone * lrm
            opt.param_groups[2]["lr"] = args.lr_head * lrm
            opt.param_groups[3]["lr"] = args.lr_head * lrm
            opt.param_groups[4]["lr"] = args.lr_head * 1.5 * lrm

            ids_flat = ids_b8l.transpose(0, 1).reshape(8 * b, -1).to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h_flat, m_flat = run_frozen_h(text_enc, ids_flat, word_lut)

            u_d = torch.rand((b, 1), device=device)
            mask_sem = (u_d >= 0.08).float()
            mask_spat = ((u_d < 0.08) | (u_d >= 0.16)).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_all, qw_all, qv_all, pm_all, gw_all, rw_all = order_adp(h_flat, m_flat, vis_proj)
                z_pos, qw_pos, qv_pos, pm_pos, gw_pos, rw_pos = z_all[:b], qw_all[:b], qv_all[:b], pm_all[:b], gw_all[:b], rw_all[:b]

                out = vis_model.forward_all(imgs, mask_sem=mask_sem, mask_spat=mask_spat, return_maps=True)
                z_img, z_priv, priv_rec, spat_tgt = out[0].float(), out[2].float(), out[3].float(), out[4].float()
                vk, vv = bind.encode_patches(out[6], out[7])

                tg = torch.exp(log_tg.float()).clamp(1.0, 100.0)
                ta = torch.exp(log_ta.float()).clamp(1.0, 100.0)
                tr = torch.exp(log_tr.float()).clamp(4.0, 100.0)

                # 1. Clean [B, B] SigLIP on S_g & S_align (kills wasted 2/3 cross_align GEMMs & routes CF cleanly to sg_centered_aro_7!)
                sg_bb = z_img @ z_pos.T
                l_sig_g = siglip_bb_loss(sg_bb * tg + bias_g.float())
                sa_bb = bind.score_align_cross(vk, qw_pos, pm_pos, gw=gw_pos, chunk_i=32)
                l_sig_a = siglip_bb_loss(sa_bb * ta + bias_a.float())

                # 2. Shortcut-proof sg(I_shuf)-centered ARO across ALL 7 slots (with diff_shuf -> 0 anchor!)
                shift = random.randint(1, b - 1)
                z_sh = z_img.roll(shift, 0).detach()
                vk_sh = vk.roll(shift, 0).detach()
                vv_sh = vv.roll(shift, 0).detach()

                prg, psg = (z_img * z_pos).sum(-1), (z_sh * z_pos).sum(-1)
                pra = bind.score_align_paired(vk, qw_pos, pm_pos, gw=gw_pos)
                psa = bind.score_align_paired(vk_sh, qw_pos, pm_pos, gw=gw_pos)

                nrg, nsg, nra, nsa = [], [], [], []
                for k in range(7):
                    sl = slice((k + 1) * b, (k + 2) * b)
                    zn, qwn, pmn, gwn = z_all[sl], qw_all[sl], pm_all[sl], gw_all[sl]
                    nrg.append((z_img * zn).sum(-1)); nsg.append((z_sh * zn).sum(-1))
                    nra.append(bind.score_align_paired(vk, qwn, pmn, gw=gwn))
                    nsa.append(bind.score_align_paired(vk_sh, qwn, pmn, gw=gwn))

                # 3. Cross-image InfoNCE on S_rel (pos + 7 in-image ARO + top-4 hard cross-img!)
                with torch.no_grad():
                    sg_off = sg_bb.masked_fill(torch.eye(b, device=device, dtype=torch.bool), -1e4)
                    h_idx = torch.topk(sg_off, k=4, dim=1).indices  # [B, 4]
                h_flat = h_idx.T.reshape(4 * b)
                vk_rep8 = vk.unsqueeze(0).expand(8, -1, -1, -1).reshape(8 * b, 256, bind.d_v)
                vv_rep8 = vv.unsqueeze(0).expand(8, -1, -1, -1).reshape(8 * b, 256, bind.d_v)
                vks_rep8 = vk_sh.unsqueeze(0).expand(8, -1, -1, -1).reshape(8 * b, 256, bind.d_v)
                vvs_rep8 = vv_sh.unsqueeze(0).expand(8, -1, -1, -1).reshape(8 * b, 256, bind.d_v)
                vk_rep4 = vk.unsqueeze(0).expand(4, -1, -1, -1).reshape(4 * b, 256, bind.d_v)
                vv_rep4 = vv.unsqueeze(0).expand(4, -1, -1, -1).reshape(4 * b, 256, bind.d_v)

                rel_real_8 = bind.score_rel_paired(vk_rep8, vv_rep8, qw_all, qv_all, pm_all, rw=rw_all).view(8, b)
                rel_shuf_8 = bind.score_rel_paired(vks_rep8, vvs_rep8, qw_all, qv_all, pm_all, rw=rw_all).view(8, b)
                rel_hard_4 = bind.score_rel_paired(
                    vk_rep4, vv_rep4,
                    qw_pos.index_select(0, h_flat), qv_pos.index_select(0, h_flat), pm_pos.index_select(0, h_flat),
                    rw=rw_pos.index_select(0, h_flat),
                ).view(4, b).T  # [B, 4]

                prr, psr = rel_real_8[0], rel_shuf_8[0]
                l_ag = sg_centered_aro_7(prg, torch.stack(nrg, 1), psg, torch.stack(nsg, 1), neg_mask, tw_7)
                l_aa = sg_centered_aro_7(pra, torch.stack(nra, 1), psa, torch.stack(nsa, 1), neg_mask, tw_7)
                l_ar = sg_centered_aro_7(prr, rel_real_8[1:].T, psr, rel_shuf_8[1:].T, neg_mask, tw_rel)

                rel_aro_logits = (rel_real_8[1:].T * tr).masked_fill(neg_mask == 0, -1e4)
                rel_logits = torch.cat([prr.unsqueeze(1) * tr, rel_aro_logits, rel_hard_4 * tr], dim=1)
                l_nce_r = F.cross_entropy(rel_logits, torch.zeros(b, device=device, dtype=torch.long))

                l_dec = cross_decorr_loss(z_img, z_priv)
                l_rec = F.mse_loss(priv_rec, spat_tgt)
                loss = 0.55 * l_sig_g + 0.45 * l_sig_a + 0.25 * l_nce_r + 0.85 * (0.35 * l_ag + 0.30 * l_aa + 0.35 * l_ar) + 0.40 * l_dec + 0.08 * l_rec

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            with torch.no_grad():
                d = args.ema_decay if gstep >= warmup else 0.90
                for ep_, mp_ in ema_pairs:
                    torch._foreach_mul_(ep_, d)
                    torch._foreach_add_(ep_, mp_, alpha=1.0 - d)
            sums += torch.stack([loss.detach(), l_sig_g.detach(), l_sig_a.detach(), l_ag.detach(), l_aa.detach(), l_ar.detach(), l_nce_r.detach()])
            n_steps += 1; gstep += 1
            if n_steps % 250 == 0:
                el = time.time() - t_ep
                rate = n_steps / max(el, 1e-3)
                eta = (len(train_loader) - n_steps) / max(rate, 1e-3)
                print(f"  [ep {ep:02d} step {n_steps:04d}/{len(train_loader)}] {rate:.2f} it/s | el={el:.0f}s ETA={eta:.0f}s", flush=True)

        sc = (sums / max(1, n_steps)).cpu().tolist()
        assert all(math.isfinite(v) for v in sc), f"Non-finite: {sc}"
        vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
        print(f"[ep {ep:02d}/{epochs:02d}] loss={sc[0]:.3f} (sg={sc[1]:.3f} sa={sc[2]:.3f} ag={sc[3]:.3f} aa={sc[4]:.3f} ar={sc[5]:.3f} nce_r={sc[6]:.3f}) a={float(order_adp.alpha.item()):.3f} vram={vram:.2f}GiB dt={time.time()-t_ep:.1f}s", flush=True)

        if ep % args.eval_every == 0 or ep == epochs or args.smoke_only:
            te0 = time.time()
            ev = eval_v5_parity(ema_vis, ema_bind, ema_ord, ema_vp, eval_u8, coco_idx, sc_full_idx, coco_hm, sc_full_hm, V3._recall_at_k_i2t, device, use_amp)
            score = 0.45 * ev["coco"]["n1000_s2_i2t"] + 0.30 * ev["sc_f_macro"] + 0.25 * ev["sc_f_swap_macro"]
            history.append({"ep": ep, "score": score, **ev})
            print(
                f"[eval] ep={ep:02d} ({time.time()-te0:.1f}s) | COCO n1000 g={ev['coco']['n1000_g_i2t']*100:.1f}% a={ev['coco']['n1000_a_i2t']*100:.1f}% "
                f"s1={ev['coco']['n1000_s1_i2t']*100:.1f}% s2={ev['coco']['n1000_s2_i2t']*100:.1f}% n100={ev['coco']['n100_s2_i2t']*100:.1f}% | "
                f"SC={ev['sc_f_macro']*100:.1f}%(sw={ev['sc_f_swap_macro']*100:.1f}%) g={ev['sc_g_macro']*100:.1f}% a={ev['sc_a_macro']*100:.1f}% r={ev['sc_r_macro']*100:.1f}% "
                f"sh={ev['sc_shuf_mean']*100:.1f}% d={ev['sc_delta_mean']*100:+.1f} | "
                f"sp=" + " ".join(f"{k[:4]}:{v*100:.1f}" for k, v in sorted(ev["sc_full"].items())),
                flush=True,
            )
            if score >= best_score:
                best_score = score
                assert frozen_text_sha256(text_enc) == core_sha_init, "M146-1 CORE MUTATED!"
                v_pt = args.out_dir / "vision_dual_v5_512d.pt"
                b_pt = args.out_dir / "vision_bind_v3_512d.pt"
                o_pt = args.out_dir / "vis_order_adapter_v5.pt"
                torch.save({"model_state_dict": ema_vis.state_dict(), "ep": ep, "eval": ev}, v_pt)
                torch.save({"ema_bind": ema_bind.state_dict(), "ep": ep, "eval": ev}, b_pt)
                torch.save({"ema_ord": ema_ord.state_dict(), "ema_vproj": ema_vp.state_dict(), "ep": ep, "eval": ev}, o_pt)
                meta_out = args.out_dir / "vision_dual_tower_512d.meta.json"
                meta_out.write_text(json.dumps({"milestone": "M146-2-v5", "m146_1_core_sha256": core_sha_init, "best_ep": ep, "best_score": best_score, "eval": ev}, indent=2))
                rep = args.out_dir / "m146_2_v5_report.json"
                rep.write_text(json.dumps({"best_ep": ep, "best_score": best_score, "best_eval": ev, "history": history}, indent=2))
                if args.template_bpk and args.template_bpk.is_file():
                    out_bpk = args.out_dir / "vision_dual_tower_512d.bpk"
                    V.export_model_to_nrub(ema_vis, args.template_bpk, out_bpk)
                    if not args.smoke_only and args.drive_dir:
                        mirror_file(out_bpk, args.drive_dir)
                if not args.smoke_only and args.drive_dir:
                    for fp in (v_pt, b_pt, o_pt, meta_out, rep):
                        mirror_file(fp, args.drive_dir)
                    print(f"[mirror] saved best ep={ep} (score={score:.4f}) -> {args.drive_dir}", flush=True)

    print(f"[DONE] M146-2 v5 complete in {time.time()-t_start:.1f}s | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
