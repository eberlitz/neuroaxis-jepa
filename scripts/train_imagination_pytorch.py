#!/usr/bin/env python3
"""PyTorch BF16 trainer for M66/M92 detached Vision Imagination renderers (`arm_b` + `arm_c_ref`).

Exact architecture and NRUB v1 `.bpk` mirror of:
  - `crates/neuroaxis-workspace/src/vision_dual_tower.rs` (frozen `VisionDualTowerEncoder` @ 128x128)
  - `crates/neuroaxis-workspace/src/imagination_renderer.rs` (`ImaginationRenderer`, `VisualRefEncoder`,
    `RefGuidedImaginationRenderer`)

Reads existing `imagination_arm_b_512d.bpk` (134 tensors) and `imagination_arm_c_ref_512d.bpk`
(178 tensors) strictly READ-ONLY as NRUB byte-layout templates.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None
    nn = None
    F = None
    DataLoader = object
    Dataset = object

HUB_DIM = 512
PRIVATE_DIM = 128
SPATIAL_CHANNELS = 320
VISION_INPUT_SIZE = 128
DEFAULT_ALPHA_MIN = 0.05
DEFAULT_ALPHA_MAX = 8.0
DEFAULT_RMS_EPS = 1e-6
RUST_VISION_MEAN = (0.481, 0.458, 0.408)
RUST_VISION_STD = (0.268, 0.261, 0.276)


def vision_groups_for(channels: int) -> int:
    for g in (16, 8, 4, 2, 1):
        if channels >= g * 8 and channels % g == 0:
            return g
    return 1


def raw_from_alpha(alpha: float) -> float:
    x = max(alpha - DEFAULT_ALPHA_MIN, 1e-4)
    return math.log(math.expm1(x)) if x < 20.0 else x


# ---------------------------------------------------------------------------
# Minimal CBOR decoder & exact `NRUB` v1 checkpoint reader/writer
# ---------------------------------------------------------------------------
def read_cbor(buf: bytes, pos: int = 0) -> Tuple[object, int]:
    b = buf[pos]
    pos += 1
    major, add = b >> 5, b & 0x1F
    if add < 24:
        val = add
    elif add == 24:
        val = buf[pos]
        pos += 1
    elif add == 25:
        val = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
    elif add == 26:
        val = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
    elif add == 27:
        val = struct.unpack_from(">Q", buf, pos)[0]
        pos += 8
    else:
        raise ValueError(f"unsupported CBOR add={add}")
    if major == 0:
        return val, pos
    if major == 1:
        return -1 - val, pos
    if major == 2:
        return buf[pos : pos + val], pos + val
    if major == 3:
        return buf[pos : pos + val].decode("utf-8"), pos + val
    if major == 4:
        arr = []
        for _ in range(val):
            v, pos = read_cbor(buf, pos)
            arr.append(v)
        return arr, pos
    if major == 5:
        d = {}
        for _ in range(val):
            k, pos = read_cbor(buf, pos)
            v, pos = read_cbor(buf, pos)
            d[k] = v
        return d, pos
    if major == 7:
        if add == 20:
            return False, pos
        if add == 21:
            return True, pos
        if add == 22:
            return None, pos
    raise ValueError(f"unsupported CBOR major={major} add={add}")


class NrubCheckpoint:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        magic, ver, meta_len = struct.unpack_from("<4sHI", raw, 0)
        if magic != b"NRUB" or ver != 1:
            raise ValueError(f"{path}: unexpected NRUB header magic={magic!r} ver={ver}")
        raw_end = 10 + meta_len
        meta, _ = read_cbor(raw[10:raw_end])
        aligned_start = (raw_end + 255) & ~255
        self.data_start = aligned_start
        self.header = raw[: self.data_start]
        self.payload = bytearray(raw[self.data_start :])
        self.tensors: Dict[str, dict] = meta["tensors"]
        max_end = max(v["data_offsets"][1] for v in self.tensors.values())
        if len(self.payload) != max_end:
            raise ValueError(
                f"{path}: NRUB payload length mismatch {len(self.payload)} vs max_offset={max_end}"
            )

    def get_numpy(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        if info["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32 dtype, got {info['dtype']}")
        s, e = info["data_offsets"]
        arr = np.frombuffer(self.payload, dtype="<f4", count=(e - s) // 4, offset=s)
        return arr.reshape(info["shape"]).copy()

    def set_numpy(self, name: str, arr: np.ndarray) -> None:
        info = self.tensors[name]
        if list(arr.shape) != list(info["shape"]):
            raise ValueError(f"{name}: shape mismatch {list(arr.shape)} vs {info['shape']}")
        s, e = info["data_offsets"]
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        if len(raw) != (e - s):
            raise ValueError(f"{name}: byte length mismatch {len(raw)} vs {e - s}")
        self.payload[s:e] = raw

    def save(self, out_path: str | Path) -> None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(self.header)
            f.write(self.payload)
        os.replace(tmp, out)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


if torch is not None:

    def load_conv2d(mod: nn.Conv2d, ck: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.weight")))
        if mod.bias is not None and f"{prefix}.bias" in ck.tensors:
            mod.bias.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.bias")))

    def load_linear(mod: nn.Linear, ck: NrubCheckpoint, prefix: str) -> None:
        # Burn Linear.weight is [in, out]; PyTorch is [out, in].
        mod.weight.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.weight").T.copy()))
        if mod.bias is not None and f"{prefix}.bias" in ck.tensors:
            mod.bias.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.bias")))

    def load_gn(mod: nn.GroupNorm, ck: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.gamma")))
        mod.bias.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.beta")))

    def load_ln(mod: nn.LayerNorm, ck: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.gamma")))
        mod.bias.data.copy_(torch.from_numpy(ck.get_numpy(f"{prefix}.beta")))

    def save_conv2d(mod: nn.Conv2d, set_fn, prefix: str) -> None:
        set_fn(f"{prefix}.weight", mod.weight.detach().float().cpu().numpy())
        if mod.bias is not None:
            set_fn(f"{prefix}.bias", mod.bias.detach().float().cpu().numpy())

    def save_linear(mod: nn.Linear, set_fn, prefix: str) -> None:
        set_fn(f"{prefix}.weight", mod.weight.detach().float().cpu().numpy().T.copy())
        if mod.bias is not None:
            set_fn(f"{prefix}.bias", mod.bias.detach().float().cpu().numpy())

    def save_gn(mod: nn.GroupNorm, set_fn, prefix: str) -> None:
        set_fn(f"{prefix}.gamma", mod.weight.detach().float().cpu().numpy())
        set_fn(f"{prefix}.beta", mod.bias.detach().float().cpu().numpy())

    # -----------------------------------------------------------------------
    # Frozen VisionDualTowerEncoder (exact mirror of vision_dual_tower.rs)
    # -----------------------------------------------------------------------
    def rms_normalize(x: torch.Tensor, eps: float = DEFAULT_RMS_EPS) -> torch.Tensor:
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf / rms).to(dtype=x.dtype)

    def build_2d_rope(gh: int, gw: int, head_dim: int, device: torch.device):
        half_max = 0.5 * float(max(gh, gw, 1))
        half_h = 0.5 * float(max(gh, 1))
        half_w = 0.5 * float(max(gw, 1))
        coords = []
        for gy in range(max(gh, 1)):
            cy = ((float(gy) + 0.5) - half_h) / half_max
            for gx in range(max(gw, 1)):
                cx = ((float(gx) + 0.5) - half_w) / half_max
                coords.append((cx, cy))
        half_dim = head_dim // 2
        x_pairs = half_dim // 2
        y_pairs = half_dim - x_pairs
        x_denom = float(max(x_pairs - 1, 1))
        y_denom = float(max(y_pairs - 1, 1))
        cos_l, sin_l = [], []
        for cx, cy in coords:
            rc, rs = [], []
            for k in range(x_pairs):
                theta = cx * math.pi * (8.0 ** (float(k) / x_denom))
                rc.append(math.cos(theta))
                rs.append(math.sin(theta))
            for k in range(y_pairs):
                theta = cy * math.pi * (8.0 ** (float(k) / y_denom))
                rc.append(math.cos(theta))
                rs.append(math.sin(theta))
            cos_l.append(rc)
            sin_l.append(rs)
        cos = torch.tensor(cos_l, dtype=torch.float32, device=device).view(1, 1, len(coords), half_dim)
        sin = torch.tensor(sin_l, dtype=torch.float32, device=device).view(1, 1, len(coords), half_dim)
        return cos, sin

    def apply_2d_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        x0, x1 = t[..., :half], t[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)

    class DualSeBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            mid = max(channels // 4, 16)
            self.fc1 = nn.Linear(channels, mid)
            self.fc2 = nn.Linear(mid, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = x.mean(dim=(2, 3))
            delta = (torch.tanh(self.fc2(F.gelu(self.fc1(s)))) * 0.20).unsqueeze(-1).unsqueeze(-1)
            return x + x * delta

    class ConvNeXtBlock(nn.Module):
        def __init__(self, channels: int, kernel_size: int = 5, expand: int = 3, use_v2: bool = False):
            super().__init__()
            mid = channels * expand
            pad = kernel_size // 2
            self.use_v2 = bool(use_v2)
            self.dw_conv = nn.Conv2d(channels, channels, kernel_size, padding=pad, groups=channels)
            self.gn = nn.GroupNorm(vision_groups_for(channels), channels)
            self.pw_expand = nn.Conv2d(channels, mid, 1)
            self.pw_proj = nn.Conv2d(mid, channels, 1)
            if self.use_v2:
                self.grn_gamma = nn.Parameter(torch.zeros(1, mid, 1, 1))
                self.grn_beta = nn.Parameter(torch.zeros(1, mid, 1, 1))
                self.layer_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.gn(self.dw_conv(x))
            h = F.gelu(self.pw_expand(h))
            if self.use_v2:
                hf = h.float()
                gx = (hf * hf).sum(dim=(2, 3), keepdim=True).clamp_min(1e-12).sqrt()
                nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
                g_out = self.grn_gamma.float() * (hf * nx) + self.grn_beta.float() + hf
                proj = self.pw_proj(g_out.to(dtype=h.dtype)) * self.layer_scale.to(dtype=h.dtype)
            else:
                proj = self.pw_proj(h)
            return x + proj

    class ConvNeXtPicoTower(nn.Module):
        def __init__(self, blocks, repeats, kernel_size, expand, use_v2, dim=HUB_DIM):
            super().__init__()
            b1, b2, b3 = [int(v) for v in blocks]
            self.repeats = tuple(max(int(v), 1) for v in repeats)
            self.stem_conv = nn.Conv2d(3, 64, 4, stride=4)
            self.stem_gn = nn.GroupNorm(vision_groups_for(64), 64)
            self.s1_down = nn.Conv2d(64, 96, 1)
            self.s1_gn = nn.GroupNorm(vision_groups_for(96), 96)
            self.s1_blocks = nn.ModuleList([ConvNeXtBlock(96, kernel_size, expand, use_v2) for _ in range(b1)])
            self.s2_down = nn.Conv2d(96, 192, 2, stride=2)
            self.s2_gn = nn.GroupNorm(vision_groups_for(192), 192)
            self.s2_blocks = nn.ModuleList([ConvNeXtBlock(192, kernel_size, expand, use_v2) for _ in range(b2)])
            self.s3_down = nn.Conv2d(192, SPATIAL_CHANNELS, 2, stride=2)
            self.s3_gn = nn.GroupNorm(vision_groups_for(SPATIAL_CHANNELS), SPATIAL_CHANNELS)
            self.s3_blocks = nn.ModuleList([ConvNeXtBlock(SPATIAL_CHANNELS, kernel_size, expand, use_v2) for _ in range(b3)])
            self.se3 = DualSeBlock(SPATIAL_CHANNELS)
            self.fc_hidden = nn.Linear(SPATIAL_CHANNELS * 2, dim)
            self.spatial_fc = nn.Linear(SPATIAL_CHANNELS * 2, dim)
            self.proj = nn.Linear(dim, dim)

        def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            x = F.gelu(self.stem_gn(self.stem_conv(images)))
            x = self.s1_gn(self.s1_down(x))
            for _ in range(self.repeats[0]):
                for blk in self.s1_blocks:
                    x = blk(x)
            x = self.s2_gn(self.s2_down(x))
            for _ in range(self.repeats[1]):
                for blk in self.s2_blocks:
                    x = blk(x)
            x = self.s3_gn(self.s3_down(x))
            for _ in range(self.repeats[2]):
                for blk in self.s3_blocks:
                    x = blk(x)
            feat = self.se3(x)
            _b, _c, hh, ww = feat.shape
            avg = feat.mean(dim=(2, 3))
            mx = feat.amax(dim=(2, 3))
            if hh >= 2 and ww >= 2:
                hm, wm = hh // 2, ww // 2
                horiz = (feat[:, :, :, :wm].mean(dim=(2, 3)) - feat[:, :, :, wm:].mean(dim=(2, 3))) * 0.5
                vert = (feat[:, :, :hm, :].mean(dim=(2, 3)) - feat[:, :, hm:, :].mean(dim=(2, 3))) * 0.5
            else:
                horiz = torch.zeros_like(avg)
                vert = torch.zeros_like(avg)
            hidden = F.gelu(self.fc_hidden(torch.cat([avg, mx], dim=1))) + F.gelu(
                self.spatial_fc(torch.cat([horiz, vert], dim=1))
            ) * 0.25
            return self.proj(hidden), feat

    class DualVitBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.scale = self.head_dim ** -0.5
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3)
            self.out_proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            b, seq, d = x.shape
            qkv = self.qkv(self.ln1(x))
            q = apply_2d_rope(qkv[..., :d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            k = apply_2d_rope(qkv[..., d : 2 * d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
            v = qkv[..., 2 * d :].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, seq, d)
            x = x + self.out_proj(ctx)
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class FrozenVisionDualTower(nn.Module):
        def __init__(self, arch_cfg: Optional[dict] = None, dim: int = HUB_DIM):
            super().__init__()
            ac = arch_cfg or {}
            self.dim = dim
            d_model = int(ac.get("ijepa_d_model", 256))
            n_heads = int(ac.get("ijepa_n_heads", 4))
            n_layers = int(ac.get("ijepa_n_layers", 6))
            d_ff = int(ac.get("ijepa_d_ff", 1024))
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.semantic = ConvNeXtPicoTower(
                blocks=ac.get("convnext_blocks", [2, 3, 4]),
                repeats=ac.get("convnext_repeats", [1, 1, 1]),
                kernel_size=int(ac.get("convnext_kernel", 5)),
                expand=int(ac.get("convnext_expand", 3)),
                use_v2=bool(ac.get("convnext_v2", False)),
                dim=dim,
            )
            self.patch_embed = nn.Conv2d(3, d_model, 16, stride=16)
            self.blocks = nn.ModuleList([DualVitBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
            self.ln_final = nn.LayerNorm(d_model)
            self.spatial_proj = nn.Linear(d_model, SPATIAL_CHANNELS)
            self.sp_fc_hidden = nn.Linear(d_model * 2, dim)
            self.sp_proj = nn.Linear(dim, dim)
            self.alpha_raw = nn.Parameter(torch.tensor([raw_from_alpha(1.0), raw_from_alpha(0.5)], dtype=torch.float32))
            self.shared_fc1 = nn.Linear(dim, dim)
            self.shared_fc2 = nn.Linear(dim, dim)
            self._rope_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        def load_nrub(self, path: str | Path) -> None:
            ck = NrubCheckpoint(path)
            s = self.semantic
            load_conv2d(s.stem_conv, ck, "semantic.stem_conv")
            load_gn(s.stem_gn, ck, "semantic.stem_gn")
            for tag, down, gn, blks in (
                ("s1", s.s1_down, s.s1_gn, s.s1_blocks),
                ("s2", s.s2_down, s.s2_gn, s.s2_blocks),
                ("s3", s.s3_down, s.s3_gn, s.s3_blocks),
            ):
                load_conv2d(down, ck, f"semantic.{tag}_down")
                load_gn(gn, ck, f"semantic.{tag}_gn")
                for i, blk in enumerate(blks):
                    p = f"semantic.{tag}_blocks.{i}"
                    load_conv2d(blk.dw_conv, ck, f"{p}.dw_conv")
                    load_gn(blk.gn, ck, f"{p}.gn")
                    load_conv2d(blk.pw_expand, ck, f"{p}.pw_expand")
                    load_conv2d(blk.pw_proj, ck, f"{p}.pw_proj")
                    if blk.use_v2:
                        blk.grn_gamma.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.grn_gamma")))
                        blk.grn_beta.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.grn_beta")))
                        blk.layer_scale.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.layer_scale")))
            load_linear(s.se3.fc1, ck, "semantic.se3.fc1")
            load_linear(s.se3.fc2, ck, "semantic.se3.fc2")
            load_linear(s.fc_hidden, ck, "semantic.fc_hidden")
            load_linear(s.spatial_fc, ck, "semantic.spatial_fc")
            load_linear(s.proj, ck, "semantic.proj")
            load_conv2d(self.patch_embed, ck, "spatial.patch_embed")
            for i, blk in enumerate(self.blocks):
                p = f"spatial.blocks.{i}"
                load_ln(blk.ln1, ck, f"{p}.ln1")
                load_linear(blk.qkv, ck, f"{p}.qkv")
                load_linear(blk.out_proj, ck, f"{p}.out_proj")
                load_ln(blk.ln2, ck, f"{p}.ln2")
                load_linear(blk.fc1, ck, f"{p}.fc1")
                load_linear(blk.fc2, ck, f"{p}.fc2")
            load_ln(self.ln_final, ck, "spatial.ln_final")
            load_linear(self.spatial_proj, ck, "spatial.spatial_proj")
            load_linear(self.sp_fc_hidden, ck, "spatial.fc_hidden")
            load_linear(self.sp_proj, ck, "spatial.proj")
            self.alpha_raw.data.copy_(torch.from_numpy(ck.get_numpy("fusion.alpha_raw")))
            load_linear(self.shared_fc1, ck, "fusion.shared_fc1")
            load_linear(self.shared_fc2, ck, "fusion.shared_fc2")

        @torch.no_grad()
        def forward_with_spatial_map(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z_sem, map_sem = self.semantic(images)
            feat = self.patch_embed(images)
            b, _, gh, gw = feat.shape
            x = feat.flatten(2).transpose(1, 2)
            key = (gh, gw, str(images.device))
            if key not in self._rope_cache:
                self._rope_cache[key] = build_2d_rope(gh, gw, self.head_dim, images.device)
            cos, sin = self._rope_cache[key]
            for blk in self.blocks:
                x = blk(x, cos, sin)
            tokens = self.ln_final(x)
            avg = tokens.mean(dim=1)
            mx = tokens.amax(dim=1)
            z_spat = self.sp_proj(F.gelu(self.sp_fc_hidden(torch.cat([avg, mx], dim=1))))
            map_spat = self.spatial_proj(tokens).transpose(1, 2).reshape(b, SPATIAL_CHANNELS, gh, gw)
            alpha = (F.softplus(self.alpha_raw.float()) + DEFAULT_ALPHA_MIN).clamp(
                DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX
            ).to(dtype=z_sem.dtype)
            sem_n = rms_normalize(z_sem, DEFAULT_RMS_EPS) * alpha[0]
            spat_n = rms_normalize(z_spat, DEFAULT_RMS_EPS) * alpha[1]
            fused = (sem_n + spat_n) * 0.5
            z_shared_raw = fused + self.shared_fc2(F.gelu(self.shared_fc1(fused))) * 0.25
            z_shared = F.normalize(z_shared_raw.float(), p=2, dim=-1, eps=1e-6)
            spatial_map = map_sem + map_spat * 0.25
            return z_shared, spatial_map

    # -----------------------------------------------------------------------
    # ImaginationRenderer (Arm B, 134 tensors) & RefGuidedImaginationRenderer (Arm C, 178 tensors)
    # -----------------------------------------------------------------------
    def sinusoidal_time_emb(t: torch.Tensor, out_dim: int = 256) -> torch.Tensor:
        half = max(out_dim // 2, 1)
        idx = torch.arange(half, device=t.device, dtype=torch.float32)
        freqs = torch.exp(-idx * math.log(10_000.0) / float(half)) * (2.0 * math.pi)
        ang = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)

    class FilmResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, cond_dim: int = 256):
            super().__init__()
            self.out_ch = out_ch
            self.norm1 = nn.GroupNorm(max(1, min(8, in_ch)), in_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.film = nn.Linear(cond_dim, out_ch * 2)
            self.norm2 = nn.GroupNorm(max(1, min(8, out_ch)), out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            ss = self.film(cond)
            scale = ss[:, : self.out_ch].unsqueeze(-1).unsqueeze(-1)
            shift = ss[:, self.out_ch :].unsqueeze(-1).unsqueeze(-1)
            h = self.norm2(h) * (scale + 1.0) + shift
            h = self.conv2(F.silu(h))
            res = self.skip(x) if self.skip is not None else x
            return res + h

        def load_nrub(self, ck: NrubCheckpoint, prefix: str) -> None:
            load_gn(self.norm1, ck, f"{prefix}.norm1")
            load_conv2d(self.conv1, ck, f"{prefix}.conv1")
            load_linear(self.film, ck, f"{prefix}.film")
            load_gn(self.norm2, ck, f"{prefix}.norm2")
            load_conv2d(self.conv2, ck, f"{prefix}.conv2")
            if self.skip is not None:
                load_conv2d(self.skip, ck, f"{prefix}.skip")

        def save_nrub(self, set_fn, prefix: str) -> None:
            save_gn(self.norm1, set_fn, f"{prefix}.norm1")
            save_conv2d(self.conv1, set_fn, f"{prefix}.conv1")
            save_linear(self.film, set_fn, f"{prefix}.film")
            save_gn(self.norm2, set_fn, f"{prefix}.norm2")
            save_conv2d(self.conv2, set_fn, f"{prefix}.conv2")
            if self.skip is not None:
                save_conv2d(self.skip, set_fn, f"{prefix}.skip")

    class ImaginationRenderer(nn.Module):
        def __init__(self, latent_dim: int = HUB_DIM, cond_dim: int = 256):
            super().__init__()
            self.latent_dim = latent_dim
            self.cond_dim = cond_dim
            self.cond_fc1 = nn.Linear(latent_dim + cond_dim, cond_dim)
            self.cond_fc2 = nn.Linear(cond_dim, cond_dim)
            self.stem = nn.Conv2d(3, 64, 3, padding=1)
            self.enc1 = FilmResBlock(64, 64, cond_dim)
            self.down1 = nn.Conv2d(64, 64, 3, stride=2, padding=1)
            self.enc2 = FilmResBlock(64, 128, cond_dim)
            self.down2 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.enc3 = FilmResBlock(128, 192, cond_dim)
            self.down3 = nn.Conv2d(192, 192, 3, stride=2, padding=1)
            self.enc4 = FilmResBlock(192, 320, cond_dim)
            self.down4 = nn.Conv2d(320, 320, 3, stride=2, padding=1)
            self.spatial_proj = nn.Conv2d(SPATIAL_CHANNELS, 320, 1)
            self.mid1 = FilmResBlock(320, 320, cond_dim)
            self.mid2 = FilmResBlock(320, 320, cond_dim)
            self.dec4 = FilmResBlock(640, 192, cond_dim)
            self.dec3 = FilmResBlock(384, 128, cond_dim)
            self.dec2 = FilmResBlock(256, 64, cond_dim)
            self.dec1 = FilmResBlock(128, 64, cond_dim)
            self.head_norm = nn.GroupNorm(8, 64)
            self.head = nn.Conv2d(64, 3, 3, padding=1)

        def forward(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            z_512: torch.Tensor,
            spatial_8x8: Optional[torch.Tensor] = None,
            detail_residuals: Optional[List[torch.Tensor]] = None,
        ) -> torch.Tensor:
            t_emb = sinusoidal_time_emb(t, self.cond_dim).to(dtype=z_512.dtype)
            cond = self.cond_fc2(F.silu(self.cond_fc1(torch.cat([z_512, t_emb], dim=1))))
            h1 = self.enc1(self.stem(x_t), cond)
            h2 = self.enc2(self.down1(h1), cond)
            if detail_residuals is not None:
                h2 = h2 + detail_residuals[0]
            h3 = self.enc3(self.down2(h2), cond)
            if detail_residuals is not None:
                h3 = h3 + detail_residuals[1]
            h4 = self.enc4(self.down3(h3), cond)
            if detail_residuals is not None:
                h4 = h4 + detail_residuals[2]
            mid = self.down4(h4)
            if spatial_8x8 is not None:
                mid = mid + self.spatial_proj(spatial_8x8)
            if detail_residuals is not None:
                mid = mid + detail_residuals[3]
            mid = self.mid2(self.mid1(mid, cond), cond)
            d4 = self.dec4(torch.cat([F.interpolate(mid, scale_factor=2, mode="nearest"), h4], dim=1), cond)
            d3 = self.dec3(torch.cat([F.interpolate(d4, scale_factor=2, mode="nearest"), h3], dim=1), cond)
            d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode="nearest"), h2], dim=1), cond)
            d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="nearest"), h1], dim=1), cond)
            return self.head(F.silu(self.head_norm(d1)))

        def _pfx(self, base_prefix: str, name: str) -> str:
            return f"{base_prefix}.{name}" if base_prefix else name

        def load_nrub(self, ck: NrubCheckpoint, prefix: str = "") -> None:
            load_linear(self.cond_fc1, ck, self._pfx(prefix, "cond_fc1"))
            load_linear(self.cond_fc2, ck, self._pfx(prefix, "cond_fc2"))
            load_conv2d(self.stem, ck, self._pfx(prefix, "stem"))
            load_conv2d(self.spatial_proj, ck, self._pfx(prefix, "spatial_proj"))
            load_gn(self.head_norm, ck, self._pfx(prefix, "head_norm"))
            load_conv2d(self.head, ck, self._pfx(prefix, "head"))
            for name in ("down1", "down2", "down3", "down4"):
                load_conv2d(getattr(self, name), ck, self._pfx(prefix, name))
            for name in ("enc1", "enc2", "enc3", "enc4", "mid1", "mid2", "dec4", "dec3", "dec2", "dec1"):
                getattr(self, name).load_nrub(ck, self._pfx(prefix, name))

        def save_nrub(self, set_fn, prefix: str = "") -> None:
            save_linear(self.cond_fc1, set_fn, self._pfx(prefix, "cond_fc1"))
            save_linear(self.cond_fc2, set_fn, self._pfx(prefix, "cond_fc2"))
            save_conv2d(self.stem, set_fn, self._pfx(prefix, "stem"))
            save_conv2d(self.spatial_proj, set_fn, self._pfx(prefix, "spatial_proj"))
            save_gn(self.head_norm, set_fn, self._pfx(prefix, "head_norm"))
            save_conv2d(self.head, set_fn, self._pfx(prefix, "head"))
            for name in ("down1", "down2", "down3", "down4"):
                save_conv2d(getattr(self, name), set_fn, self._pfx(prefix, name))
            for name in ("enc1", "enc2", "enc3", "enc4", "mid1", "mid2", "dec4", "dec3", "dec2", "dec1"):
                getattr(self, name).save_nrub(set_fn, self._pfx(prefix, name))

    class VisualRefEncoder(nn.Module):
        def __init__(self, latent_dim: int = HUB_DIM):
            super().__init__()
            self.stem = nn.Conv2d(3, 48, 3, padding=1)
            self.stem_norm = nn.GroupNorm(8, 48)
            self.down1 = nn.Conv2d(48, 96, 3, stride=2, padding=1)
            self.norm1 = nn.GroupNorm(8, 96)
            self.conv1 = nn.Conv2d(96, 96, 3, padding=1)
            self.norm1b = nn.GroupNorm(8, 96)
            self.down2 = nn.Conv2d(96, 128, 3, stride=2, padding=1)
            self.norm2 = nn.GroupNorm(8, 128)
            self.conv2 = nn.Conv2d(128, 128, 3, padding=1)
            self.norm2b = nn.GroupNorm(8, 128)
            self.down3 = nn.Conv2d(128, 192, 3, stride=2, padding=1)
            self.norm3 = nn.GroupNorm(8, 192)
            self.conv3 = nn.Conv2d(192, 192, 3, padding=1)
            self.norm3b = nn.GroupNorm(8, 192)
            self.down4 = nn.Conv2d(192, 256, 3, stride=2, padding=1)
            self.norm4 = nn.GroupNorm(8, 256)
            self.proj2 = nn.Conv2d(96, 128, 1)
            self.proj3 = nn.Conv2d(128, 192, 1)
            self.proj4 = nn.Conv2d(192, 320, 1)
            self.proj5 = nn.Conv2d(256, 320, 1)
            self.gate_fc1 = nn.Linear(latent_dim + 256, 128)
            self.gate_fc2 = nn.Linear(128, 4)

        def forward(self, ref_rgb: torch.Tensor, z_512: torch.Tensor, ref_mask: torch.Tensor) -> List[torch.Tensor]:
            f0 = F.silu(self.stem_norm(self.stem(ref_rgb)))
            f2 = F.silu(self.norm1(self.down1(f0)))
            f2 = F.silu(self.norm1b(self.conv1(f2)))
            f3 = F.silu(self.norm2(self.down2(f2)))
            f3 = F.silu(self.norm2b(self.conv2(f3)))
            f4 = F.silu(self.norm3(self.down3(f3)))
            f4 = F.silu(self.norm3b(self.conv3(f4)))
            f5 = F.silu(self.norm4(self.down4(f4)))
            pooled = f5.mean(dim=(2, 3))
            gates = torch.sigmoid(self.gate_fc2(F.silu(self.gate_fc1(torch.cat([z_512, pooled], dim=1))))) * ref_mask
            return [
                self.proj2(f2) * gates[:, 0:1].unsqueeze(-1).unsqueeze(-1),
                self.proj3(f3) * gates[:, 1:2].unsqueeze(-1).unsqueeze(-1),
                self.proj4(f4) * gates[:, 2:3].unsqueeze(-1).unsqueeze(-1),
                self.proj5(f5) * gates[:, 3:4].unsqueeze(-1).unsqueeze(-1),
            ]

        def load_nrub(self, ck: NrubCheckpoint, prefix: str = "ref_encoder") -> None:
            for name in ("stem", "down1", "conv1", "down2", "conv2", "down3", "conv3", "down4", "proj2", "proj3", "proj4", "proj5"):
                load_conv2d(getattr(self, name), ck, f"{prefix}.{name}")
            for name in ("stem_norm", "norm1", "norm1b", "norm2", "norm2b", "norm3", "norm3b", "norm4"):
                load_gn(getattr(self, name), ck, f"{prefix}.{name}")
            load_linear(self.gate_fc1, ck, f"{prefix}.gate_fc1")
            load_linear(self.gate_fc2, ck, f"{prefix}.gate_fc2")

        def save_nrub(self, set_fn, prefix: str = "ref_encoder") -> None:
            for name in ("stem", "down1", "conv1", "down2", "conv2", "down3", "conv3", "down4", "proj2", "proj3", "proj4", "proj5"):
                save_conv2d(getattr(self, name), set_fn, f"{prefix}.{name}")
            for name in ("stem_norm", "norm1", "norm1b", "norm2", "norm2b", "norm3", "norm3b", "norm4"):
                save_gn(getattr(self, name), set_fn, f"{prefix}.{name}")
            save_linear(self.gate_fc1, set_fn, f"{prefix}.gate_fc1")
            save_linear(self.gate_fc2, set_fn, f"{prefix}.gate_fc2")

    class RefGuidedImaginationRenderer(nn.Module):
        def __init__(self, latent_dim: int = HUB_DIM):
            super().__init__()
            self.base = ImaginationRenderer(latent_dim=latent_dim)
            self.ref_encoder = VisualRefEncoder(latent_dim=latent_dim)

        def forward(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            z_512: torch.Tensor,
            spatial_8x8: torch.Tensor,
            ref_rgb: torch.Tensor,
            ref_mask: torch.Tensor,
        ) -> torch.Tensor:
            res = self.ref_encoder(ref_rgb, z_512, ref_mask)
            return self.base(x_t, t, z_512, spatial_8x8=spatial_8x8, detail_residuals=res)

        def load_nrub(self, ck: NrubCheckpoint) -> None:
            self.base.load_nrub(ck, prefix="base")
            self.ref_encoder.load_nrub(ck, prefix="ref_encoder")

        def save_nrub(self, set_fn) -> None:
            self.base.save_nrub(set_fn, prefix="base")
            self.ref_encoder.save_nrub(set_fn, prefix="ref_encoder")

    def export_nrub_exact(template_bpk: Path, out_bpk: Path, save_fn) -> None:
        ck = NrubCheckpoint(template_bpk)
        written: set = set()
        orig_set = ck.set_numpy

        def tracked_set(name: str, arr: np.ndarray) -> None:
            if name not in ck.tensors:
                raise KeyError(f"tensor {name} missing from template {template_bpk}")
            orig_set(name, arr)
            written.add(name)

        save_fn(tracked_set)
        missing = sorted(set(ck.tensors.keys()) - written)
        if missing:
            raise RuntimeError(f"unwritten template tensors ({len(missing)}): {missing[:10]}")
        ck.save(out_bpk)

    def verify_templates(arm_b_tpl: Path, arm_c_tpl: Path) -> None:
        tmp_b = Path("/tmp/_verify_arm_b.bpk")
        tmp_c = Path("/tmp/_verify_arm_c.bpk")
        ck_b = NrubCheckpoint(arm_b_tpl)
        m_b = ImaginationRenderer()
        m_b.load_nrub(ck_b)
        export_nrub_exact(arm_b_tpl, tmp_b, lambda fn: m_b.save_nrub(fn))
        raw_b0, raw_b1 = arm_b_tpl.read_bytes(), tmp_b.read_bytes()
        assert raw_b0 == raw_b1, "Arm B round-trip mismatch!"
        tmp_b.unlink(missing_ok=True)
        print(f"[verify] Arm B EXACT byte-for-byte round-trip PASS ({len(ck_b.tensors)} tensors, {len(raw_b0)} bytes)", flush=True)

        ck_c = NrubCheckpoint(arm_c_tpl)
        m_c = RefGuidedImaginationRenderer()
        m_c.load_nrub(ck_c)
        export_nrub_exact(arm_c_tpl, tmp_c, lambda fn: m_c.save_nrub(fn))
        raw_c0, raw_c1 = arm_c_tpl.read_bytes(), tmp_c.read_bytes()
        assert raw_c0 == raw_c1, "Arm C round-trip mismatch!"
        tmp_c.unlink(missing_ok=True)
        print(f"[verify] Arm C EXACT byte-for-byte round-trip PASS ({len(ck_c.tensors)} tensors, {len(raw_c0)} bytes)", flush=True)

    # -----------------------------------------------------------------------
    # Dataset: Permissive Vision (manifest.jsonl) + SimWorld2D raw uint8 bank
    # -----------------------------------------------------------------------
    class ImaginationDataset(Dataset):
        def __init__(self, manifest_path: str, simworld_raw: Optional[str], simworld_repeat: int, size: int = VISION_INPUT_SIZE):
            self.size = size
            self.base_dir = Path(manifest_path).parent
            self.img_paths: List[Path] = []
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rel = row.get("path") or row.get("rel_path") or row.get("image") or row.get("file")
                    if not rel:
                        continue
                    p = Path(rel)
                    if not p.is_absolute():
                        p = self.base_dir / p
                    if p.is_file():
                        self.img_paths.append(p)
            self.sim_frames: Optional[np.ndarray] = None
            self.sim_repeat = 0
            if simworld_raw:
                sp = Path(simworld_raw)
                raw = gzip.decompress(sp.read_bytes()) if sp.suffix == ".gz" else sp.read_bytes()
                stride = size * size * 3
                assert len(raw) % stride == 0 and len(raw) > 0, f"bad simworld size {len(raw)}"
                self.sim_frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, size, size, 3).copy()
                self.sim_repeat = max(int(simworld_repeat), 0)
            self.n_pv = len(self.img_paths)
            self.n_sim = (self.sim_frames.shape[0] * self.sim_repeat) if self.sim_frames is not None else 0
            print(f"[data] permissive={self.n_pv} simworld_unique={0 if self.sim_frames is None else self.sim_frames.shape[0]} simworld_total={self.n_sim} total={len(self)}", flush=True)

        def __len__(self) -> int:
            return self.n_pv + self.n_sim

        def __getitem__(self, idx: int) -> torch.Tensor:
            if idx < self.n_pv:
                with Image.open(self.img_paths[idx]) as im:
                    im = im.convert("RGB")
                    if im.size != (self.size, self.size):
                        im = im.resize((self.size, self.size), Image.Resampling.BILINEAR)
                    arr = np.asarray(im, dtype=np.uint8)
            else:
                assert self.sim_frames is not None
                arr = self.sim_frames[(idx - self.n_pv) % self.sim_frames.shape[0]]
            # Return float32 CHW in [0, 1]
            return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-ckpt", default="")
    ap.add_argument("--init-arm-b", default="")
    ap.add_argument("--arm-b-template", required=True)
    ap.add_argument("--arm-c-template", required=True)
    ap.add_argument("--vision-manifest", default="")
    ap.add_argument("--simworld-raw", default="")
    ap.add_argument("--simworld-repeat", type=int, default=8)
    ap.add_argument("--out-dir", default="/content/out_m142_2c_imagination")
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--arm-b-epochs", type=int, default=25)
    ap.add_argument("--arm-c-epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr-b-max", type=float, default=3e-4)
    ap.add_argument("--lr-b-min", type=float, default=3e-5)
    ap.add_argument("--lr-c-max", type=float, default=2e-4)
    ap.add_argument("--lr-c-min", type=float, default=2e-5)
    ap.add_argument("--ref-dropout", type=float, default=0.30)
    ap.add_argument("--ref-mismatch", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--amp", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--verify-templates", action="store_true")
    ap.add_argument("--seed", type=int, default=66)
    args = ap.parse_args()

    if torch is None:
        raise RuntimeError("PyTorch is required")

    verify_templates(Path(args.arm_b_template), Path(args.arm_c_template))
    if args.verify_templates:
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (args.amp == "bf16" and dev.type == "cuda")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    vis_meta_p = Path(args.vis_ckpt).with_suffix(".meta.json")
    vis_meta = json.loads(vis_meta_p.read_text()) if vis_meta_p.is_file() else {}
    rgb_mean = tuple(float(x) for x in vis_meta.get("rgb_mean", RUST_VISION_MEAN)[:3])
    rgb_std = tuple(float(x) for x in vis_meta.get("rgb_std", RUST_VISION_STD)[:3])
    print(f"[init] device={dev} amp={args.amp} bs={args.batch_size} rgb_mean={rgb_mean} rgb_std={rgb_std} arch_cfg={vis_meta.get('arch_cfg')}", flush=True)

    vis = FrozenVisionDualTower(vis_meta.get("arch_cfg"), dim=HUB_DIM)
    vis.load_nrub(args.vis_ckpt)
    vis.eval().to(dev)
    for p in vis.parameters():
        p.requires_grad_(False)

    mean_t = torch.tensor(rgb_mean, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(rgb_std, device=dev, dtype=torch.float32).view(1, 3, 1, 1)

    ds = ImaginationDataset(args.vision_manifest, args.simworld_raw or None, args.simworld_repeat, size=VISION_INPUT_SIZE)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=2 if args.workers > 0 else None,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    # Sanity check 128x128 spatial tap shape
    with torch.no_grad():
        dummy = torch.zeros(2, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE, device=dev)
        zd, spd = vis.forward_with_spatial_map(dummy)
        assert tuple(zd.shape) == (2, HUB_DIM), f"bad z shape {zd.shape}"
        assert tuple(spd.shape) == (2, SPATIAL_CHANNELS, 8, 8), f"bad sp shape {spd.shape}"
        print(f"[init] frozen vis 128x128 check OK: z={tuple(zd.shape)} sp={tuple(spd.shape)}", flush=True)

    def save_and_mirror(src: Path, name: str) -> None:
        if mirror_dir is not None:
            atomic_copy(src, mirror_dir / name)

    # -------- Stage 1: Arm B --------
    arm_b = ImaginationRenderer().to(dev)
    arm_b_out = out_dir / "imagination_arm_b_512d.bpk"
    if args.arm_b_epochs > 0:
        opt_b = torch.optim.AdamW(arm_b.parameters(), lr=args.lr_b_max, weight_decay=1e-4)
        print(f"=== Stage 1: Training Arm B ({sum(p.numel() for p in arm_b.parameters())} params, {args.arm_b_epochs} ep, {len(dl)} steps/ep) ===", flush=True)
        gs = 0
        t0_all = time.time()
        for ep in range(args.arm_b_epochs):
            frac = ep / float(max(args.arm_b_epochs - 1, 1))
            lr = args.lr_b_min + 0.5 * (args.lr_b_max - args.lr_b_min) * (1.0 + math.cos(math.pi * frac))
            for pg in opt_b.param_groups:
                pg["lr"] = lr
            arm_b.train()
            lsum, nstep = 0.0, 0
            t_ep = time.time()
            for bi, x1_01 in enumerate(dl):
                x1_01 = x1_01.to(dev, non_blocking=True)
                enc_in = (x1_01 - mean_t) / std_t
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_512, sp_8 = vis.forward_with_spatial_map(enc_in)
                z_512 = z_512.float()
                sp_8 = sp_8.float()
                x1 = x1_01 * 2.0 - 1.0
                eps = torch.randn_like(x1)
                t_1d = torch.rand(x1.shape[0], device=dev, dtype=torch.float32)
                t_4d = t_1d.view(-1, 1, 1, 1)
                x_t = eps * (1.0 - t_4d) + x1 * t_4d
                v_tgt = x1 - eps
                opt_b.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    v_pred = arm_b(x_t, t_1d, z_512, spatial_8x8=sp_8)
                    loss = F.mse_loss(v_pred.float(), v_tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(arm_b.parameters(), 1.0)
                opt_b.step()
                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    raise RuntimeError(f"non-finite Arm B loss {lv} at ep={ep+1} step={bi}")
                lsum += lv
                nstep += 1
                gs += 1
                if bi == 0 and ep == 0:
                    print(f"[arm_b ep 1 step 1/{len(dl)}] loss={lv:.5f} lr={lr:.2e} t={time.time()-t0_all:.1f}s", flush=True)
                if args.max_steps > 0 and gs >= args.max_steps:
                    break
            print(f"[arm_b ep {ep+1:02d}/{args.arm_b_epochs:02d}] loss={lsum/max(nstep,1):.5f} lr={lr:.2e} ep_t={time.time()-t_ep:.1f}s total={time.time()-t0_all:.1f}s", flush=True)
            if (ep + 1) % 5 == 0 or (ep + 1) == args.arm_b_epochs or (args.max_steps > 0 and gs >= args.max_steps):
                export_nrub_exact(Path(args.arm_b_template), arm_b_out, lambda fn: arm_b.save_nrub(fn))
                save_and_mirror(arm_b_out, "imagination_arm_b_512d.bpk")
                print(f"  -> saved & mirrored {arm_b_out.name}", flush=True)
            if args.max_steps > 0 and gs >= args.max_steps:
                break

    # -------- Stage 2: Arm C Ref-Guided (warm-started from Stage 1 Arm B) --------
    arm_c_out = out_dir / "imagination_arm_c_ref_512d.bpk"
    if args.arm_c_epochs > 0:
        if args.init_arm_b and args.arm_b_epochs == 0:
            arm_b.load_nrub(NrubCheckpoint(args.init_arm_b))
            print(f"[init] warm-started Arm C base from {args.init_arm_b}", flush=True)
        arm_c = RefGuidedImaginationRenderer().to(dev)
        arm_c.base.load_state_dict(arm_b.state_dict())
        opt_c = torch.optim.AdamW(arm_c.parameters(), lr=args.lr_c_max, weight_decay=1e-4)
        print(f"=== Stage 2: Training Arm C Ref ({sum(p.numel() for p in arm_c.parameters())} params, {args.arm_c_epochs} ep, p_drop={args.ref_dropout}, p_mismatch={args.ref_mismatch}) ===", flush=True)
        gs = 0
        t0_c = time.time()
        p_drop = max(0.0, min(1.0, args.ref_dropout))
        p_mis = max(0.0, min(1.0 - p_drop, args.ref_mismatch))
        for ep in range(args.arm_c_epochs):
            frac = ep / float(max(args.arm_c_epochs - 1, 1))
            lr = args.lr_c_min + 0.5 * (args.lr_c_max - args.lr_c_min) * (1.0 + math.cos(math.pi * frac))
            for pg in opt_c.param_groups:
                pg["lr"] = lr
            arm_c.train()
            lsum, nstep = 0.0, 0
            t_ep = time.time()
            for bi, x1_01 in enumerate(dl):
                x1_01 = x1_01.to(dev, non_blocking=True)
                bsz = x1_01.shape[0]
                enc_in = (x1_01 - mean_t) / std_t
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_512, sp_8 = vis.forward_with_spatial_map(enc_in)
                z_512 = z_512.float()
                sp_8 = sp_8.float()
                x1 = x1_01 * 2.0 - 1.0
                # Exact mirror of `rectified_flow_loss_with_ref`: drop -> 0, mismatch -> roll(1), match -> x1.
                u = torch.rand(bsz, device=dev)
                is_drop = u < p_drop
                is_mis = (u >= p_drop) & (u < p_drop + p_mis) & (bsz > 1)
                mask_2d = (~is_drop).float().unsqueeze(1)
                x1_mis = torch.roll(x1, shifts=-1, dims=0)
                ref_rgb = torch.where(is_mis.view(-1, 1, 1, 1), x1_mis, x1) * mask_2d.view(-1, 1, 1, 1)
                eps = torch.randn_like(x1)
                t_1d = torch.rand(bsz, device=dev, dtype=torch.float32)
                t_4d = t_1d.view(-1, 1, 1, 1)
                x_t = eps * (1.0 - t_4d) + x1 * t_4d
                v_tgt = x1 - eps
                opt_c.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    v_pred = arm_c(x_t, t_1d, z_512, sp_8, ref_rgb, mask_2d)
                    loss = F.mse_loss(v_pred.float(), v_tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(arm_c.parameters(), 1.0)
                opt_c.step()
                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    raise RuntimeError(f"non-finite Arm C loss {lv} at ep={ep+1} step={bi}")
                lsum += lv
                nstep += 1
                gs += 1
                if bi == 0 and ep == 0:
                    print(f"[arm_c ep 1 step 1/{len(dl)}] loss={lv:.5f} lr={lr:.2e} t={time.time()-t0_c:.1f}s", flush=True)
                if args.max_steps > 0 and gs >= args.max_steps:
                    break
            print(f"[arm_c ep {ep+1:02d}/{args.arm_c_epochs:02d}] loss={lsum/max(nstep,1):.5f} lr={lr:.2e} ep_t={time.time()-t_ep:.1f}s total={time.time()-t0_c:.1f}s", flush=True)
            if (ep + 1) % 3 == 0 or (ep + 1) == args.arm_c_epochs or (args.max_steps > 0 and gs >= args.max_steps):
                export_nrub_exact(Path(args.arm_c_template), arm_c_out, lambda fn: arm_c.save_nrub(fn))
                save_and_mirror(arm_c_out, "imagination_arm_c_ref_512d.bpk")
                print(f"  -> saved & mirrored {arm_c_out.name}", flush=True)
            if args.max_steps > 0 and gs >= args.max_steps:
                break

    print("=== IMAGINATION TRAINING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
