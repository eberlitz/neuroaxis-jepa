#!/usr/bin/env python3
"""PyTorch CUDA BF16 trainer for Neuroaxis `VisionDualTowerEncoder` (M142-2b / M120).

Supports both architectures:
  - `legacy` (`10.77M` params, `41.07 MiB` FP32): ConvNeXt `[2,3,4]` + IJepa `d=256, h=4, L=6, ff=1024`
  - `19m`    (`~19.2M` params, `~73.4 MiB` FP32): ConvNeXt `[3,3,5]` + IJepa `d=384, h=6, L=7, ff=1536`

Stages:
  1. `--stage ijepa`: Unlabeled multi-scale (`256x256` & `128x128`) I-JEPA spatial SSL over strictly
     permissive images (`permissive_vision/manifest.jsonl`) + photorealistic 3D video frames (`.m36d`).
  2. `--stage siglip`: Pairwise SigLIP + 5-way NegCLIP + M119 fusion hygiene targeting precomputed
     frozen Rust eval-space `512d` FP16 text embeddings (`siglip_targets_{pos,neg}.f16` + index JSON).
  3. Export: `--convert-pt <pt> --template-bpk <bpk> --out-bpk <bpk>` writes exact `NRUB` v1 `.bpk`
     plus sidecar `.meta.json` compatible with Rust Burn (`VisionDualTowerEncoder::load_checkpoint`).
"""

from __future__ import annotations

import argparse
import copy
import io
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
    from torchvision import transforms
except ImportError:
    torch = None
    nn = None
    F = None
    DataLoader = object
    Dataset = object
    transforms = None

# ---------------------------------------------------------------------------
# Constants mirroring `vision_dual_tower.rs` & `fusion_hygiene.rs`
# ---------------------------------------------------------------------------
HUB_DIM = 512
PRIVATE_DIM = 128
SPATIAL_CHANNELS = 320
DEFAULT_ALPHA_MIN = 0.05
DEFAULT_ALPHA_MAX = 8.0
DEFAULT_RMS_EPS = 1e-6

M36D_FLAG_HAS_DEPTH_GT = 1 << 0
M36D_FLAG_HAS_POSE_GT = 1 << 1
PHOTOREAL_PREFIXES = ("movi_", "clevrer_", "tartanair_", "pointodyssey_")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Exact match to Rust `neural_encoders.rs:50-51` (`VISION_MEAN`, `VISION_STD`) & `perceptual.rs:797-830`.
RUST_VISION_MEAN = (0.481, 0.458, 0.408)
RUST_VISION_STD = (0.268, 0.261, 0.276)
RUST_LETTERBOX_PAD_RGB = (124, 116, 104)


def letterbox_pil_rgb_hw(
    im: Image.Image,
    dst_h: int,
    dst_w: int,
    pad_rgb: Tuple[int, int, int] = RUST_LETTERBOX_PAD_RGB,
) -> Image.Image:
    """Exact PIL mirror of Rust `perceptual.rs::resize_letterbox_area_rgb` for `(H, W)`."""
    sw, sh = max(im.width, 1), max(im.height, 1)
    scale = min(dst_w / float(sw), dst_h / float(sh))
    cw = max(1, min(dst_w, int(round(sw * scale))))
    ch = max(1, min(dst_h, int(round(sh * scale))))
    interp = Image.Resampling.BILINEAR if (cw > sw or ch > sh) else Image.Resampling.BOX
    resized = im.resize((cw, ch), interp)
    if cw == dst_w and ch == dst_h:
        return resized
    canvas = Image.new("RGB", (dst_w, dst_h), pad_rgb)
    canvas.paste(resized, ((dst_w - cw) // 2, (dst_h - ch) // 2))
    return canvas


def letterbox_pil_rgb(
    im: Image.Image, dst: int, pad_rgb: Tuple[int, int, int] = RUST_LETTERBOX_PAD_RGB
) -> Image.Image:
    """Square convenience wrapper for `letterbox_pil_rgb_hw`."""
    return letterbox_pil_rgb_hw(im, dst, dst, pad_rgb=pad_rgb)

ARCH_CONFIGS: Dict[str, dict] = {
    "legacy": {
        "ijepa_d_model": 256,
        "ijepa_n_heads": 4,
        "ijepa_n_layers": 6,
        "ijepa_d_ff": 1024,
        "convnext_blocks": [2, 3, 4],
        "pred_d_model": 192,
        "pred_n_heads": 4,
        "pred_n_layers": 2,
        "pred_d_ff": 512,
    },
    "19m": {
        "ijepa_d_model": 384,
        "ijepa_n_heads": 6,
        "ijepa_n_layers": 7,
        "ijepa_d_ff": 1536,
        "convnext_blocks": [3, 3, 5],
        "convnext_repeats": [1, 1, 1],
        "convnext_kernel": 5,
        "convnext_expand": 3,
        "convnext_v2": False,
        "pred_d_model": 256,
        "pred_n_heads": 4,
        "pred_n_layers": 4,
        "pred_d_ff": 1024,
    },
    "looped_v2": {
        "ijepa_d_model": 256,
        "ijepa_n_heads": 4,
        "ijepa_n_layers": 6,
        "ijepa_d_ff": 1024,
        "convnext_blocks": [2, 2, 3],
        "convnext_repeats": [1, 2, 4],
        "convnext_kernel": 7,
        "convnext_expand": 4,
        "convnext_v2": True,
        "pred_d_model": 192,
        "pred_n_heads": 4,
        "pred_n_layers": 2,
        "pred_d_ff": 512,
    },
}


def arch_cfg_to_meta(cfg: dict) -> dict:
    return {
        "ijepa_d_model": int(cfg["ijepa_d_model"]),
        "ijepa_n_heads": int(cfg["ijepa_n_heads"]),
        "ijepa_n_layers": int(cfg["ijepa_n_layers"]),
        "ijepa_d_ff": int(cfg["ijepa_d_ff"]),
        "convnext_blocks": [int(x) for x in cfg["convnext_blocks"]],
        "convnext_repeats": [int(x) for x in cfg.get("convnext_repeats", [1, 1, 1])],
        "convnext_kernel": int(cfg.get("convnext_kernel", 5)),
        "convnext_expand": int(cfg.get("convnext_expand", 3)),
        "convnext_v2": bool(cfg.get("convnext_v2", False)),
    }


def arch_cfg_from_meta(meta: dict) -> dict:
    ac = meta.get("arch_cfg") or {}
    if bool(ac.get("convnext_v2", False)):
        base = dict(ARCH_CONFIGS["looped_v2"])
    elif int(ac.get("ijepa_d_model", 256)) == 384:
        base = dict(ARCH_CONFIGS["19m"])
    else:
        base = dict(ARCH_CONFIGS["legacy"])
    for k in (
        "ijepa_d_model",
        "ijepa_n_heads",
        "ijepa_n_layers",
        "ijepa_d_ff",
        "convnext_blocks",
        "convnext_repeats",
        "convnext_kernel",
        "convnext_expand",
        "convnext_v2",
    ):
        if k in ac:
            base[k] = ac[k]
    return base


def vision_groups_for(channels: int) -> int:
    """Exact mirror of `vision_dual_tower.rs::groups_for`."""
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
    """Exact `NRUB` v1 reader/writer preserving header/CBOR metadata byte-for-byte."""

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


# ---------------------------------------------------------------------------
# Fast single-frame random reader for `.m36d` shards
# ---------------------------------------------------------------------------
def read_m36d_random_rgb(path: str | Path, rng: random.Random) -> Optional[Image.Image]:
    try:
        with open(path, "rb") as f:
            hdr = f.read(32)
            if len(hdr) < 32 or hdr[:4] != b"M36D":
                return None
            ver, flags, num_frames, _hw, depth_hw, _src = struct.unpack_from("<HHHHHH", hdr, 4)
            if ver != 1 or num_frames < 1:
                return None
            has_depth = bool(flags & M36D_FLAG_HAS_DEPTH_GT)
            has_pose = bool(flags & M36D_FLAG_HAS_POSE_GT)
            skip_tail = (depth_hw * depth_hw * 2 if has_depth else 0) + (52 if has_pose else 0)
            target_idx = rng.randrange(num_frames)
            for idx in range(target_idx + 1):
                len_b = f.read(4)
                if len(len_b) < 4:
                    return None
                jlen = struct.unpack("<I", len_b)[0]
                if idx == target_idx:
                    jpg = f.read(jlen)
                    if len(jpg) < jlen:
                        return None
                    return Image.open(io.BytesIO(jpg)).convert("RGB")
                f.seek(jlen + skip_tail, os.SEEK_CUR)
    except (OSError, ValueError):
        return None
    return None


def sample_ijepa_block_masks_hw(
    gh: int, gw: int, num_targets: int, rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Multi-block spatial masks matching Rust `sample_ijepa_block_masks_hw`."""
    n = gh * gw
    is_target = [False] * n
    if gh >= 16 and gw >= 16:
        min_b, max_b = 3, 6
        min_ctx, min_tgt = 48, 16
    else:
        min_b = 2
        max_b = max(2, min(4, max(gh // 3, 2)))
        min_ctx, min_tgt = 12, 4
    for _ in range(max(num_targets, 1)):
        bh = rng.randint(min_b, min(max_b, gh))
        bw = rng.randint(min_b, min(max_b, gw))
        y0 = rng.randint(0, gh - bh)
        x0 = rng.randint(0, gw - bw)
        for dy in range(bh):
            base = (y0 + dy) * gw + x0
            for dx in range(bw):
                is_target[base + dx] = True
    ctx = [i for i, t in enumerate(is_target) if not t]
    tgt = [i for i, t in enumerate(is_target) if t]
    if len(ctx) < min_ctx:
        move_n = min(min_ctx - len(ctx), max(0, len(tgt) - min_tgt))
        rng.shuffle(tgt)
        ctx.extend(tgt[:move_n])
        tgt = tgt[move_n:]
        ctx.sort()
        tgt.sort()
    if len(tgt) < min_tgt:
        move_n = min(min_tgt - len(tgt), max(0, len(ctx) - 1))
        rng.shuffle(ctx)
        tgt.extend(ctx[:move_n])
        ctx = ctx[move_n:]
        ctx.sort()
        tgt.sort()
    return ctx, tgt


# ---------------------------------------------------------------------------
# PyTorch mirror of `VisionDualTowerEncoder` & `IJepaPredictor`
# ---------------------------------------------------------------------------
if torch is not None:

    def atomic_torch_save(obj: dict, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def atomic_copy(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    def build_2d_grid_coords(gh: int, gw: int) -> List[Tuple[float, float]]:
        half_max = 0.5 * float(max(gh, gw, 1))
        half_h = 0.5 * float(max(gh, 1))
        half_w = 0.5 * float(max(gw, 1))
        coords = []
        for gy in range(max(gh, 1)):
            cy = ((float(gy) + 0.5) - half_h) / half_max
            for gx in range(max(gw, 1)):
                cx = ((float(gx) + 0.5) - half_w) / half_max
                coords.append((cx, cy))
        return coords

    def build_2d_rope_for_coords(
        coords: List[Tuple[float, float]], head_dim: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `vision_dual_tower.rs::build_2d_rope_cos_sin`."""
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

    def build_2d_sincos_for_coords(
        coords: List[Tuple[float, float]], dim: int, device: torch.device
    ) -> torch.Tensor:
        """Exact mirror of `vision_dual_tower.rs::build_2d_sincos_for_coords`."""
        seq = len(coords)
        half = dim // 2
        quarter = half // 2
        out = np.zeros((1, seq, dim), dtype=np.float32)
        denom = float(max(quarter, 1))
        for idx, (cx, cy) in enumerate(coords):
            for i in range(quarter):
                freq = math.pi * (8.0 ** (float(i) / denom))
                ax, ay = cx * freq, cy * freq
                out[0, idx, i] = math.sin(ax)
                out[0, idx, quarter + i] = math.cos(ax)
                out[0, idx, half + i] = math.sin(ay)
                out[0, idx, half + quarter + i] = math.cos(ay)
        return torch.from_numpy(out).to(device)

    def apply_2d_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        x0 = t[..., :half]
        x1 = t[..., half:]
        c = cos.to(dtype=t.dtype)
        s = sin.to(dtype=t.dtype)
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)

    def rms_normalize(x: torch.Tensor, eps: float = DEFAULT_RMS_EPS) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)

    def load_linear(mod: nn.Linear, ckpt: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.weight").T))
        if mod.bias is not None and f"{prefix}.bias" in ckpt.tensors:
            mod.bias.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.bias")))

    def save_linear(mod: nn.Linear, ckpt: NrubCheckpoint, prefix: str) -> None:
        ckpt.set_numpy(f"{prefix}.weight", mod.weight.detach().float().cpu().numpy().T)
        if mod.bias is not None and f"{prefix}.bias" in ckpt.tensors:
            ckpt.set_numpy(f"{prefix}.bias", mod.bias.detach().float().cpu().numpy())

    def load_conv2d(mod: nn.Conv2d, ckpt: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.weight")))
        if mod.bias is not None and f"{prefix}.bias" in ckpt.tensors:
            mod.bias.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.bias")))

    def save_conv2d(mod: nn.Conv2d, ckpt: NrubCheckpoint, prefix: str) -> None:
        ckpt.set_numpy(f"{prefix}.weight", mod.weight.detach().float().cpu().numpy())
        if mod.bias is not None and f"{prefix}.bias" in ckpt.tensors:
            ckpt.set_numpy(f"{prefix}.bias", mod.bias.detach().float().cpu().numpy())

    def load_norm(mod: nn.Module, ckpt: NrubCheckpoint, prefix: str) -> None:
        mod.weight.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.gamma")))
        mod.bias.data.copy_(torch.from_numpy(ckpt.get_numpy(f"{prefix}.beta")))

    def save_norm(mod: nn.Module, ckpt: NrubCheckpoint, prefix: str) -> None:
        ckpt.set_numpy(f"{prefix}.gamma", mod.weight.detach().float().cpu().numpy())
        ckpt.set_numpy(f"{prefix}.beta", mod.bias.detach().float().cpu().numpy())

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

    def drop_path_fn(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
        if drop_prob <= 0.0 or not training:
            return x
        keep = 1.0 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask = rand.floor_()
        return x.div(keep) * mask

    class ConvNeXtBlock(nn.Module):
        def __init__(
            self,
            channels: int,
            kernel_size: int = 5,
            expand: int = 3,
            use_v2: bool = False,
            drop_path: float = 0.0,
        ):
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
            self.drop_path = drop_path

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.gn(self.dw_conv(x))
            h = F.gelu(self.pw_expand(h))
            if self.use_v2:
                # Only the [B, 4C, 1, 1] spatial norm runs in FP32; keep [B, 4C, H, W] in BF16!
                gx = torch.linalg.vector_norm(
                    h, ord=2, dim=(2, 3), keepdim=True, dtype=torch.float32
                ).clamp_min(1e-6)
                nx = (gx / (gx.mean(dim=1, keepdim=True) + 1e-6)).to(dtype=h.dtype)
                g_out = torch.addcmul(
                    h + self.grn_beta.to(dtype=h.dtype),
                    h * nx,
                    self.grn_gamma.to(dtype=h.dtype),
                )
                proj = self.pw_proj(g_out) * self.layer_scale.to(dtype=h.dtype)
            else:
                proj = self.pw_proj(h)
            return x + drop_path_fn(proj, self.drop_path, self.training)

    class ConvNeXtPicoTower(nn.Module):
        def __init__(
            self,
            blocks: List[int],
            dim: int = HUB_DIM,
            drop_path: float = 0.0,
            repeats: Optional[List[int]] = None,
            kernel_size: int = 5,
            expand: int = 3,
            use_v2: bool = False,
        ):
            super().__init__()
            b1, b2, b3 = int(blocks[0]), int(blocks[1]), int(blocks[2])
            rep = repeats or [1, 1, 1]
            self.repeats = [max(int(rep[0]), 1), max(int(rep[1]), 1), max(int(rep[2]), 1)]
            self.stem_conv = nn.Conv2d(3, 64, 4, stride=4)
            self.stem_gn = nn.GroupNorm(vision_groups_for(64), 64)
            self.s1_down = nn.Conv2d(64, 96, 1)
            self.s1_gn = nn.GroupNorm(vision_groups_for(96), 96)
            self.s1_blocks = nn.ModuleList(
                [ConvNeXtBlock(96, kernel_size, expand, use_v2, drop_path=drop_path) for _ in range(b1)]
            )
            self.s2_down = nn.Conv2d(96, 192, 2, stride=2)
            self.s2_gn = nn.GroupNorm(vision_groups_for(192), 192)
            self.s2_blocks = nn.ModuleList(
                [ConvNeXtBlock(192, kernel_size, expand, use_v2, drop_path=drop_path) for _ in range(b2)]
            )
            self.s3_down = nn.Conv2d(192, SPATIAL_CHANNELS, 2, stride=2)
            self.s3_gn = nn.GroupNorm(vision_groups_for(SPATIAL_CHANNELS), SPATIAL_CHANNELS)
            self.s3_blocks = nn.ModuleList(
                [
                    ConvNeXtBlock(SPATIAL_CHANNELS, kernel_size, expand, use_v2, drop_path=drop_path)
                    for _ in range(b3)
                ]
            )
            self.se3 = DualSeBlock(SPATIAL_CHANNELS)
            self.fc_hidden = nn.Linear(SPATIAL_CHANNELS * 2, dim)
            self.spatial_fc = nn.Linear(SPATIAL_CHANNELS * 2, dim, bias=False)
            self.proj = nn.Linear(dim, dim)

        def forward_pyramid_with_passes(
            self, images: torch.Tensor, r2: Optional[int] = None, r3: Optional[int] = None
        ):
            p1 = self.repeats[0]
            p2 = self.repeats[1] if r2 is None else max(int(r2), 1)
            p3 = self.repeats[2] if r3 is None else max(int(r3), 1)
            x = F.gelu(self.stem_gn(self.stem_conv(images)))
            x = self.s1_gn(self.s1_down(x))
            for _ in range(p1):
                for blk in self.s1_blocks:
                    x = blk(x)
            s1 = x
            x = self.s2_gn(self.s2_down(x))
            for _ in range(p2):
                for blk in self.s2_blocks:
                    x = blk(x)
            s2 = x
            x = self.s3_gn(self.s3_down(x))
            for _ in range(p3):
                for blk in self.s3_blocks:
                    x = blk(x)
            return s1, s2, self.se3(x)

        def forward_pyramid(self, images: torch.Tensor):
            return self.forward_pyramid_with_passes(images, self.repeats[1], self.repeats[2])

        def forward_with_passes(
            self, images: torch.Tensor, r2: Optional[int] = None, r3: Optional[int] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            _s1, _s2, feat = self.forward_pyramid_with_passes(images, r2, r3)
            _b, c, hh, ww = feat.shape
            avg = feat.mean(dim=(2, 3))
            mx = feat.amax(dim=(2, 3))
            if hh >= 2 and ww >= 2:
                hm, wm = hh // 2, ww // 2
                horiz = (feat[:, :, :, :wm].mean(dim=(2, 3)) - feat[:, :, :, wm:].mean(dim=(2, 3))) * 0.5
                vert = (feat[:, :, :hm, :].mean(dim=(2, 3)) - feat[:, :, hm:, :].mean(dim=(2, 3))) * 0.5
            else:
                horiz = torch.zeros_like(avg)
                vert = torch.zeros_like(avg)
            pooled = torch.cat([avg, mx], dim=1)
            spatial = torch.cat([horiz, vert], dim=1)
            hidden = F.gelu(self.fc_hidden(pooled)) + F.gelu(self.spatial_fc(spatial)) * 0.25
            return self.proj(hidden), feat

        def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.forward_with_passes(images, self.repeats[1], self.repeats[2])

    class DualVitBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, drop_path: float = 0.0):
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
            self.drop_path = drop_path

        def forward(
            self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, use_sdpa: bool = True
        ) -> torch.Tensor:
            b, seq, d = x.shape
            qkv = self.qkv(self.ln1(x))
            q = apply_2d_rope(
                qkv[..., :d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2), cos, sin
            )
            k = apply_2d_rope(
                qkv[..., d : 2 * d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2), cos, sin
            )
            v = qkv[..., 2 * d :].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)
            if use_sdpa and hasattr(F, "scaled_dot_product_attention"):
                ctx = F.scaled_dot_product_attention(q, k, v)
            else:
                attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
                ctx = attn @ v
            ctx = ctx.transpose(1, 2).reshape(b, seq, d)
            x = x + drop_path_fn(self.out_proj(ctx), self.drop_path, self.training)
            return x + drop_path_fn(self.fc2(F.gelu(self.fc1(self.ln2(x)))), self.drop_path, self.training)

    class IJepaSpatialTower(nn.Module):
        def __init__(self, cfg: dict, dim: int = HUB_DIM, drop_path: float = 0.0):
            super().__init__()
            d_model = int(cfg["ijepa_d_model"])
            n_heads = int(cfg["ijepa_n_heads"])
            n_layers = int(cfg["ijepa_n_layers"])
            d_ff = int(cfg["ijepa_d_ff"])
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.dim = dim
            self.patch_embed = nn.Conv2d(3, d_model, 16, stride=16)
            self.blocks = nn.ModuleList(
                [DualVitBlock(d_model, n_heads, d_ff, drop_path=drop_path) for _ in range(n_layers)]
            )
            self.ln_final = nn.LayerNorm(d_model)
            self.spatial_proj = nn.Linear(d_model, SPATIAL_CHANNELS)
            self.fc_hidden = nn.Linear(d_model * 2, dim)
            self.proj = nn.Linear(dim, dim)
            self._rope_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        def _get_rope(self, gh: int, gw: int, device: torch.device):
            fast_key = (gh, gw, device.index if device.type == "cuda" else -1)
            hit = self._rope_cache.get(fast_key)
            if hit is not None:
                return hit
            coords = build_2d_grid_coords(gh, gw)
            val = build_2d_rope_for_coords(coords, self.head_dim, device)
            self._rope_cache[fast_key] = val
            return val

        def forward_tokens_with_grid(
            self, images: torch.Tensor, use_sdpa: bool = True
        ) -> Tuple[torch.Tensor, int, int]:
            feat = self.patch_embed(images)
            b, _, gh, gw = feat.shape
            x = feat.flatten(2).transpose(1, 2)
            cos, sin = self._get_rope(gh, gw, images.device)
            for blk in self.blocks:
                x = blk(x, cos, sin, use_sdpa=use_sdpa)
            return self.ln_final(x), gh, gw

        def forward_context_tokens(
            self, images: torch.Tensor, ctx_indices: List[int], use_sdpa: bool = True
        ) -> torch.Tensor:
            feat = self.patch_embed(images)
            _b, _, gh, gw = feat.shape
            patches = feat.flatten(2).transpose(1, 2)
            idx_t = torch.tensor(ctx_indices, dtype=torch.long, device=images.device)
            x = patches.index_select(1, idx_t)
            cos_all, sin_all = self._get_rope(gh, gw, images.device)
            cos = cos_all.index_select(2, idx_t)
            sin = sin_all.index_select(2, idx_t)
            for blk in self.blocks:
                x = blk(x, cos, sin, use_sdpa=use_sdpa)
            return self.ln_final(x)

        def forward_all(
            self, images: torch.Tensor, use_sdpa: bool = True
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            tokens, gh, gw = self.forward_tokens_with_grid(images, use_sdpa=use_sdpa)
            b, _, d = tokens.shape
            avg = tokens.mean(dim=1)
            mx = tokens.amax(dim=1)
            z_spat = self.proj(F.gelu(self.fc_hidden(torch.cat([avg, mx], dim=1))))
            sp = self.spatial_proj(tokens).transpose(1, 2).reshape(b, SPATIAL_CHANNELS, gh, gw)
            return z_spat, sp, tokens

    class IJepaPredictor(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            d_model = int(cfg["ijepa_d_model"])
            pd = int(cfg["pred_d_model"])
            ph = int(cfg["pred_n_heads"])
            pl = int(cfg["pred_n_layers"])
            pf = int(cfg["pred_d_ff"])
            self.pd = pd
            self.head_dim = pd // ph
            self.in_proj = nn.Linear(d_model, pd)
            self.mask_token = nn.Parameter(torch.randn(1, 1, pd) * 0.02)
            self.blocks = nn.ModuleList([DualVitBlock(pd, ph, pf) for _ in range(pl)])
            self.ln_out = nn.LayerNorm(pd)
            self.out_proj = nn.Linear(pd, d_model)
            self._coord_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def _get_grid_tables(self, gh: int, gw: int, device: torch.device):
            key = (gh, gw, str(device))
            if key not in self._coord_cache:
                coords = build_2d_grid_coords(gh, gw)
                cos_all, sin_all = build_2d_rope_for_coords(coords, self.head_dim, device)
                sincos_all = build_2d_sincos_for_coords(coords, self.pd, device)
                self._coord_cache[key] = (cos_all, sin_all, sincos_all)
            return self._coord_cache[key]

        def predict_targets(
            self,
            ctx_tokens: torch.Tensor,
            ctx_indices: List[int],
            tgt_indices: List[int],
            gh: int,
            gw: int,
            use_sdpa: bool = True,
        ) -> torch.Tensor:
            b = ctx_tokens.shape[0]
            n_ctx = len(ctx_indices)
            n_tgt = len(tgt_indices)
            device = ctx_tokens.device
            cos_all, sin_all, sincos_all = self._get_grid_tables(gh, gw, device)
            seq_idx = torch.tensor(ctx_indices + tgt_indices, dtype=torch.long, device=device)
            cos = cos_all.index_select(2, seq_idx)
            sin = sin_all.index_select(2, seq_idx)
            ctx_pos = sincos_all.index_select(1, seq_idx[:n_ctx]).to(dtype=ctx_tokens.dtype)
            tgt_pos = sincos_all.index_select(1, seq_idx[n_ctx:]).to(dtype=ctx_tokens.dtype)
            ctx_in = self.in_proj(ctx_tokens) + ctx_pos
            tgt_in = self.mask_token.to(dtype=ctx_tokens.dtype).expand(b, n_tgt, -1) + tgt_pos
            x = torch.cat([ctx_in, tgt_in], dim=1)
            for blk in self.blocks:
                x = blk(x, cos, sin, use_sdpa=use_sdpa)
            return self.out_proj(self.ln_out(x[:, n_ctx:, :]))

    class DualTowerFusionHead(nn.Module):
        def __init__(self, spatial_d_model: int, dim: int = HUB_DIM, private_dim: int = PRIVATE_DIM):
            super().__init__()
            init_raw = torch.tensor([raw_from_alpha(1.0), raw_from_alpha(0.5)], dtype=torch.float32)
            self.alpha_raw = nn.Parameter(init_raw)
            self.shared_fc1 = nn.Linear(dim, dim)
            self.shared_fc2 = nn.Linear(dim, dim)
            self.private_enc = nn.Linear(dim, private_dim)
            self.private_recon = nn.Linear(private_dim, spatial_d_model)
            self.dim = dim
            self.private_dim = private_dim

        def alpha_gains(self) -> List[float]:
            a = (F.softplus(self.alpha_raw.detach().float()) + DEFAULT_ALPHA_MIN).clamp(
                DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX
            )
            return [float(a[0].item()), float(a[1].item())]

        def forward_with_masks(
            self,
            z_sem: torch.Tensor,
            z_spat: torch.Tensor,
            mask_sem: Optional[torch.Tensor] = None,
            mask_spat: Optional[torch.Tensor] = None,
        ):
            alpha = (F.softplus(self.alpha_raw.float()) + DEFAULT_ALPHA_MIN).clamp(
                DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX
            ).to(dtype=z_sem.dtype)
            sem_n = rms_normalize(z_sem, DEFAULT_RMS_EPS) * alpha[0]
            spat_n = rms_normalize(z_spat, DEFAULT_RMS_EPS) * alpha[1]
            sem_d = sem_n * mask_sem if mask_sem is not None else sem_n
            spat_d = spat_n * mask_spat if mask_spat is not None else spat_n
            fused = (sem_d + spat_d) * 0.5
            delta = self.shared_fc2(F.gelu(self.shared_fc1(fused)))
            z_shared_raw = fused + delta * 0.25
            z_shared = F.normalize(z_shared_raw.float(), p=2, dim=-1, eps=1e-6)
            z_private = self.private_enc(spat_n)
            private_recon = self.private_recon(z_private)
            return z_shared, z_shared_raw, z_private, private_recon

    class VisionDualTowerEncoder(nn.Module):
        def __init__(self, cfg: dict, dim: int = HUB_DIM, drop_path: float = 0.0):
            super().__init__()
            self.cfg = cfg
            self.dim = dim
            self.semantic = ConvNeXtPicoTower(
                cfg["convnext_blocks"],
                dim,
                drop_path=drop_path,
                repeats=cfg.get("convnext_repeats", [1, 1, 1]),
                kernel_size=int(cfg.get("convnext_kernel", 5)),
                expand=int(cfg.get("convnext_expand", 3)),
                use_v2=bool(cfg.get("convnext_v2", False)),
            )
            self.spatial = IJepaSpatialTower(cfg, dim, drop_path=drop_path)
            self.fusion = DualTowerFusionHead(cfg["ijepa_d_model"], dim, PRIVATE_DIM)

        def forward_all(
            self,
            images: torch.Tensor,
            mask_sem: Optional[torch.Tensor] = None,
            mask_spat: Optional[torch.Tensor] = None,
            use_sdpa: bool = True,
            return_maps: bool = False,
            r2: Optional[int] = None,
            r3: Optional[int] = None,
        ):
            z_sem, map_sem = self.semantic.forward_with_passes(images, r2=r2, r3=r3)
            z_spat, map_spat, tokens = self.spatial.forward_all(images, use_sdpa=use_sdpa)
            spatial_target = tokens.mean(dim=1).detach()
            z_shared, z_shared_raw, z_private, private_recon = self.fusion.forward_with_masks(
                z_sem, z_spat, mask_sem, mask_spat
            )
            spatial_map = map_sem + map_spat * 0.25
            if return_maps:
                return (
                    z_shared,
                    z_shared_raw,
                    z_private,
                    private_recon,
                    spatial_target,
                    spatial_map,
                    map_sem,
                    map_spat,
                )
            return z_shared, z_shared_raw, z_private, private_recon, spatial_target, spatial_map

    def export_model_to_nrub(
        model: VisionDualTowerEncoder, template_bpk: Path, out_bpk: Path
    ) -> None:
        ck = NrubCheckpoint(template_bpk)
        written: set = set()
        orig_set_numpy = ck.set_numpy

        def tracked_set(name: str, arr: np.ndarray) -> None:
            orig_set_numpy(name, arr)
            written.add(name)

        ck.set_numpy = tracked_set  # type: ignore[method-assign]
        s = model.semantic
        save_conv2d(s.stem_conv, ck, "semantic.stem_conv")
        save_norm(s.stem_gn, ck, "semantic.stem_gn")
        for tag, down, gn, blks in (
            ("s1", s.s1_down, s.s1_gn, s.s1_blocks),
            ("s2", s.s2_down, s.s2_gn, s.s2_blocks),
            ("s3", s.s3_down, s.s3_gn, s.s3_blocks),
        ):
            save_conv2d(down, ck, f"semantic.{tag}_down")
            save_norm(gn, ck, f"semantic.{tag}_gn")
            for i, blk in enumerate(blks):
                p = f"semantic.{tag}_blocks.{i}"
                save_conv2d(blk.dw_conv, ck, f"{p}.dw_conv")
                save_norm(blk.gn, ck, f"{p}.gn")
                save_conv2d(blk.pw_expand, ck, f"{p}.pw_expand")
                save_conv2d(blk.pw_proj, ck, f"{p}.pw_proj")
                if blk.use_v2:
                    ck.set_numpy(f"{p}.v2.grn_gamma", blk.grn_gamma.detach().float().cpu().numpy())
                    ck.set_numpy(f"{p}.v2.grn_beta", blk.grn_beta.detach().float().cpu().numpy())
                    ck.set_numpy(f"{p}.v2.layer_scale", blk.layer_scale.detach().float().cpu().numpy())
        save_linear(s.se3.fc1, ck, "semantic.se3.fc1")
        save_linear(s.se3.fc2, ck, "semantic.se3.fc2")
        save_linear(s.fc_hidden, ck, "semantic.fc_hidden")
        save_linear(s.spatial_fc, ck, "semantic.spatial_fc")
        save_linear(s.proj, ck, "semantic.proj")

        sp = model.spatial
        save_conv2d(sp.patch_embed, ck, "spatial.patch_embed")
        for i, blk in enumerate(sp.blocks):
            p = f"spatial.blocks.{i}"
            save_norm(blk.ln1, ck, f"{p}.ln1")
            save_linear(blk.qkv, ck, f"{p}.qkv")
            save_linear(blk.out_proj, ck, f"{p}.out_proj")
            save_norm(blk.ln2, ck, f"{p}.ln2")
            save_linear(blk.fc1, ck, f"{p}.fc1")
            save_linear(blk.fc2, ck, f"{p}.fc2")
        save_norm(sp.ln_final, ck, "spatial.ln_final")
        save_linear(sp.spatial_proj, ck, "spatial.spatial_proj")
        save_linear(sp.fc_hidden, ck, "spatial.fc_hidden")
        save_linear(sp.proj, ck, "spatial.proj")

        fu = model.fusion
        ck.set_numpy("fusion.alpha_raw", fu.alpha_raw.detach().float().cpu().numpy())
        save_linear(fu.shared_fc1, ck, "fusion.shared_fc1")
        save_linear(fu.shared_fc2, ck, "fusion.shared_fc2")
        save_linear(fu.private_enc, ck, "fusion.private_enc")
        save_linear(fu.private_recon, ck, "fusion.private_recon")
        expected = set(ck.tensors.keys())
        if written != expected:
            missing = sorted(expected - written)
            extra = sorted(written - expected)
            raise RuntimeError(f"NRUB export key mismatch: missing={missing} extra={extra}")
        ck.save(out_bpk)

    def load_model_from_nrub(model: VisionDualTowerEncoder, bpk_path: Path) -> None:
        ck = NrubCheckpoint(bpk_path)
        s = model.semantic
        load_conv2d(s.stem_conv, ck, "semantic.stem_conv")
        load_norm(s.stem_gn, ck, "semantic.stem_gn")
        for tag, down, gn, blks in (
            ("s1", s.s1_down, s.s1_gn, s.s1_blocks),
            ("s2", s.s2_down, s.s2_gn, s.s2_blocks),
            ("s3", s.s3_down, s.s3_gn, s.s3_blocks),
        ):
            load_conv2d(down, ck, f"semantic.{tag}_down")
            load_norm(gn, ck, f"semantic.{tag}_gn")
            for i, blk in enumerate(blks):
                p = f"semantic.{tag}_blocks.{i}"
                load_conv2d(blk.dw_conv, ck, f"{p}.dw_conv")
                load_norm(blk.gn, ck, f"{p}.gn")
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
        sp = model.spatial
        load_conv2d(sp.patch_embed, ck, "spatial.patch_embed")
        for i, blk in enumerate(sp.blocks):
            p = f"spatial.blocks.{i}"
            load_norm(blk.ln1, ck, f"{p}.ln1")
            load_linear(blk.qkv, ck, f"{p}.qkv")
            load_linear(blk.out_proj, ck, f"{p}.out_proj")
            load_norm(blk.ln2, ck, f"{p}.ln2")
            load_linear(blk.fc1, ck, f"{p}.fc1")
            load_linear(blk.fc2, ck, f"{p}.fc2")
        load_norm(sp.ln_final, ck, "spatial.ln_final")
        load_linear(sp.spatial_proj, ck, "spatial.spatial_proj")
        load_linear(sp.fc_hidden, ck, "spatial.fc_hidden")
        load_linear(sp.proj, ck, "spatial.proj")
        fu = model.fusion
        fu.alpha_raw.data.copy_(torch.from_numpy(ck.get_numpy("fusion.alpha_raw")))
        load_linear(fu.shared_fc1, ck, "fusion.shared_fc1")
        load_linear(fu.shared_fc2, ck, "fusion.shared_fc2")
        load_linear(fu.private_enc, ck, "fusion.private_enc")
        load_linear(fu.private_recon, ck, "fusion.private_recon")

    # -----------------------------------------------------------------------
    # Datasets
    # -----------------------------------------------------------------------
    class IJepaMixedDataset(Dataset):
        def __init__(
            self,
            vision_manifest: Optional[str],
            m36d_dir: Optional[str],
            max_m36d_clips: int,
            img_size: int = 256,
            seed: int = 42,
            norm_mean: Tuple[float, float, float] = IMAGENET_MEAN,
            norm_std: Tuple[float, float, float] = IMAGENET_STD,
        ):
            self.items: List[Tuple[str, str]] = []
            if vision_manifest:
                mp = Path(vision_manifest)
                base_dir = mp.parent
                with mp.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        rel = row["image"]
                        p = base_dir / rel
                        if not p.is_absolute():
                            p = p.resolve()
                        self.items.append(("img", str(p)))
            if m36d_dir and max_m36d_clips > 0:
                m_paths = sorted(
                    str(p)
                    for p in Path(m36d_dir).rglob("*.m36d")
                    if p.name.startswith(PHOTOREAL_PREFIXES)
                )
                rng = random.Random(seed)
                if len(m_paths) > max_m36d_clips:
                    m_paths = rng.sample(m_paths, max_m36d_clips)
                for p in m_paths:
                    self.items.append(("m36d", p))
            if not self.items:
                raise RuntimeError("IJepaMixedDataset found 0 training items")
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(
                        img_size,
                        scale=(0.45, 1.0),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize(norm_mean, norm_std),
                ]
            )
            self.img_size = img_size

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> torch.Tensor:
            n = len(self.items)
            rng = random.Random()
            for attempt in range(4):
                kind, path = self.items[(idx + attempt) % n]
                try:
                    if kind == "img":
                        with Image.open(path) as im:
                            img = im.convert("RGB")
                            return self.transform(img)
                    else:
                        img = read_m36d_random_rgb(path, rng)
                        if img is not None:
                            return self.transform(img)
                except Exception:
                    continue
            return torch.zeros(3, self.img_size, self.img_size, dtype=torch.float32)

    class MultiScaleBatchSampler:
        """Epoch-shuffled drop_last batch sampler assigning a single `(H, W)` per batch."""

        def __init__(
            self,
            n_items: int,
            batch_size: int,
            scales: List[Tuple[int, int]],
            seed: int = 42,
        ):
            self.n_items = n_items
            self.batch_size = batch_size
            self.scales = scales
            self.seed = seed
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __len__(self) -> int:
            return self.n_items // self.batch_size

        def __iter__(self):
            rng = random.Random(self.seed + self.epoch * 1_000_003)
            order = list(range(self.n_items))
            rng.shuffle(order)
            n_batches = self.n_items // self.batch_size
            for b_idx in range(n_batches):
                hw = self.scales[(self.epoch * 7 + b_idx) % len(self.scales)]
                base = b_idx * self.batch_size
                yield [(order[base + k], hw) for k in range(self.batch_size)]

    class SigLipTargetDataset(Dataset):
        def __init__(
            self,
            vision_manifest: str,
            targets_dir: str,
            indices: List[int],
            img_size: int = 256,
            is_val: bool = False,
        ):
            self.base_dir = Path(vision_manifest).parent
            tdir = Path(targets_dir)
            idx_rows = json.loads((tdir / "siglip_targets_index.json").read_text(encoding="utf-8"))
            self.rows = [idx_rows[i] for i in indices]
            self.pos_mem = np.memmap(tdir / "siglip_targets_pos.f16", dtype="<f2", mode="r").reshape(-1, HUB_DIM)
            self.neg_mem = np.memmap(tdir / "siglip_targets_neg.f16", dtype="<f2", mode="r").reshape(-1, HUB_DIM)
            self.is_val = is_val
            self.img_size = img_size
            if is_val:
                self.val_post = transforms.Compose(
                    [
                        transforms.ToTensor(),
                        transforms.Normalize(RUST_VISION_MEAN, RUST_VISION_STD),
                    ]
                )
            else:
                self.train_post = transforms.Compose(
                    [
                        transforms.RandomHorizontalFlip(0.5),
                        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
                        transforms.ToTensor(),
                        transforms.Normalize(RUST_VISION_MEAN, RUST_VISION_STD),
                    ]
                )

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, item):
            if isinstance(item, tuple):
                idx, (dst_h, dst_w) = item
            else:
                idx = int(item)
                dst_h, dst_w = self.img_size, self.img_size
            r = self.rows[idx]
            p = self.base_dir / r["image"]
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                lb = letterbox_pil_rgb_hw(rgb, dst_h, dst_w)
                if self.is_val:
                    img = self.val_post(lb)
                else:
                    img = self.train_post(lb)
                    # 50% spatial cutout matching Rust `augment_vision_batch_hw`.
                    if random.random() < 0.5:
                        ch_h = random.randint(max(4, dst_h // 8), max(5, dst_h // 4))
                        ch_w = random.randint(max(4, dst_w // 8), max(5, dst_w // 4))
                        y0 = random.randint(0, max(0, dst_h - ch_h))
                        x0 = random.randint(0, max(0, dst_w - ch_w))
                        img[:, y0 : y0 + ch_h, x0 : x0 + ch_w] = 0.0
            po, pc = int(r["pos_offset"]), max(1, int(r["pos_count"]))
            no, nc = int(r["neg_offset"]), int(r["neg_count"])
            pick = 0 if self.is_val else random.randrange(pc)
            pos_vec = np.array(self.pos_mem[po + pick], dtype=np.float32)
            if nc >= pc and (nc % pc) == 0:
                neg_per_pos = nc // pc
                nb = no + pick * neg_per_pos
                raw_n = np.array(self.neg_mem[nb : nb + min(5, neg_per_pos)], dtype=np.float32)
            elif nc > 0:
                raw_n = np.array(self.neg_mem[no : no + min(5, nc)], dtype=np.float32)
            else:
                raw_n = np.zeros((0, HUB_DIM), dtype=np.float32)
            if raw_n.shape[0] == 5:
                neg_vecs = raw_n
            elif raw_n.shape[0] > 0:
                pad = np.repeat(raw_n[-1:], 5 - raw_n.shape[0], axis=0)
                neg_vecs = np.concatenate([raw_n, pad], axis=0)
            else:
                neg_vecs = np.zeros((5, HUB_DIM), dtype=np.float32)
            return img, torch.from_numpy(pos_vec), torch.from_numpy(neg_vecs)

    # -----------------------------------------------------------------------
    # Losses
    # -----------------------------------------------------------------------
    def var_cov_loss(z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Anti-collapse variance + off-diagonal covariance regularization (VICReg/SIGReg style)."""
        x = z.float().reshape(-1, z.shape[-1])
        x = x - x.mean(dim=0, keepdim=True)
        std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
        var_term = F.relu(1.0 - std).mean()
        n, d = x.shape
        cov = (x.T @ x) / float(max(n - 1, 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_term = (off_diag * off_diag).mean()
        return var_term + 0.04 * cov_term, float(std.mean().item())

    def siglip_loss(z_vis: torch.Tensor, z_txt: torch.Tensor, temp: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        zv = F.normalize(z_vis.float(), p=2, dim=-1, eps=1e-6)
        zt = F.normalize(z_txt.float(), p=2, dim=-1, eps=1e-6)
        logits = (zv @ zt.T) * temp.float() + bias.float()
        b = zv.shape[0]
        labels = torch.eye(b, device=zv.device) * 2.0 - 1.0
        return F.softplus(-labels * logits).sum(dim=1).mean()

    def epps_pulley_sigreg_pt(h_raw: torch.Tensor, num_slices: int = 16) -> torch.Tensor:
        """Exact PyTorch mirror of Rust `world_model.rs::compute_sigreg_loss` (Epps-Pulley CF)."""
        m, d = h_raw.shape
        slices = max(int(num_slices), 4)
        if m < 2 or d == 0:
            return h_raw.new_zeros(())
        h = h_raw.float()
        sub_dim = d if d <= 16 else max(d // 2, 16)
        coords = torch.randperm(d, device=h.device)[:sub_dim]
        proj = h.new_zeros((d, slices))
        vecs = torch.randn((sub_dim, slices), device=h.device, dtype=torch.float32)
        vecs = F.normalize(vecs, p=2, dim=0, eps=1e-6)
        proj.index_copy_(0, coords, vecs)
        u = h @ proj  # [m, slices]
        knots = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
        acc = h.new_zeros(())
        for t in knots:
            scaled = u * t
            re = torch.cos(scaled).mean(dim=0)
            im = torch.sin(scaled).mean(dim=0)
            target_phi = math.exp(-0.5 * t * t)
            knot_loss = ((re - target_phi).pow(2) + im.pow(2)).mean() * target_phi
            acc = acc + knot_loss
        return acc / float(len(knots))

    def correlated_sigreg_loss_pt(
        z_a_raw: torch.Tensor,
        z_b_raw: torch.Tensor,
        target_rho: float = 0.72,
        num_slices: int = 16,
    ) -> torch.Tensor:
        """Exact PyTorch mirror of Rust `world_model.rs::compute_correlated_sigreg_loss`."""
        rho = max(-0.95, min(0.95, float(target_rho)))
        s_plus = 1.0 / math.sqrt(max(2.0 * (1.0 + rho), 1e-4))
        s_minus = 1.0 / math.sqrt(max(2.0 * (1.0 - rho), 1e-4))
        a = z_a_raw.float()
        b = z_b_raw.float()
        u_plus = (a + b) * s_plus
        u_minus = (a - b) * s_minus
        return 0.5 * (
            epps_pulley_sigreg_pt(u_plus, num_slices=num_slices)
            + epps_pulley_sigreg_pt(u_minus, num_slices=num_slices)
        )

    def cross_decorr_loss(z_shared: torch.Tensor, z_private: torch.Tensor) -> torch.Tensor:
        b, d = z_shared.shape
        _, p = z_private.shape
        if b < 2:
            return z_shared.new_zeros(())
        zs = z_shared.float()
        zp = z_private.float()
        zs = (zs - zs.mean(0, keepdim=True)) / torch.sqrt((zs - zs.mean(0, keepdim=True)).pow(2).mean(0, keepdim=True) + 1e-5)
        zp = (zp - zp.mean(0, keepdim=True)) / torch.sqrt((zp - zp.mean(0, keepdim=True)).pow(2).mean(0, keepdim=True) + 1e-5)
        cov = (zs.T @ zp) / float(b)
        return cov.pow(2).mean() * math.sqrt(float(min(d, p)))

    # -----------------------------------------------------------------------
    # Stage 1: I-JEPA Spatial SSL
    # -----------------------------------------------------------------------
    def train_stage1_ijepa(args: argparse.Namespace) -> None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = ARCH_CONFIGS[args.arch]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None

        rgb_norm = (
            ("rust" if cfg.get("convnext_v2", False) else "imagenet")
            if args.rgb_norm == "auto"
            else args.rgb_norm
        )
        norm_mean, norm_std = (
            (RUST_VISION_MEAN, RUST_VISION_STD)
            if rgb_norm == "rust"
            else (IMAGENET_MEAN, IMAGENET_STD)
        )
        ds = IJepaMixedDataset(
            args.vision_manifest,
            args.m36d_dir,
            args.max_m36d_clips,
            img_size=256,
            seed=args.seed,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        print(f"Stage 1 rgb_norm={rgb_norm} mean={norm_mean} std={norm_std}", flush=True)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            prefetch_factor=4 if args.workers > 0 else None,
            persistent_workers=args.workers > 0,
            drop_last=True,
        )
        n_img = sum(1 for k, _ in ds.items if k == "img")
        n_vid = sum(1 for k, _ in ds.items if k == "m36d")
        print(
            f"=== M142-2b Stage 1 I-JEPA | arch={args.arch} | imgs={n_img} + m36d={n_vid} "
            f"| bs={args.batch_size} | steps/ep={len(loader)} | epochs={args.epochs} | amp={args.amp} ==="
        )

        online = IJepaSpatialTower(cfg, HUB_DIM).to(device)
        target = IJepaSpatialTower(cfg, HUB_DIM).to(device)
        target.load_state_dict(online.state_dict())
        for p in target.parameters():
            p.requires_grad_(False)
        predictor = IJepaPredictor(cfg).to(device)

        n_params = sum(p.numel() for p in online.parameters())
        n_pred = sum(p.numel() for p in predictor.parameters())
        print(f"IJepaSpatialTower params={n_params:,} | IJepaPredictor params={n_pred:,} | device={device}")

        opt = torch.optim.AdamW(
            list(online.parameters()) + list(predictor.parameters()),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.05,
        )
        use_amp = args.amp == "bf16" and device.type == "cuda"
        total_steps = args.epochs * len(loader)
        warmup_steps = min(5 * len(loader), max(1, total_steps // 10))
        rng = random.Random(args.seed + 777)

        start_ep = 1
        global_step = 0
        if args.resume_pt and Path(args.resume_pt).is_file():
            ckpt = torch.load(args.resume_pt, map_location=device, weights_only=False)
            online.load_state_dict(ckpt["spatial_state_dict"])
            target.load_state_dict(ckpt["ema_spatial_state_dict"])
            predictor.load_state_dict(ckpt["predictor_state_dict"])
            opt.load_state_dict(ckpt["opt_state_dict"])
            start_ep = int(ckpt["epoch"]) + 1
            global_step = int(ckpt.get("global_step", (start_ep - 1) * len(loader)))
            print(f"Resumed from {args.resume_pt} at epoch {start_ep} (step {global_step})")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_start = time.time()

        for ep in range(start_ep, args.epochs + 1):
            t_ep = time.time()
            online.train()
            predictor.train()
            ema_loss = None
            sum_l1 = sum_cos = sum_vc = sum_std = sum_tstd = 0.0
            steps_run = 0

            for step_in_ep, imgs in enumerate(loader):
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
                imgs = imgs.to(device, non_blocking=True)
                # Multi-scale: every 5th batch downsample to 128x128 (`8x8` patch grid).
                if global_step % 5 == 4:
                    imgs = F.interpolate(imgs, size=(128, 128), mode="area")
                    gh, gw = 8, 8
                else:
                    gh, gw = 16, 16

                # Cosine LR with linear warmup.
                if global_step < warmup_steps:
                    lr_now = args.lr * float(global_step + 1) / float(warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                    lr_now = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                ctx_idx, tgt_idx = sample_ijepa_block_masks_hw(gh, gw, 4, rng)
                tgt_idx_t = torch.tensor(tgt_idx, dtype=torch.long, device=device)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    tgt_all, _, _ = target.forward_tokens_with_grid(imgs, use_sdpa=True)
                    tgt_all = F.layer_norm(tgt_all.float(), (online.d_model,))
                    tgt_toks = tgt_all.index_select(1, tgt_idx_t)
                    tgt_std = float(tgt_all.reshape(-1, online.d_model).std(dim=0).mean().item())

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ctx_toks = online.forward_context_tokens(imgs, ctx_idx, use_sdpa=True)
                    pred_toks = predictor.predict_targets(ctx_toks, ctx_idx, tgt_idx, gh, gw, use_sdpa=True)
                    l1 = F.smooth_l1_loss(pred_toks.float(), tgt_toks.float(), beta=1.0)
                    cos_sim = F.cosine_similarity(pred_toks.float(), tgt_toks.float(), dim=-1).mean()
                    vc, ctx_std = var_cov_loss(ctx_toks)
                    loss = l1 + 0.5 * (1.0 - cos_sim) + 0.05 * vc

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(online.parameters()) + list(predictor.parameters()), 1.0
                )
                opt.step()

                # EMA update (`0.996 -> 0.9995`).
                prog_ema = float(global_step) / float(max(total_steps - 1, 1))
                m = 0.996 + (0.9995 - 0.996) * min(prog_ema, 1.0)
                with torch.no_grad():
                    for tp, op in zip(target.parameters(), online.parameters()):
                        tp.data.mul_(m).add_(op.data, alpha=1.0 - m)

                lv = float(loss.item())
                ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
                sum_l1 += float(l1.item())
                sum_cos += float(cos_sim.item())
                sum_vc += float(vc.item())
                sum_std += ctx_std
                sum_tstd += tgt_std
                steps_run += 1
                global_step += 1

                if args.max_steps > 0 and (global_step <= 5 or global_step % 5 == 0):
                    vram_gb = (
                        torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
                    )
                    print(
                        f"  step {global_step:04d} ({gh}x{gw}) | loss={lv:.4f} l1={l1.item():.4f} "
                        f"cos={cos_sim.item():.3f} vc={vc.item():.3f} tok_std={ctx_std:.3f} "
                        f"tgt_std={tgt_std:.3f} lr={lr_now:.2e} vram={vram_gb:.1f}GiB",
                        flush=True,
                    )
                elif step_in_ep > 0 and step_in_ep % 50 == 0:
                    print(
                        f"  ep {ep:02d} step {step_in_ep:03d}/{len(loader)} | ema={ema_loss:.4f} "
                        f"l1={l1.item():.4f} cos={cos_sim.item():.3f} tok_std={ctx_std:.3f} lr={lr_now:.2e}",
                        flush=True,
                    )

            dt_ep = time.time() - t_ep
            if steps_run == 0:
                break
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            metrics = {
                "epoch": ep,
                "ema_loss": ema_loss,
                "l1": sum_l1 / steps_run,
                "cos": sum_cos / steps_run,
                "vc": sum_vc / steps_run,
                "tok_std": sum_std / steps_run,
                "tgt_std": sum_tstd / steps_run,
                "ema_m": m,
                "lr": lr_now,
                "ep_secs": dt_ep,
                "vram_gib": vram_gb,
            }
            print(
                f"Ep {ep:02d}/{args.epochs:02d} | ema={metrics['ema_loss']:.4f} "
                f"l1={metrics['l1']:.4f} cos={metrics['cos']:.3f} vc={metrics['vc']:.3f} "
                f"tok_std={metrics['tok_std']:.3f} tgt_std={metrics['tgt_std']:.3f} "
                f"m={m:.4f} lr={lr_now:.2e} | {dt_ep:.1f}s | peak_vram={vram_gb:.1f}GiB",
                flush=True,
            )

            should_save = (args.max_steps == 0) and (ep % args.save_every == 0 or ep == args.epochs)
            if should_save:
                payload = {
                    "arch": args.arch,
                    "arch_cfg": arch_cfg_to_meta(cfg),
                    "epoch": ep,
                    "global_step": global_step,
                    "metrics": metrics,
                    "spatial_state_dict": online.state_dict(),
                    "ema_spatial_state_dict": target.state_dict(),
                    "predictor_state_dict": predictor.state_dict(),
                    "opt_state_dict": opt.state_dict(),
                }
                latest_p = out_dir / "stage1_ijepa_latest.pt"
                ep_p = out_dir / f"stage1_ijepa_ep{ep}.pt"
                atomic_torch_save(payload, latest_p)
                atomic_torch_save(payload, ep_p)
                if mirror_dir is not None:
                    atomic_copy(ep_p, mirror_dir / ep_p.name)
                    atomic_copy(latest_p, mirror_dir / latest_p.name)
                print(f"Saved checkpoint: {ep_p}", flush=True)

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        print(f"=== Stage 1 done in {time.time() - t_start:.1f}s ===", flush=True)

    # -----------------------------------------------------------------------
    # Stage 2: SigLIP + 5-way NegCLIP + M119 Fusion Hygiene
    # -----------------------------------------------------------------------
    def train_stage2_siglip(args: argparse.Namespace) -> None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = ARCH_CONFIGS[args.arch]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None

        tdir = Path(args.targets_dir)
        base_img_dir = Path(args.vision_manifest).parent
        idx_rows = json.loads((tdir / "siglip_targets_index.json").read_text(encoding="utf-8"))
        all_idx = [i for i, r in enumerate(idx_rows) if (base_img_dir / r["image"]).is_file()]
        missing_n = len(idx_rows) - len(all_idx)
        print(
            f"SigLIP target manifest check: kept={len(all_idx)} missing={missing_n} total={len(idx_rows)}",
            flush=True,
        )
        if not all_idx or missing_n > int(0.05 * max(len(idx_rows), 1)):
            raise RuntimeError(
                f"SigLIP target image check failed: kept={len(all_idx)} missing={missing_n} (base={base_img_dir})"
            )
        rng = random.Random(args.seed ^ 0x9999_1200)
        rng.shuffle(all_idx)
        val_n = min(max(len(all_idx) // 20, 16), 512, max(len(all_idx) // 2, 1))
        val_idx = all_idx[:val_n]
        train_idx = all_idx[val_n:]

        train_ds = SigLipTargetDataset(args.vision_manifest, args.targets_dir, train_idx, img_size=256, is_val=False)
        val_ds = SigLipTargetDataset(args.vision_manifest, args.targets_dir, val_idx, img_size=256, is_val=True)
        batch_sampler: Optional[MultiScaleBatchSampler] = None
        if args.multi_scale:
            scales = [(256, 256), (256, 256), (256, 256), (128, 128), (224, 384)]
            batch_sampler = MultiScaleBatchSampler(len(train_ds), args.batch_size, scales, seed=args.seed)
            train_loader = DataLoader(
                train_ds,
                batch_sampler=batch_sampler,
                num_workers=args.workers,
                pin_memory=True,
                prefetch_factor=4 if args.workers > 0 else None,
                persistent_workers=args.workers > 0,
            )
        else:
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=True,
                prefetch_factor=4 if args.workers > 0 else None,
                persistent_workers=args.workers > 0,
                drop_last=True,
            )
        val_loader = DataLoader(
            val_ds,
            batch_size=min(args.batch_size, 256),
            shuffle=False,
            num_workers=min(args.workers, 4),
            pin_memory=True,
        )

        model = VisionDualTowerEncoder(cfg, HUB_DIM, drop_path=args.drop_path).to(device)
        s1_epochs = args.ijepa_epochs_meta
        if args.stage1_pt and Path(args.stage1_pt).is_file():
            s1 = torch.load(args.stage1_pt, map_location=device, weights_only=False)
            sd = s1.get("ema_spatial_state_dict") or s1["spatial_state_dict"]
            model.spatial.load_state_dict(sd)
            s1_epochs = int(s1.get("epoch", args.ijepa_epochs_meta))
            print(f"Loaded Stage-1 EMA spatial weights from {args.stage1_pt} (ep={s1_epochs})")

        sp_proj_init = model.spatial.spatial_proj.weight.detach().float().clone()
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        log_temp = nn.Parameter(torch.tensor([math.log(10.0)], device=device))
        bias = nn.Parameter(torch.tensor([-10.0], device=device))
        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"=== M142-2b Stage 2 SigLIP v2 | arch={args.arch} params={n_params:,} ({n_params*4/1024**2:.2f} MiB) "
            f"| train={len(train_ds)} val={len(val_ds)} | bs={args.batch_size} | epochs={args.epochs} "
            f"| lr={args.lr:.2e} wd={args.weight_decay} dp={args.drop_path} ema={args.ema_decay} "
            f"ms={args.multi_scale} lhn={args.lambda_hard_neg} ===",
            flush=True,
        )

        sp_main_ids = {
            id(p)
            for mod in (model.spatial.spatial_proj, model.spatial.fc_hidden, model.spatial.proj)
            for p in mod.parameters()
        }
        spatial_backbone_params = [p for p in model.spatial.parameters() if id(p) not in sp_main_ids]
        main_params = (
            list(model.semantic.parameters())
            + list(model.fusion.parameters())
            + list(model.spatial.spatial_proj.parameters())
            + list(model.spatial.fc_hidden.parameters())
            + list(model.spatial.proj.parameters())
        )
        opt = torch.optim.AdamW(
            [
                {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": spatial_backbone_params, "lr": args.lr * 0.25, "weight_decay": args.weight_decay},
                {"params": [log_temp, bias], "lr": args.lr * 2.0, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        use_amp = args.amp == "bf16" and device.type == "cuda"
        total_steps = args.epochs * len(train_loader)
        warmup_steps = min(2 * len(train_loader), max(1, total_steps // 10))
        hn_w = torch.tensor([0.9, 0.9, 1.35, 1.45, 0.9], device=device, dtype=torch.float32) / 5.5
        global_step = 0
        best_score = -1.0
        best_metrics: dict = {}

        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            if batch_sampler is not None:
                batch_sampler.set_epoch(ep - 1)
            model.train()
            ema_loss = None
            for step_in_ep, (imgs, pos_z, neg_z) in enumerate(train_loader):
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
                imgs = imgs.to(device, non_blocking=True)
                pos_z = F.normalize(pos_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                neg_z = F.normalize(neg_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                if global_step < warmup_steps:
                    lr_scale = float(global_step + 1) / float(warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                    lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                opt.param_groups[0]["lr"] = args.lr * lr_scale
                opt.param_groups[1]["lr"] = args.lr * 0.25 * lr_scale
                opt.param_groups[2]["lr"] = args.lr * 2.0 * lr_scale

                b = imgs.shape[0]
                m_sem = torch.ones((b, 1), device=device, dtype=torch.bfloat16 if use_amp else torch.float32)
                m_spat = torch.ones_like(m_sem)
                r = torch.rand(b, device=device)
                drop_sem = r < 0.10
                drop_spat = (r >= 0.10) & (r < 0.20)
                m_sem[drop_sem] = 0.0
                m_spat[drop_sem] = 2.0
                m_sem[drop_spat] = 2.0
                m_spat[drop_spat] = 0.0

                opt.zero_grad(set_to_none=True)
                r2_step = int(cfg.get("convnext_repeats", [1, 1, 1])[1])
                r3_max = int(cfg.get("convnext_repeats", [1, 1, 1])[2])
                if r3_max > 1:
                    r3_step = random.choices([2, 3, 4], weights=[0.15, 0.20, 0.65], k=1)[0]
                else:
                    r3_step = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    (
                        z_shared,
                        z_shared_raw,
                        z_priv,
                        priv_recon,
                        spat_tgt,
                        _smap,
                        map_sem,
                        map_spat,
                    ) = model.forward_all(
                        imgs,
                        mask_sem=m_sem,
                        mask_spat=m_spat,
                        use_sdpa=True,
                        return_maps=True,
                        r2=r2_step,
                        r3=r3_step,
                    )
                temp = log_temp.exp().clamp(5.0, 50.0)
                l_sig = siglip_loss(z_shared, pos_z, temp, bias)
                # Fixed-scale 10.0 saturating pairwise softplus margin (matches Rust `vision_dual_tower.rs:2123-2128`),
                # downweighting template-synthetic add_obj/add_att (indices 3, 4).
                sim_pos = (z_shared * pos_z).sum(dim=-1, keepdim=True)
                sim_neg = torch.einsum("bd,bkd->bk", z_shared, neg_z)
                l_hn = (F.softplus(-10.0 * (sim_pos - sim_neg - 0.04)) * hn_w).sum(dim=1).mean()
                l_cos = (1.0 - sim_pos.squeeze(1)).mean()
                l_decorr = cross_decorr_loss(z_shared, z_priv)
                l_recon = F.mse_loss(priv_recon.float(), spat_tgt.float())
                l_sigreg = correlated_sigreg_loss_pt(
                    z_shared_raw, pos_z * math.sqrt(float(HUB_DIM)), target_rho=0.72, num_slices=16
                )
                # Train `spatial.spatial_proj` into `map_sem`'s 320d channel basis & semantic hub.
                l_sp_basis = (
                    1.0 - F.cosine_similarity(map_spat.float(), map_sem.detach().float(), dim=1, eps=1e-6)
                ).mean()
                ms_f = map_spat.float()
                _sb, _sc, s_hh, s_ww = ms_f.shape
                sp_avg = ms_f.mean(dim=(2, 3))
                sp_max = ms_f.amax(dim=(2, 3))
                if s_hh >= 2 and s_ww >= 2:
                    s_hm, s_wm = s_hh // 2, s_ww // 2
                    sp_h_diff = (ms_f[:, :, :, :s_wm].mean(dim=(2, 3)) - ms_f[:, :, :, s_wm:].mean(dim=(2, 3))) * 0.5
                    sp_v_diff = (ms_f[:, :, :s_hm, :].mean(dim=(2, 3)) - ms_f[:, :, s_hm:, :].mean(dim=(2, 3))) * 0.5
                else:
                    sp_h_diff = torch.zeros_like(sp_avg)
                    sp_v_diff = torch.zeros_like(sp_avg)
                sp_pool = torch.cat([sp_avg, sp_max], dim=1)
                sp_quad = torch.cat([sp_h_diff, sp_v_diff], dim=1)
                fc_h_b = model.semantic.fc_hidden.bias.detach().float() if model.semantic.fc_hidden.bias is not None else None
                sp_fc_b = model.semantic.spatial_fc.bias.detach().float() if model.semantic.spatial_fc.bias is not None else None
                proj_b = model.semantic.proj.bias.detach().float() if model.semantic.proj.bias is not None else None
                sp_h = (
                    F.gelu(F.linear(sp_pool, model.semantic.fc_hidden.weight.detach().float(), fc_h_b))
                    + F.gelu(F.linear(sp_quad, model.semantic.spatial_fc.weight.detach().float(), sp_fc_b)) * 0.25
                )
                sp_z = F.normalize(
                    F.linear(sp_h, model.semantic.proj.weight.detach().float(), proj_b), p=2, dim=-1, eps=1e-6
                )
                l_sp_sem = (1.0 - (sp_z * pos_z).sum(dim=-1)).mean()
                loss = (
                    l_sig
                    + args.lambda_hard_neg * l_hn
                    + float(args.lambda_cos) * l_cos
                    + 2.0 * l_decorr
                    + 0.10 * l_recon
                    + 0.04 * l_sigreg
                    + float(args.lambda_sp_basis) * l_sp_basis
                    + float(args.lambda_sp_sem) * l_sp_sem
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at ep={ep} step={global_step}: "
                        f"sig={l_sig.item()} hn={l_hn.item()} sr={l_sigreg.item()} sp={l_sp_sem.item()}"
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [log_temp, bias], 1.0)
                opt.step()
                # EMA update (ramp decay gently during early steps).
                ema_d = min(float(args.ema_decay), float(global_step + 1) / float(global_step + 10))
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_d).add_(p_cur, alpha=1.0 - ema_d)
                lv = float(loss.item())
                ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
                global_step += 1

            # Validation on EMA weights: R@1, R@10, 2-way neg (Rust parity), 6-way neg, val_cos
            ema_model.eval()
            zv_l, zp_l, neg2_hits, neg6_hits, neg_tot, cos_sum = [], [], 0, 0, 0, 0.0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for imgs, pos_z, neg_z in val_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    pos_z = F.normalize(pos_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                    neg_z = F.normalize(neg_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                    z_shared, *_ = ema_model.forward_all(imgs, use_sdpa=True)
                    zf = z_shared.float()
                    zv_l.append(zf.cpu())
                    zp_l.append(pos_z.cpu())
                    sp = (zf * pos_z).sum(dim=-1, keepdim=True)
                    sn = torch.einsum("bd,bkd->bk", zf, neg_z)
                    cos_sum += float(sp.sum().item())
                    neg2_hits += int((sp > sn[:, 0:1]).sum().item())
                    neg6_hits += int((sp > sn.max(dim=1, keepdim=True).values).sum().item())
                    neg_tot += imgs.shape[0]
            zv_all = torch.cat(zv_l, dim=0)
            zp_all = torch.cat(zp_l, dim=0)
            sim = zv_all @ zp_all.T
            ranks = (sim > (sim.diag().unsqueeze(1) + 1e-6)).sum(dim=1)
            r1 = float((ranks < 1).float().mean().item())
            r10 = float((ranks < 10).float().mean().item())
            neg2_acc = float(neg2_hits) / float(max(neg_tot, 1))
            neg6_acc = float(neg6_hits) / float(max(neg_tot, 1))
            val_cos = cos_sum / float(max(neg_tot, 1))
            score = r10 + 0.5 * r1 + 0.25 * neg2_acc + 0.25 * neg6_acc
            t_val = float(log_temp.exp().clamp(5.0, 50.0).item())
            b_val = float(bias.item())
            sp_delta = float((model.spatial.spatial_proj.weight.detach().float() - sp_proj_init).norm().item())
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            )
            print(
                f"Ep {ep:02d}/{args.epochs:02d} | ema={ema_loss or 0.0:.4f} | "
                f"val R@1={r1*100:.2f}% R@10={r10*100:.2f}% neg2={neg2_acc*100:.2f}% neg6={neg6_acc*100:.2f}% cos={val_cos:.4f} | "
                f"T={t_val:.2f} b={b_val:.2f} alphas={[round(a,3) for a in ema_model.fusion.alpha_gains()]} "
                f"sp_d={sp_delta:.4f} | vram={vram_gb:.1f}GiB | {time.time()-t_ep:.1f}s",
                flush=True,
            )
            if int(cfg.get("convnext_repeats", [1, 1, 1])[2]) > 1 and (
                ep == args.epochs or (score > best_score and args.max_steps == 0)
            ):
                zv2_l, zp2_l, neg2_h2, tot2, cos2_sum = [], [], 0, 0, 0.0
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    for imgs, pos_z, neg_z in val_loader:
                        imgs = imgs.to(device, non_blocking=True)
                        pos_z = F.normalize(pos_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                        neg_z = F.normalize(neg_z.to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-6)
                        zs2, *_ = ema_model.forward_all(
                            imgs, use_sdpa=True, r2=int(cfg["convnext_repeats"][1]), r3=2
                        )
                        zf2 = zs2.float()
                        zv2_l.append(zf2.cpu())
                        zp2_l.append(pos_z.cpu())
                        sp2 = (zf2 * pos_z).sum(dim=-1, keepdim=True)
                        sn2 = torch.einsum("bd,bkd->bk", zf2, neg_z)
                        cos2_sum += float(sp2.sum().item())
                        neg2_h2 += int((sp2 > sn2[:, 0:1]).sum().item())
                        tot2 += imgs.shape[0]
                zv2_a = torch.cat(zv2_l, dim=0)
                zp2_a = torch.cat(zp2_l, dim=0)
                sim2 = zv2_a @ zp2_a.T
                rk2 = (sim2 > (sim2.diag().unsqueeze(1) + 1e-6)).sum(dim=1)
                print(
                    f"  [adaptive r3=2] R@1={float((rk2<1).float().mean())*100:.2f}% "
                    f"R@10={float((rk2<10).float().mean())*100:.2f}% "
                    f"neg2={float(neg2_h2)/float(max(tot2,1))*100:.2f}% "
                    f"cos={cos2_sum/float(max(tot2,1)):.4f}",
                    flush=True,
                )
            if score > best_score and args.max_steps == 0:
                best_score = score
                best_metrics = {
                    "epoch": ep,
                    "ijepa_epochs": s1_epochs,
                    "siglip_epochs": args.epochs,
                    "seed": args.seed,
                    "val_r1": r1,
                    "val_r10": r10,
                    "val_negclip_acc": neg2_acc,
                    "val_negclip_6way": neg6_acc,
                    "val_cos": val_cos,
                    "siglip_temp": t_val,
                    "siglip_bias": b_val,
                    "alpha_gains": ema_model.fusion.alpha_gains(),
                    "param_count": n_params,
                    "fp32_mib": n_params * 4.0 / (1024 ** 2),
                }
                best_p = out_dir / "vision_dual_best.pt"
                atomic_torch_save(
                    {
                        "arch": args.arch,
                        "arch_cfg": arch_cfg_to_meta(cfg),
                        "model_state_dict": ema_model.state_dict(),
                        "metrics": best_metrics,
                    },
                    best_p,
                )
                if mirror_dir is not None:
                    atomic_copy(best_p, mirror_dir / best_p.name)
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if args.template_bpk and args.out_bpk and (out_dir / "vision_dual_best.pt").is_file():
            ckpt_pt = torch.load(out_dir / "vision_dual_best.pt", map_location="cpu", weights_only=False)
            cpu_m = VisionDualTowerEncoder(cfg, HUB_DIM)
            cpu_m.load_state_dict(ckpt_pt["model_state_dict"])
            cpu_m.eval()
            out_bpk = Path(args.out_bpk)
            export_model_to_nrub(cpu_m, Path(args.template_bpk), out_bpk)
            meta = {
                "dim": HUB_DIM,
                "param_count": best_metrics["param_count"],
                "fp32_mib": best_metrics["fp32_mib"],
                "corpus": "permissive",
                "synthetic_distillable_captions": True,
                "ijepa_epochs": best_metrics.get("ijepa_epochs", s1_epochs),
                "siglip_epochs": args.epochs,
                "seed": args.seed,
                "alpha_gains": best_metrics["alpha_gains"],
                "siglip_temp": best_metrics["siglip_temp"],
                "siglip_bias": best_metrics["siglip_bias"],
                "best_val_r1": best_metrics["val_r1"],
                "best_val_r10": best_metrics["val_r10"],
                "best_val_negclip_acc": best_metrics["val_negclip_acc"],
                "best_val_negclip_6way": best_metrics["val_negclip_6way"],
                "best_val_cos": best_metrics["val_cos"],
                "default_input_size": [256, 256],
                "arch_cfg": arch_cfg_to_meta(cfg),
                "rgb_mean": list(RUST_VISION_MEAN),
                "rgb_std": list(RUST_VISION_STD),
            }
            meta_p = out_bpk.with_suffix(".meta.json")
            meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            if mirror_dir is not None:
                atomic_copy(out_bpk, mirror_dir / out_bpk.name)
                atomic_copy(meta_p, mirror_dir / meta_p.name)
            print(f"Exported NRUB v1: {out_bpk} + .meta.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("ijepa", "siglip", "export"), default="ijepa")
    parser.add_argument("--arch", choices=("legacy", "19m", "looped_v2"), default="19m")
    parser.add_argument("--rgb-norm", choices=("auto", "rust", "imagenet"), default="auto")
    parser.add_argument("--lambda-sp-basis", type=float, default=0.0)
    parser.add_argument("--lambda-sp-sem", type=float, default=0.04)
    parser.add_argument("--parity-bpk", default=None)
    parser.add_argument("--vision-manifest", default=None)
    parser.add_argument("--m36d-dir", default=None)
    parser.add_argument("--max-m36d-clips", type=int, default=20000)
    parser.add_argument("--targets-dir", default=None)
    parser.add_argument("--stage1-pt", default=None)
    parser.add_argument("--resume-pt", default=None)
    parser.add_argument("--out-dir", default="/content/out_m142_2b")
    parser.add_argument("--mirror-dir", default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--ijepa-epochs-meta", type=int, default=60)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--drop-path", type=float, default=0.10)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--lambda-hard-neg", type=float, default=0.35)
    parser.add_argument("--lambda-cos", type=float, default=0.25)
    parser.add_argument("--amp", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--convert-pt", default=None)
    parser.add_argument("--template-bpk", default=None)
    parser.add_argument("--out-bpk", default=None)
    parser.add_argument("--verify-export-only", action="store_true")
    args = parser.parse_args()

    if args.parity_bpk:
        cfg = ARCH_CONFIGS[args.arch]
        model = VisionDualTowerEncoder(cfg, HUB_DIM).eval()
        load_model_from_nrub(model, Path(args.parity_bpk))
        img_np = np.zeros((1, 3, 256, 256), dtype=np.float32)
        for c in range(3):
            for y in range(256):
                for x in range(256):
                    img_np[0, c, y, x] = math.sin(y * 0.07 + x * 0.05 + c * 1.1) * 0.5
        img_t = torch.from_numpy(img_np)
        runs = []
        r2_def = int(cfg.get("convnext_repeats", [1, 1, 1])[1])
        with torch.no_grad():
            for r3 in (1, 2, 4):
                zs, *_ = model.forward_all(img_t, use_sdpa=False, r2=r2_def, r3=r3)
                s1, s2, map_sem = model.semantic.forward_pyramid_with_passes(img_t, r2=r2_def, r3=r3)
                _, map_spat, _ = model.spatial.forward_all(img_t, use_sdpa=False)
                s3 = map_sem + map_spat * 0.25
                zv = zs[0].float().numpy()
                runs.append({
                    "r3": r3,
                    "z_shared_0_4": [float(zv[0]), float(zv[1]), float(zv[2]), float(zv[3])],
                    "z_mean": float(zv.mean()),
                    "s1_mean": float(s1.mean()),
                    "s2_mean": float(s2.mean()),
                    "s3_mean": float(s3.mean()),
                    "s3_0_0_0": float(s3[0, 0, 0, 0]),
                })
        print("[template_parity]", json.dumps({"runs": runs}), flush=True)
        return

    if args.stage == "export" or args.verify_export_only:
        if args.verify_export_only:
            cfg = ARCH_CONFIGS[args.arch]
            model = VisionDualTowerEncoder(cfg, HUB_DIM).eval()
            n_params = sum(p.numel() for p in model.parameters())
            print(f"arch={args.arch} params={n_params:,} fp32_mib={n_params*4/1024**2:.2f}")
            with torch.no_grad():
                x = torch.zeros(1, 3, 256, 256)
                z_sdpa, *_ = model.forward_all(x, use_sdpa=True)
                z_exp, *_ = model.forward_all(x, use_sdpa=False)
                diff = float((z_sdpa - z_exp).abs().max().item())
                print(f"SDPA vs explicit softmax max abs diff: {diff:.3e}")
            return
        if not (args.convert_pt and args.template_bpk and args.out_bpk):
            raise SystemExit("--stage export requires --convert-pt, --template-bpk, --out-bpk")
        pt = torch.load(args.convert_pt, map_location="cpu", weights_only=False)
        cfg = arch_cfg_from_meta(pt) if "arch_cfg" in pt else ARCH_CONFIGS[args.arch]
        model = VisionDualTowerEncoder(cfg, HUB_DIM).eval()
        model.load_state_dict(pt["model_state_dict"])
        n_params = sum(p.numel() for p in model.parameters())
        out_bpk = Path(args.out_bpk)
        export_model_to_nrub(model, Path(args.template_bpk), out_bpk)
        m = pt.get("metrics") or {}
        meta = {
            "dim": HUB_DIM,
            "param_count": int(m.get("param_count", n_params)),
            "fp32_mib": float(m.get("fp32_mib", n_params * 4.0 / (1024 ** 2))),
            "corpus": "permissive",
            "synthetic_distillable_captions": True,
            "ijepa_epochs": int(m.get("ijepa_epochs", args.ijepa_epochs_meta)),
            "siglip_epochs": int(m.get("siglip_epochs", args.epochs)),
            "seed": int(m.get("seed", args.seed)),
            "alpha_gains": m.get("alpha_gains", model.fusion.alpha_gains()),
            "siglip_temp": float(m.get("siglip_temp", 10.0)),
            "siglip_bias": float(m.get("siglip_bias", -10.0)),
            "best_val_r1": float(m.get("val_r1", 0.0)),
            "best_val_r10": float(m.get("val_r10", 0.0)),
            "best_val_negclip_acc": float(m.get("val_negclip_acc", 0.0)),
            "default_input_size": [256, 256],
            "arch_cfg": arch_cfg_to_meta(cfg),
        }
        out_bpk.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Exported {out_bpk} + .meta.json (params={n_params:,})")
        return

    if args.stage == "ijepa":
        train_stage1_ijepa(args)
    else:
        train_stage2_siglip(args)


if __name__ == "__main__":
    main()
