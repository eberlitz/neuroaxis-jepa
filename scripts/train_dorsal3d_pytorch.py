#!/usr/bin/env python3
"""PyTorch CUDA BF16 trainer for Neuroaxis `Dorsal3dPhysicsWorldModel` (M139-1 / M136b).

Why this script exists:
  - Both ROCm/HIP (`cubecl-hip` on Strix Halo gfx1151) and Colab CUDA (`cubecl-cuda` on A100 sm_80)
    hang in runtime JIT kernel compilation on backward autodiff for Conv2d/GroupNorm.
  - PyTorch CUDA BF16 runs forward+backward cleanly at high throughput on A100/T4/L4 and exports
    exact `NRUB` v1 `.bpk` weights bit-compatible with Rust Burn (`dorsal_3d_physics_512d.bpk`).

Usage on Colab A100:
  python3 scripts/train_dorsal3d_pytorch.py \
    --vis-ckpt /content/neuroaxis/data/checkpoints/vision_dual_tower_512d.bpk \
    --dorsal-ckpt /content/neuroaxis/data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk \
    --train-dir /content/shards/train \
    --out-ckpt /content/out/dorsal_3d_physics_512d.bpk \
    --epochs 5 --batch-size 48 --lr 3e-4 --amp bf16
"""

from __future__ import annotations

import argparse
import io
import math
import os
import random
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
except ImportError:  # Allows stdlib/numpy NRUB inspection & py_compile without torch installed.
    torch = None
    nn = None
    F = None
    DataLoader = object
    Dataset = object

# ---------------------------------------------------------------------------
# Constants mirroring `physics_slots.rs`, `vision_dual_tower.rs`, `dorsal_3d.rs`
# ---------------------------------------------------------------------------
GRID_H = 16
GRID_W = 16
NUM_PATCHES = GRID_H * GRID_W  # 256
PATCH_DIM = 320
NUM_SLOTS = 16
FG_SLOTS = 6
SLOT_DIM = 256
DEC_DIM = 256
COORD_DIM = 12
WINDOW_FRAMES = 8
SEQ_LEN = 12
NUM_BLOCKS = 3  # Dorsal3dPhysicsWorldModel uses NUM_BLOCKS + 2 = 5 blocks
NUM_HEADS = 8
HEAD_DIM = SLOT_DIM // NUM_HEADS  # 32
FF_DIM = 512
SLOT_ITERS = 3

DEPTH_HW = 64
DEPTH_STATE_CH = 128
POSE_DIM = 7

# Frozen I-JEPA spatial tower constants
IJEPA_D_MODEL = 256
IJEPA_N_HEADS = 8
IJEPA_N_LAYERS = 4
IJEPA_D_FF = 1024

M36D_FLAG_HAS_DEPTH_GT = 1 << 0
M36D_FLAG_HAS_POSE_GT = 1 << 1
M36D_FLAG_SYNTH_DISTILLABLE_DEPTH = 1 << 2


def groups_for(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


# ---------------------------------------------------------------------------
# Minimal CBOR decoder for `NRUB` v1 `.bpk` files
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
        self.data_start = 10 + meta_len
        self.header = raw[: self.data_start]
        self.payload = bytearray(raw[self.data_start :])
        meta, _ = read_cbor(raw[10 : self.data_start])
        self.tensors: Dict[str, dict] = meta["tensors"]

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
# `.m36d` v1 shard reader (mirrors `m36d_io.rs`)
# ---------------------------------------------------------------------------
def load_m36d_clip(path: str | Path, seq_len: int = SEQ_LEN) -> Optional[dict]:
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if len(raw) < 32 or raw[:4] != b"M36D":
        return None
    ver, flags, num_frames, hw, depth_hw, _source_kind = struct.unpack_from("<HHHHHH", raw, 4)
    if ver != 1 or num_frames < seq_len:
        return None
    has_depth = bool(flags & M36D_FLAG_HAS_DEPTH_GT)
    has_pose = bool(flags & M36D_FLAG_HAS_POSE_GT)
    is_metric = has_depth and not bool(flags & M36D_FLAG_SYNTH_DISTILLABLE_DEPTH)
    pos = 32
    frames_rgb = []
    depths = [] if has_depth else None
    c2ws = [] if has_pose else None
    for _ in range(num_frames):
        if pos + 4 > len(raw):
            return None
        jlen = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if pos + jlen > len(raw):
            return None
        jpg = raw[pos : pos + jlen]
        pos += jlen
        img = Image.open(io.BytesIO(jpg)).convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # Standard ImageNet normalization matching `rgb_u8_to_chw_norm`
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        frames_rgb.append(arr.transpose(2, 0, 1))
        if has_depth:
            nbytes = depth_hw * depth_hw * 2
            if pos + nbytes > len(raw):
                return None
            d = np.frombuffer(raw, dtype="<f2", count=depth_hw * depth_hw, offset=pos).astype(
                np.float32
            )
            pos += nbytes
            depths.append(d.reshape(1, depth_hw, depth_hw))
        if has_pose:
            nbytes = 13 * 4
            if pos + nbytes > len(raw):
                return None
            p = np.frombuffer(raw, dtype="<f4", count=13, offset=pos).copy()
            pos += nbytes
            c2ws.append(p)
    start = random.randint(0, num_frames - seq_len) if num_frames > seq_len else 0
    out = {
        "rgb": np.stack(frames_rgb[start : start + seq_len], axis=0),  # [T, 3, 256, 256]
        "has_depth": has_depth,
        "has_pose": has_pose,
        "is_metric": is_metric,
    }
    if has_depth and depths is not None:
        d_stack = np.stack(depths[start : start + seq_len], axis=0)
        if depth_hw != DEPTH_HW:
            d_t = torch.from_numpy(d_stack)
            d_t = F.interpolate(d_t, size=(DEPTH_HW, DEPTH_HW), mode="bilinear", align_corners=False)
            d_stack = d_t.numpy()
        out["depth"] = d_stack
    else:
        out["depth"] = np.zeros((seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32)
    if has_pose and c2ws is not None:
        out["c2w"] = np.stack(c2ws[start : start + seq_len], axis=0)
    else:
        out["c2w"] = np.zeros((seq_len, 13), dtype=np.float32)
    return out


def c2w_to_mat(p13: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """`m36d_io.rs`: p13 = [R_c2w_row_major (9), pos_c2w (3), focal_norm (1)]."""
    R = p13[0:9].astype(np.float64).reshape(3, 3)
    t = p13[9:12].astype(np.float64)
    focal = float(np.clip(p13[12], 0.35, 2.5))
    return R, t, focal


def rot_to_axis_angle(R: np.ndarray) -> np.ndarray:
    cos_t = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_t)
    if theta < 1e-5:
        return np.array(
            [
                0.5 * (R[2, 1] - R[1, 2]),
                0.5 * (R[0, 2] - R[2, 0]),
                0.5 * (R[1, 0] - R[0, 1]),
            ],
            dtype=np.float32,
        )
    s = theta / (2.0 * max(math.sin(theta), 1e-6))
    return np.array(
        [
            s * (R[2, 1] - R[1, 2]),
            s * (R[0, 2] - R[2, 0]),
            s * (R[1, 0] - R[0, 1]),
        ],
        dtype=np.float32,
    )


def relative_pose_t2s(c2w_prev: np.ndarray, c2w_cur: np.ndarray) -> Optional[np.ndarray]:
    if not (np.all(np.isfinite(c2w_prev)) and np.all(np.isfinite(c2w_cur))):
        return None
    rp, tp, _ = c2w_to_mat(c2w_prev)
    rc, tc, fc = c2w_to_mat(c2w_cur)
    r_rel = rp.T @ rc
    t_rel = rp.T @ (tc - tp)
    aa = rot_to_axis_angle(r_rel)
    out = np.concatenate(
        [
            np.clip(t_rel, -2.0, 2.0).astype(np.float32),
            np.clip(aa, -1.5, 1.5).astype(np.float32),
            np.array([fc], dtype=np.float32),
        ]
    )
    if not np.all(np.isfinite(out)):
        return None
    return out


class M36dDataset(Dataset):
    def __init__(self, root: str | Path, seq_len: int = SEQ_LEN, photoreal_only: bool = False):
        all_files = sorted(str(p) for p in Path(root).rglob("*.m36d"))
        if photoreal_only:
            # Exclude flat-shaded primitive synthetic sources (`mujoco`, `pinhole3d`).
            keep_prefixes = ("movi_", "clevrer_", "tartanair_", "pointodyssey_")
            all_files = [f for f in all_files if Path(f).name.startswith(keep_prefixes)]
        self.files = all_files
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        for attempt in range(4):
            item = load_m36d_clip(self.files[(idx + attempt) % len(self.files)], self.seq_len)
            if item is not None:
                return item
        return {
            "rgb": np.zeros((self.seq_len, 3, 256, 256), dtype=np.float32),
            "depth": np.zeros((self.seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32),
            "c2w": np.zeros((self.seq_len, 13), dtype=np.float32),
            "has_depth": False,
            "has_pose": False,
            "is_metric": False,
        }


# ---------------------------------------------------------------------------
# Weight loading helpers (Burn Linear [in, out] -> PyTorch Linear [out, in])
# ---------------------------------------------------------------------------
if torch is not None:

    def load_linear(mod: nn.Linear, ckpt: NrubCheckpoint, prefix: str) -> None:
        w = ckpt.get_numpy(f"{prefix}.weight")
        mod.weight.data.copy_(torch.from_numpy(w.T))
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

    # -----------------------------------------------------------------------
    # Frozen VisionDualTowerEncoder (`forward_dorsal_pyramid`)
    # -----------------------------------------------------------------------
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
        def __init__(self, channels: int, expand: int = 3):
            super().__init__()
            mid = channels * expand
            self.dw_conv = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
            self.gn = nn.GroupNorm(groups_for(channels), channels)
            self.pw_expand = nn.Conv2d(channels, mid, 1)
            self.pw_proj = nn.Conv2d(mid, channels, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.gn(self.dw_conv(x))
            h = F.gelu(self.pw_expand(h))
            return x + self.pw_proj(h)

    class ConvNeXtPicoTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem_conv = nn.Conv2d(3, 64, 4, stride=4)
            self.stem_gn = nn.GroupNorm(groups_for(64), 64)
            self.s1_down = nn.Conv2d(64, 96, 1)
            self.s1_gn = nn.GroupNorm(groups_for(96), 96)
            self.s1_blocks = nn.ModuleList([ConvNeXtBlock(96, 3) for _ in range(2)])
            self.s2_down = nn.Conv2d(96, 192, 2, stride=2)
            self.s2_gn = nn.GroupNorm(groups_for(192), 192)
            self.s2_blocks = nn.ModuleList([ConvNeXtBlock(192, 3) for _ in range(3)])
            self.s3_down = nn.Conv2d(192, PATCH_DIM, 2, stride=2)
            self.s3_gn = nn.GroupNorm(groups_for(PATCH_DIM), PATCH_DIM)
            self.s3_blocks = nn.ModuleList([ConvNeXtBlock(PATCH_DIM, 3) for _ in range(4)])
            self.se3 = DualSeBlock(PATCH_DIM)

        def forward_pyramid(self, images: torch.Tensor):
            x = F.gelu(self.stem_gn(self.stem_conv(images)))
            x = self.s1_gn(self.s1_down(x))
            for blk in self.s1_blocks:
                x = blk(x)
            s1 = x
            x = self.s2_gn(self.s2_down(x))
            for blk in self.s2_blocks:
                x = blk(x)
            s2 = x
            x = self.s3_gn(self.s3_down(x))
            for blk in self.s3_blocks:
                x = blk(x)
            return s1, s2, self.se3(x)

    def build_2d_rope(gh: int, gw: int, head_dim: int, device: torch.device):
        coords = []
        for r in range(gh):
            y = (r / max(gh - 1, 1)) * 2.0 - 1.0 if gh > 1 else 0.0
            for c in range(gw):
                x = (c / max(gw - 1, 1)) * 2.0 - 1.0 if gw > 1 else 0.0
                coords.append((x, y))
        half = head_dim // 2
        q_pairs = half // 2
        freqs = [10000.0 ** (-2.0 * i / half) for i in range(q_pairs)]
        cos_l, sin_l = [], []
        for x, y in coords:
            angs = [x * math.pi * f for f in freqs] + [y * math.pi * f for f in freqs]
            full_c = [math.cos(a) for a in angs for _ in (0, 1)]
            full_s = [math.sin(a) for a in angs for _ in (0, 1)]
            cos_l.append(full_c)
            sin_l.append(full_s)
        cos = torch.tensor(cos_l, dtype=torch.float32, device=device).view(1, 1, gh * gw, head_dim)
        sin = torch.tensor(sin_l, dtype=torch.float32, device=device).view(1, 1, gh * gw, head_dim)
        return cos, sin

    def apply_2d_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        even = t[..., 0::2]
        odd = t[..., 1::2]
        rot = torch.stack([-odd, even], dim=-1).reshape_as(t)
        return t * cos + rot * sin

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
            q = apply_2d_rope(
                qkv[..., :d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2), cos, sin
            )
            k = apply_2d_rope(
                qkv[..., d : 2 * d].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2),
                cos,
                sin,
            )
            v = qkv[..., 2 * d :].view(b, seq, self.n_heads, self.head_dim).transpose(1, 2)
            attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
            ctx = (attn @ v).transpose(1, 2).reshape(b, seq, d)
            x = x + self.out_proj(ctx)
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class FrozenVisionPyramid(nn.Module):
        def __init__(self):
            super().__init__()
            self.semantic = ConvNeXtPicoTower()
            self.patch_embed = nn.Conv2d(3, IJEPA_D_MODEL, 16, stride=16)
            self.blocks = nn.ModuleList(
                [DualVitBlock(IJEPA_D_MODEL, IJEPA_N_HEADS, IJEPA_D_FF) for _ in range(IJEPA_N_LAYERS)]
            )
            self.ln_final = nn.LayerNorm(IJEPA_D_MODEL)
            self.spatial_proj = nn.Linear(IJEPA_D_MODEL, PATCH_DIM)
            self._rope_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        def load_nrub(self, path: str | Path) -> None:
            ck = NrubCheckpoint(path)
            s = self.semantic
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
            load_linear(s.se3.fc1, ck, "semantic.se3.fc1")
            load_linear(s.se3.fc2, ck, "semantic.se3.fc2")
            load_conv2d(self.patch_embed, ck, "spatial.patch_embed")
            for i, blk in enumerate(self.blocks):
                p = f"spatial.blocks.{i}"
                load_norm(blk.ln1, ck, f"{p}.ln1")
                load_linear(blk.qkv, ck, f"{p}.qkv")
                load_linear(blk.out_proj, ck, f"{p}.out_proj")
                load_norm(blk.ln2, ck, f"{p}.ln2")
                load_linear(blk.fc1, ck, f"{p}.fc1")
                load_linear(blk.fc2, ck, f"{p}.fc2")
            load_norm(self.ln_final, ck, "spatial.ln_final")
            load_linear(self.spatial_proj, ck, "spatial.spatial_proj")

        @torch.no_grad()
        def forward_dorsal_pyramid(self, images: torch.Tensor):
            s1, s2, map_sem = self.semantic.forward_pyramid(images)
            feat = self.patch_embed(images)
            b, _, gh, gw = feat.shape
            x = feat.view(b, IJEPA_D_MODEL, gh * gw).transpose(1, 2)
            key = (gh, gw, str(images.device))
            if key not in self._rope_cache:
                self._rope_cache[key] = build_2d_rope(
                    gh, gw, IJEPA_D_MODEL // IJEPA_N_HEADS, images.device
                )
            cos, sin = self._rope_cache[key]
            for blk in self.blocks:
                x = blk(x, cos, sin)
            x = self.ln_final(x)
            map_spat = self.spatial_proj(x).transpose(1, 2).view(b, PATCH_DIM, gh, gw)
            return s1, s2, map_sem + map_spat * 0.25

    # -----------------------------------------------------------------------
    # Pure 3D Geometry helpers mirroring `dorsal_3d.rs`
    # -----------------------------------------------------------------------
    def rodrigues_so3(omega: torch.Tensor) -> torch.Tensor:
        b = omega.shape[0]
        theta_sq = (omega * omega).sum(dim=1, keepdim=True)
        theta = torch.sqrt(theta_sq + 1e-8)
        k = omega / theta
        kx, ky, kz = k[:, 0:1], k[:, 1:2], k[:, 2:3]
        z = torch.zeros_like(kx)
        skew = torch.stack(
            [
                torch.cat([z, -kz, ky], dim=1),
                torch.cat([kz, z, -kx], dim=1),
                torch.cat([-ky, kx, z], dim=1),
            ],
            dim=1,
        )
        eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0).expand(b, -1, -1)
        return (
            eye
            + skew * torch.sin(theta).unsqueeze(-1)
            + (skew @ skew) * (1.0 - torch.cos(theta)).unsqueeze(-1)
        )

    def sample_scalar_map_bilinear(map_t: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
        b, _, h, w = map_t.shape
        hf, wf = float(h), float(w)
        in_u = (u >= 0.0).float() * (u <= wf - 1.0).float()
        in_v = (v >= 0.0).float() * (v <= hf - 1.0).float()
        in_fr = in_u * in_v
        gx = (u / max(wf - 1.0, 1.0)) * 2.0 - 1.0
        gy = (v / max(hf - 1.0, 1.0)) * 2.0 - 1.0
        grid = torch.cat([gx, gy], dim=-1).unsqueeze(2)  # [B, K, 1, 2]
        samp = F.grid_sample(map_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return samp.squeeze(1), in_fr  # [B, K, 1], [B, K, 1]

    def pinhole_warp_3d(
        src_map: torch.Tensor,
        tgt_inv_depth: torch.Tensor,
        rot_t2s: torch.Tensor,
        trans_t2s: torch.Tensor,
        focal_norm: torch.Tensor,
    ):
        b, c, h, w = src_map.shape
        dev = src_map.device
        hf, wf = float(h), float(w)
        cx, cy = (wf - 1.0) * 0.5, (hf - 1.0) * 0.5
        ys = torch.arange(h, device=dev, dtype=src_map.dtype) - cy
        xs = torch.arange(w, device=dev, dtype=src_map.dtype) - cx
        dy, dx = torch.meshgrid(ys, xs, indexing="ij")
        f_px = focal_norm.clamp(0.35, 3.0).view(b, 1, 1, 1) * hf
        rx = dx.view(1, 1, h, w) / f_px
        ry = dy.view(1, 1, h, w) / f_px
        z_tgt = tgt_inv_depth.clamp_min(1e-3).reciprocal()
        p_tgt = torch.cat(
            [(rx * z_tgt).flatten(2), (ry * z_tgt).flatten(2), z_tgt.flatten(2)], dim=1
        )
        p_src = rot_t2s @ p_tgt + trans_t2s.view(b, 3, 1)
        xs_p = p_src[:, 0:1].view(b, 1, h, w)
        ys_p = p_src[:, 1:2].view(b, 1, h, w)
        zs_p = p_src[:, 2:3].view(b, 1, h, w)
        z_safe = zs_p.clamp_min(1e-4)
        u = xs_p / z_safe * f_px + cx
        v = ys_p / z_safe * f_px + cy
        valid = (zs_p > 0.05).float() * ((u >= 0.0).float() * (u <= wf - 1.0).float()) * (
            (v >= 0.0).float() * (v <= hf - 1.0).float()
        )
        gx = (u / max(wf - 1.0, 1.0)) * 2.0 - 1.0
        gy = (v / max(hf - 1.0, 1.0)) * 2.0 - 1.0
        grid = torch.stack([gx.squeeze(1), gy.squeeze(1)], dim=-1)
        warped = F.grid_sample(
            src_map, grid, mode="bilinear", padding_mode="border", align_corners=True
        ) * valid
        return warped, valid, zs_p

    def pool_inv_depth_64_to_16(d64: torch.Tensor, s64: torch.Tensor):
        w = s64.clamp(0.05, 1.0)
        num = F.avg_pool2d(d64 * w, 4, stride=4)
        den = F.avg_pool2d(w, 4, stride=4).clamp_min(1e-4)
        return num / den, F.avg_pool2d(w, 4, stride=4)

    # -----------------------------------------------------------------------
    # Trainable Dorsal3dPhysicsWorldModel (300 tensors, 8,532,636 params)
    # -----------------------------------------------------------------------
    class DorsalDepthHead(nn.Module):
        def __init__(self):
            super().__init__()
            st = DEPTH_STATE_CH
            self.s1_proj = nn.Conv2d(96, 64, 1)
            self.s1_gn = nn.GroupNorm(groups_for(64), 64)
            self.s2_proj = nn.Conv2d(192, 96, 1)
            self.s2_gn = nn.GroupNorm(groups_for(96), 96)
            self.s3_proj = nn.Conv2d(PATCH_DIM, st, 1)
            self.s3_gn = nn.GroupNorm(groups_for(st), st)
            self.s3_dil1 = nn.Conv2d(st, st, 3, padding=1)
            self.s3_dil1_gn = nn.GroupNorm(groups_for(st), st)
            self.s3_dil2 = nn.Conv2d(st, st, 3, padding=2, dilation=2)
            self.s3_dil2_gn = nn.GroupNorm(groups_for(st), st)
            self.gru_gate = nn.Conv2d(st * 2, st, 1)
            self.gru_cand = nn.Conv2d(st * 2, st, 1)
            self.up32_conv = nn.Conv2d(st + 96, 96, 3, padding=1)
            self.up32_gn = nn.GroupNorm(groups_for(96), 96)
            self.up32_ref = nn.Conv2d(96, 96, 3, padding=1)
            self.up32_ref_gn = nn.GroupNorm(groups_for(96), 96)
            self.up64_conv = nn.Conv2d(96 + 64, 64, 3, padding=1)
            self.up64_gn = nn.GroupNorm(groups_for(64), 64)
            self.up64_ref = nn.Conv2d(64, 64, 3, padding=1)
            self.up64_ref_gn = nn.GroupNorm(groups_for(64), 64)
            self.out_head = nn.Conv2d(64, 2, 1)

        def forward(self, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, prev_h: Optional[torch.Tensor]):
            b = s3.shape[0]
            p1 = F.gelu(self.s1_gn(self.s1_proj(s1)))
            p2 = F.gelu(self.s2_gn(self.s2_proj(s2)))
            p3 = F.gelu(self.s3_gn(self.s3_proj(s3)))
            d1 = F.gelu(self.s3_dil1_gn(self.s3_dil1(p3))) + p3
            d2 = F.gelu(self.s3_dil2_gn(self.s3_dil2(d1))) + d1
            hp = prev_h if prev_h is not None else torch.zeros(b, DEPTH_STATE_CH, GRID_H, GRID_W, device=s3.device, dtype=s3.dtype)
            ch = torch.cat([d2, hp], dim=1)
            z = torch.sigmoid(self.gru_gate(ch))
            cand = torch.tanh(self.gru_cand(ch))
            hn = hp * (1.0 - z) + cand * z
            u32 = F.interpolate(hn, size=(32, 32), mode="bilinear", align_corners=True)
            u32 = F.gelu(self.up32_gn(self.up32_conv(torch.cat([u32, p2], dim=1))))
            u32 = F.gelu(self.up32_ref_gn(self.up32_ref(u32))) + u32
            u64 = F.interpolate(u32, size=(DEPTH_HW, DEPTH_HW), mode="bilinear", align_corners=True)
            u64 = F.gelu(self.up64_gn(self.up64_conv(torch.cat([u64, p1], dim=1))))
            u64 = F.gelu(self.up64_ref_gn(self.up64_ref(u64))) + u64
            raw = self.out_head(u64)
            d64 = F.softplus(raw[:, 0:1]) + 1e-3
            s64 = torch.sigmoid(raw[:, 1:2]).clamp(0.05, 1.0)
            d16, s16 = pool_inv_depth_64_to_16(d64, s64)
            return d64, s64, d16, s16, hn

    class DorsalPose6DHead(nn.Module):
        def __init__(self):
            super().__init__()
            in_ch = PATCH_DIM * 3 + 98
            self.s1_diff_conv = nn.Conv2d(96, 48, 4, stride=4)
            self.s1_diff_gn = nn.GroupNorm(groups_for(48), 48)
            self.s2_diff_conv = nn.Conv2d(192, 48, 2, stride=2)
            self.s2_diff_gn = nn.GroupNorm(groups_for(48), 48)
            self.in_proj = nn.Conv2d(in_ch, 128, 1)
            self.in_gn = nn.GroupNorm(groups_for(128), 128)
            self.down1 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.down1_gn = nn.GroupNorm(groups_for(128), 128)
            self.down2 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.down2_gn = nn.GroupNorm(groups_for(128), 128)
            self.fc1 = nn.Linear(128 * 4 * 4, 256)
            self.fc_out = nn.Linear(256, POSE_DIM)

        def forward(self, prev_tap, cur_tap, use_highres: bool = True):
            s1_p, s2_p, f_p = prev_tap
            s1_c, s2_c, f_c = cur_tap
            b, _, h, w = f_c.shape
            if use_highres:
                d1 = F.gelu(self.s1_diff_gn(self.s1_diff_conv(s1_c - s1_p)))
                d2 = F.gelu(self.s2_diff_gn(self.s2_diff_conv(s2_c - s2_p)))
            else:
                d1 = torch.zeros(b, 48, h, w, device=f_c.device, dtype=f_c.dtype)
                d2 = torch.zeros(b, 48, h, w, device=f_c.device, dtype=f_c.dtype)
            vs = torch.linspace(-1.0, 1.0, h, device=f_c.device, dtype=f_c.dtype)
            us = torch.linspace(-1.0, 1.0, w, device=f_c.device, dtype=f_c.dtype)
            vv, uu = torch.meshgrid(vs, us, indexing="ij")
            uv = torch.stack([uu, vv], dim=0).unsqueeze(0).expand(b, -1, -1, -1)
            x = torch.cat([f_p, f_c, f_c - f_p, d1, d2, uv], dim=1)
            h0 = F.gelu(self.in_gn(self.in_proj(x)))
            h1 = F.gelu(self.down1_gn(self.down1(h0)))
            h2 = F.gelu(self.down2_gn(self.down2(h1)))
            raw = self.fc_out(F.gelu(self.fc1(h2.flatten(1))))
            return torch.cat(
                [torch.tanh(raw[:, 0:3]) * 1.5, torch.tanh(raw[:, 3:6]) * 0.8, torch.sigmoid(raw[:, 6:7]) * 1.5 + 0.5],
                dim=1,
            )

    class DorsalSlotEncoder3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj1 = nn.Linear(PATCH_DIM + 16, SLOT_DIM)
            self.in_norm1 = nn.LayerNorm(SLOT_DIM)
            self.in_proj2 = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.in_norm2 = nn.LayerNorm(SLOT_DIM)
            self.slot_init = nn.Parameter(torch.zeros(1, NUM_SLOTS, SLOT_DIM))
            self.carry_proj = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.slot_norm = nn.LayerNorm(SLOT_DIM)
            self.q_proj = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.k_proj = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.v_proj = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.upd_gate = nn.Linear(SLOT_DIM * 2, SLOT_DIM)
            self.upd_fc1 = nn.Linear(SLOT_DIM * 2, FF_DIM)
            self.upd_fc2 = nn.Linear(FF_DIM, SLOT_DIM)
            self.pos_queries = nn.Parameter(torch.zeros(1, NUM_PATCHES, DEC_DIM))

        def bind_3d_slots(self, patches_t, d16_tok, s16_tok, prior_slots, focal_norm, c12):
            b = patches_t.shape[0]
            dev = patches_t.device
            f_px = focal_norm.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
            cx, cy = (GRID_W - 1.0) * 0.5, (GRID_H - 1.0) * 0.5
            ys = torch.arange(GRID_H, device=dev, dtype=patches_t.dtype) - cy
            xs = torch.arange(GRID_W, device=dev, dtype=patches_t.dtype) - cx
            dy, dx = torch.meshgrid(ys, xs, indexing="ij")
            rx = dx.reshape(1, NUM_PATCHES, 1) / f_px
            ry = dy.reshape(1, NUM_PATCHES, 1) / f_px
            inp = torch.cat(
                [patches_t, d16_tok.clamp_min(1e-3).log(), s16_tok, rx, ry, c12.expand(b, -1, -1)],
                dim=2,
            )
            h1 = F.gelu(self.in_norm1(self.in_proj1(inp)))
            h2 = self.in_norm2(self.in_proj2(h1))
            kf, vf = self.k_proj(h2), self.v_proj(h2)
            slots = (
                self.slot_norm(self.carry_proj(prior_slots))
                if prior_slots is not None
                else self.slot_init.expand(b, -1, -1)
            )
            scale = SLOT_DIM ** -0.5
            last_masks = None
            for _ in range(SLOT_ITERS):
                q = self.q_proj(self.slot_norm(slots))
                attn = F.softmax((q @ kf.transpose(1, 2)) * scale, dim=1)
                w_norm = attn / (attn.sum(dim=2, keepdim=True) + 1e-5)
                upd = w_norm @ vf
                cat = torch.cat([upd, slots], dim=2)
                g = torch.sigmoid(self.upd_gate(cat))
                cand = F.gelu(self.upd_fc2(F.gelu(self.upd_fc1(cat))))
                slots = self.slot_norm(slots * (1.0 - g) + cand * g)
                last_masks = attn
            w_pool = last_masks / (last_masks.sum(dim=2, keepdim=True) + 1e-5)
            z_map = d16_tok.clamp(0.04, 20.0).reciprocal()
            obs_xyz = torch.cat([w_pool @ (rx * z_map), w_pool @ (ry * z_map), w_pool @ z_map], dim=2)
            return slots, obs_xyz, last_masks

    class SlotPhysicsBlock(nn.Module):
        def __init__(self):
            super().__init__()
            d = SLOT_DIM
            self.norm_s = nn.LayerNorm(d)
            self.s_q = nn.Linear(d, d)
            self.s_k = nn.Linear(d, d)
            self.s_v = nn.Linear(d, d)
            self.s_o = nn.Linear(d, d)
            self.norm_t = nn.LayerNorm(d)
            self.t_q = nn.Linear(d, d)
            self.t_k = nn.Linear(d, d)
            self.t_v = nn.Linear(d, d)
            self.t_o = nn.Linear(d, d)
            self.norm_f = nn.LayerNorm(d)
            self.f1 = nn.Linear(d, FF_DIM)
            self.f2 = nn.Linear(FF_DIM, d)

        def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
            b, w, k, d = x.shape
            scale = HEAD_DIM ** -0.5
            xs = self.norm_s(x).reshape(b * w, k, d)
            sq = self.s_q(xs).view(b * w, k, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            sk = self.s_k(xs).view(b * w, k, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            sv = self.s_v(xs).view(b * w, k, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            sa = F.softmax((sq @ sk.transpose(2, 3)) * scale, dim=-1)
            x = x + self.s_o((sa @ sv).transpose(1, 2).reshape(b * w, k, d)).view(b, w, k, d)

            xt = self.norm_t(x).transpose(1, 2).reshape(b * k, w, d)
            tq = self.t_q(xt).view(b * k, w, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            tk = self.t_k(xt).view(b * k, w, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            tv = self.t_v(xt).view(b * k, w, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            ta = F.softmax((tq @ tk.transpose(2, 3)) * scale + causal_mask, dim=-1)
            x = x + self.t_o((ta @ tv).transpose(1, 2).reshape(b * k, w, d)).view(b, k, w, d).transpose(1, 2)
            return x + self.f2(F.gelu(self.f1(self.norm_f(x))))

    class DecoderCrossAttnLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_q = nn.LayerNorm(DEC_DIM)
            self.norm_kv = nn.LayerNorm(SLOT_DIM)
            self.q_proj = nn.Linear(DEC_DIM, DEC_DIM)
            self.k_proj = nn.Linear(SLOT_DIM, DEC_DIM)
            self.v_proj = nn.Linear(SLOT_DIM, DEC_DIM)
            self.out_proj = nn.Linear(DEC_DIM, DEC_DIM)
            self.norm_nbr = nn.LayerNorm(DEC_DIM)
            self.nbr_mix = nn.Linear(DEC_DIM, DEC_DIM)
            self.norm_ff = nn.LayerNorm(DEC_DIM)
            self.ff1 = nn.Linear(DEC_DIM, FF_DIM)
            self.ff2 = nn.Linear(FF_DIM, DEC_DIM)

        def forward(self, h: torch.Tensor, slot_tokens: torch.Tensor, adj_nbr: torch.Tensor):
            b, n, d = h.shape
            k = slot_tokens.shape[1]
            qn = self.norm_q(h)
            kvn = self.norm_kv(slot_tokens)
            q = self.q_proj(qn).view(b, n, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            kk = self.k_proj(kvn).view(b, k, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            v = self.v_proj(kvn).view(b, k, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            attn = F.softmax((q @ kk.transpose(2, 3)) * (HEAD_DIM ** -0.5), dim=-1)
            mean_masks = attn.mean(dim=1).transpose(1, 2)  # [B, K, N]
            h = h + self.out_proj((attn @ v).transpose(1, 2).reshape(b, n, d))
            h = h + self.nbr_mix(adj_nbr.expand(b, -1, -1) @ self.norm_nbr(h))
            h = h + self.ff2(F.gelu(self.ff1(self.norm_ff(h))))
            return h, mean_masks

    class SpatialPatchDynamics3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(PATCH_DIM * 3 + 14, DEC_DIM)
            self.in_norm = nn.LayerNorm(DEC_DIM)
            self.slot_cond_proj = nn.Linear(SLOT_DIM + 5, SLOT_DIM)
            self.layer1 = DecoderCrossAttnLayer()
            self.layer2 = DecoderCrossAttnLayer()
            self.out_norm = nn.LayerNorm(DEC_DIM)
            self.fine_head = nn.Linear(DEC_DIM, PATCH_DIM)
            self.gate_head = nn.Linear(DEC_DIM, 1)

        def forward(self, f0, f1, f2, d16_tok, s16_tok, ns, nxyz, nrad, npres, slot_app, pos_q, c12, adj_nbr):
            b = f0.shape[0]
            x = torch.cat(
                [f0, f0 - f1, f1 - f2, d16_tok.clamp_min(1e-3).log(), s16_tok, c12.expand(b, -1, -1)],
                dim=2,
            )
            h0 = self.in_norm(F.gelu(self.in_proj(x))) + pos_q * 0.1
            st = self.slot_cond_proj(torch.cat([ns, nxyz, nrad, npres], dim=2))
            h1, _ = self.layer1(h0, st, adj_nbr)
            h2, masks = self.layer2(h1, st, adj_nbr)
            ho = self.out_norm(h2)
            readout = masks.transpose(1, 2) @ slot_app
            fine = torch.tanh(self.fine_head(ho)) * 1.25
            fg_gate = torch.sigmoid(self.gate_head(ho) - 1.5)
            return f0 * (1.0 - fg_gate) + (readout + fine) * fg_gate

    class Dorsal3dPhysicsWorldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.depth_head = DorsalDepthHead()
            self.pose_head = DorsalPose6DHead()
            self.slot_encoder = DorsalSlotEncoder3D()
            self.pose_proj = nn.Linear(POSE_DIM, SLOT_DIM)
            self.xyz_vel_proj = nn.Linear(6, SLOT_DIM)
            self.depth_contact_proj = nn.Linear(4, SLOT_DIM)
            self.temporal_pos = nn.Linear(WINDOW_FRAMES, SLOT_DIM)
            self.blocks = nn.ModuleList([SlotPhysicsBlock() for _ in range(NUM_BLOCKS + 2)])
            self.final_norm = nn.LayerNorm(SLOT_DIM)
            self.slot_delta_head = nn.Linear(SLOT_DIM, SLOT_DIM)
            self.xyz_delta_head = nn.Linear(SLOT_DIM, 3)
            self.radius_head = nn.Linear(SLOT_DIM, 1)
            self.pres_pred_head = nn.Linear(SLOT_DIM, 1)
            self.vis_gate_head = nn.Linear(SLOT_DIM * 2 + 7, 1)
            self.presence_head = nn.Linear(SLOT_DIM + 4, 1)
            self.patch_dynamics = SpatialPatchDynamics3D()
            # Static grids registered as buffers
            c12 = []
            for r in range(GRID_H):
                y = (r / max(GRID_H - 1, 1)) * 2.0 - 1.0
                for c in range(GRID_W):
                    x = (c / max(GRID_W - 1, 1)) * 2.0 - 1.0
                    c12.append([
                        x, y,
                        math.sin(x * math.pi), math.cos(x * math.pi),
                        math.sin(y * math.pi), math.cos(y * math.pi),
                        math.sin(2 * x * math.pi), math.cos(2 * x * math.pi),
                        math.sin(2 * y * math.pi), math.cos(2 * y * math.pi),
                        x * x + y * y, abs(x * y),
                    ])
            adj = np.zeros((NUM_PATCHES, NUM_PATCHES), dtype=np.float32)
            for r in range(GRID_H):
                for c in range(GRID_W):
                    row = r * GRID_W + c
                    nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < GRID_H and 0 <= c + dc < GRID_W]
                    for nr, nc in nbrs:
                        adj[row, nr * GRID_W + nc] = 1.0 / len(nbrs)
            causal = np.zeros((WINDOW_FRAMES, WINDOW_FRAMES), dtype=np.float32)
            for i in range(WINDOW_FRAMES):
                for j in range(i + 1, WINDOW_FRAMES):
                    causal[i, j] = -1e4
            self.register_buffer("c12", torch.tensor(c12, dtype=torch.float32).unsqueeze(0))
            self.register_buffer("adj_nbr", torch.from_numpy(adj).unsqueeze(0))
            self.register_buffer("causal_mask", torch.from_numpy(causal).view(1, 1, WINDOW_FRAMES, WINDOW_FRAMES))
            self.register_buffer("tp_eye", torch.eye(WINDOW_FRAMES, dtype=torch.float32))

        def _sync_nrub(self, ck: NrubCheckpoint, save: bool = False) -> None:
            lin = save_linear if save else load_linear
            conv = save_conv2d if save else load_conv2d
            norm = save_norm if save else load_norm
            dh = self.depth_head
            for n in ("s1_proj", "s2_proj", "s3_proj", "s3_dil1", "s3_dil2", "gru_gate", "gru_cand", "up32_conv", "up32_ref", "up64_conv", "up64_ref", "out_head"):
                conv(getattr(dh, n), ck, f"depth_head.{n}")
            for n in ("s1_gn", "s2_gn", "s3_gn", "s3_dil1_gn", "s3_dil2_gn", "up32_gn", "up32_ref_gn", "up64_gn", "up64_ref_gn"):
                norm(getattr(dh, n), ck, f"depth_head.{n}")
            ph = self.pose_head
            for n in ("s1_diff_conv", "s2_diff_conv", "in_proj", "down1", "down2"):
                conv(getattr(ph, n), ck, f"pose_head.{n}")
            for n in ("s1_diff_gn", "s2_diff_gn", "in_gn", "down1_gn", "down2_gn"):
                norm(getattr(ph, n), ck, f"pose_head.{n}")
            lin(ph.fc1, ck, "pose_head.fc1")
            lin(ph.fc_out, ck, "pose_head.fc_out")
            se = self.slot_encoder
            for n in ("in_proj1", "in_proj2", "carry_proj", "q_proj", "k_proj", "v_proj", "upd_gate", "upd_fc1", "upd_fc2"):
                lin(getattr(se, n), ck, f"slot_encoder.{n}")
            for n in ("in_norm1", "in_norm2", "slot_norm"):
                norm(getattr(se, n), ck, f"slot_encoder.{n}")
            if save:
                ck.set_numpy("slot_encoder.slot_init", se.slot_init.detach().float().cpu().numpy())
                ck.set_numpy("slot_encoder.pos_queries", se.pos_queries.detach().float().cpu().numpy())
            else:
                se.slot_init.data.copy_(torch.from_numpy(ck.get_numpy("slot_encoder.slot_init")))
                se.pos_queries.data.copy_(torch.from_numpy(ck.get_numpy("slot_encoder.pos_queries")))
            for n in ("pose_proj", "xyz_vel_proj", "depth_contact_proj", "temporal_pos", "slot_delta_head", "xyz_delta_head", "radius_head", "pres_pred_head", "vis_gate_head", "presence_head"):
                lin(getattr(self, n), ck, n)
            norm(self.final_norm, ck, "final_norm")
            for i, blk in enumerate(self.blocks):
                p = f"blocks.{i}"
                for n in ("norm_s", "norm_t", "norm_f"):
                    norm(getattr(blk, n), ck, f"{p}.{n}")
                for n in ("s_q", "s_k", "s_v", "s_o", "t_q", "t_k", "t_v", "t_o", "f1", "f2"):
                    lin(getattr(blk, n), ck, f"{p}.{n}")
            pd = self.patch_dynamics
            lin(pd.in_proj, ck, "patch_dynamics.in_proj")
            norm(pd.in_norm, ck, "patch_dynamics.in_norm")
            lin(pd.slot_cond_proj, ck, "patch_dynamics.slot_cond_proj")
            norm(pd.out_norm, ck, "patch_dynamics.out_norm")
            lin(pd.fine_head, ck, "patch_dynamics.fine_head")
            lin(pd.gate_head, ck, "patch_dynamics.gate_head")
            for li, lyr in ((1, pd.layer1), (2, pd.layer2)):
                p = f"patch_dynamics.layer{li}"
                for n in ("norm_q", "norm_kv", "norm_nbr", "norm_ff"):
                    norm(getattr(lyr, n), ck, f"{p}.{n}")
                for n in ("q_proj", "k_proj", "v_proj", "out_proj", "nbr_mix", "ff1", "ff2"):
                    lin(getattr(lyr, n), ck, f"{p}.{n}")

        def load_nrub(self, path: str | Path) -> NrubCheckpoint:
            ck = NrubCheckpoint(path)
            self._sync_nrub(ck, save=False)
            return ck

        def save_nrub(self, template_ck: NrubCheckpoint, out_path: str | Path) -> None:
            self._sync_nrub(template_ck, save=True)
            template_ck.save(out_path)

        def step_persistent(self, tap, prev_tap, prior, use_hr: bool = True):
            s1, s2, s3 = tap
            b, c, h, w = s3.shape
            d64, s64, d16, s16, h_next = self.depth_head(s1, s2, s3, prior["h"] if prior else None)
            if prev_tap is not None:
                pose_t = self.pose_head(prev_tap, tap, use_highres=use_hr)
            else:
                pose_t = torch.zeros(b, POSE_DIM, device=s3.device, dtype=s3.dtype)
                pose_t[:, 6] = 0.85
            trans_t, rot_w, focal_t = pose_t[:, 0:3], pose_t[:, 3:6], pose_t[:, 6:7]
            patches_tok = s3.flatten(2).transpose(1, 2)
            d16_tok = d16.flatten(2).transpose(1, 2)
            s16_tok = s16.flatten(2).transpose(1, 2)
            obs_slots, obs_xyz, obs_masks = self.slot_encoder.bind_3d_slots(
                patches_tok, d16_tok, s16_tok, prior["slots"] if prior else None, focal_t, self.c12
            )
            obs_mass = obs_masks.mean(dim=2, keepdim=True)
            w_pool = obs_masks / (obs_masks.sum(dim=2, keepdim=True) + 1e-5)
            obs_app = w_pool @ patches_tok
            if prior is not None:
                rot_d = rodrigues_so3(rot_w)
                coast_xyz = (prior["xyz"] + prior["vel"] - trans_t.unsqueeze(1)) @ rot_d
                zc = coast_xyz[:, :, 2:3].clamp(0.05, 25.0)
                f_px = focal_t.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
                u_c = coast_xyz[:, :, 0:1] / zc * f_px + (GRID_W - 1.0) * 0.5
                v_c = coast_xyz[:, :, 1:2] / zc * f_px + (GRID_H - 1.0) * 0.5
                d_surf, in_fr = sample_scalar_map_bilinear(d16, u_c, v_c)
                d_coast = zc.reciprocal()
                occ_s = torch.sigmoid((d_surf - d_coast) / (d_surf + d_coast + 1e-5) * 10.0 - 0.5) * in_fr
                slot_l1 = (obs_slots - prior["slots"]).abs().mean(dim=2, keepdim=True)
                xyz_dist = torch.sqrt(((obs_xyz - coast_xyz) ** 2).sum(dim=2, keepdim=True) + 1e-6)
                d16_mean = d16.mean(dim=(2, 3), keepdim=True).squeeze(-1).expand(b, NUM_SLOTS, 1)
                gate_in = torch.cat([obs_slots, prior["slots"], obs_mass, prior["pres"], occ_s, slot_l1, xyz_dist, prior["rad"], d16_mean], dim=2)
                learned_vis = torch.sigmoid(self.vis_gate_head(gate_in))
                unocc_floor = in_fr * (1.0 - occ_s) * 0.55
                vis_fg = torch.maximum(learned_vis * (1.0 - occ_s), unocc_floor).clamp(0.0, 1.0)
                vis_bg = (learned_vis * 0.5 + 0.5).clamp(0.5, 1.0)
                vis = torch.cat([vis_fg[:, :FG_SLOTS], vis_bg[:, FG_SLOTS:]], dim=1)
                iv = 1.0 - vis
                slots = obs_slots * vis + prior["slots"] * iv
                slot_app = obs_app * vis + prior["slot_app"] * iv
                xyz = obs_xyz * vis + coast_xyz * iv
                vel = (prior["vel"] * 0.35 + (obs_xyz - prior["xyz"]) * 0.65) * vis + (prior["vel"] * 0.95) * iv
                prior_pres = prior["pres"]
            else:
                slots, slot_app, xyz = obs_slots, obs_app, obs_xyz
                vel = torch.zeros_like(obs_xyz)
                learned_vis = torch.ones_like(obs_mass)
                occ_s = torch.zeros_like(obs_mass)
                prior_pres = torch.sigmoid((obs_mass - 0.015) * 150.0)
            rad = F.softplus(self.radius_head(slots)).clamp(0.05, 5.0)
            pres = torch.sigmoid(self.presence_head(torch.cat([slots, obs_mass, learned_vis, occ_s, prior_pres], dim=2)))
            st = {
                "slots": slots, "slot_app": slot_app, "xyz": xyz, "obs_xyz": obs_xyz,
                "vel": vel, "rad": rad, "pres": pres, "occ": occ_s, "h": h_next, "d16": d16, "s16": s16,
            }
            return st, pose_t, d64, s64

        def predict_next(self, slot_w, xyz_w, vel_w, pose_w, next_pose_t, prev_d16, d16, s16, slot_app, cur_map, p1_map, p2_map):
            b, w, k, d = slot_w.shape
            pe = (self.pose_proj(pose_w) + self.pose_proj(next_pose_t).unsqueeze(1) * 0.35).unsqueeze(2).expand(b, w, k, d)
            xe = self.xyz_vel_proj(torch.cat([xyz_w, vel_w], dim=3)) * 0.25
            tp = self.temporal_pos(self.tp_eye).view(1, w, 1, d).expand(b, w, k, d)
            h = slot_w + pe + xe + tp
            for blk in self.blocks:
                h = blk(h, self.causal_mask)
            h_last_base = self.final_norm(h[:, -1])
            last_slot, last_xyz, last_vel = slot_w[:, -1], xyz_w[:, -1], vel_w[:, -1]
            nt, nr, nf = next_pose_t[:, 0:3], next_pose_t[:, 3:6], next_pose_t[:, 6:7]
            f_px = nf.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
            cx, cy = (GRID_W - 1.0) * 0.5, (GRID_H - 1.0) * 0.5
            def proj_clr(pts):
                pz = pts[:, :, 2:3].clamp(0.05, 25.0)
                u = pts[:, :, 0:1] / pz * f_px + cx
                v = pts[:, :, 1:2] / pz * f_px + cy
                ds, ifr = sample_scalar_map_bilinear(prev_d16, u, v)
                sa, _ = sample_scalar_map_bilinear(s16, u, v)
                return ((ds.clamp_min(1e-3) / pz.reciprocal().clamp_min(1e-3)).clamp(0.05, 20.0)).log(), ifr, sa
            clr_c, _, _ = proj_clr(last_xyz)
            clr_a, ifr_a, sig_a = proj_clr(last_xyz + last_vel)
            h_last = h_last_base + self.depth_contact_proj(torch.cat([clr_c, clr_a, ifr_a, sig_a], dim=2)) * 0.25
            ns = self.slot_encoder.slot_norm(last_slot + self.slot_delta_head(h_last) * 0.5)
            nxyz = last_xyz + self.xyz_delta_head(h_last) * 0.25
            nrad = F.softplus(self.radius_head(ns)).clamp(0.05, 5.0)
            npres = torch.sigmoid(self.pres_pred_head(h_last))
            r0 = rodrigues_so3(nr)
            t0 = nt
            pm1 = pose_w[:, -1]
            rm1, tm1 = rodrigues_so3(pm1[:, 3:6]), pm1[:, 0:3]
            r1 = rm1 @ r0
            t1 = (rm1 @ t0.unsqueeze(-1)).squeeze(-1) + tm1
            pm2 = pose_w[:, -2]
            rm2, tm2 = rodrigues_so3(pm2[:, 3:6]), pm2[:, 0:3]
            r2 = rm2 @ r1
            t2 = (rm2 @ t1.unsqueeze(-1)).squeeze(-1) + tm2
            w0, vm0, _ = pinhole_warp_3d(cur_map, d16, r0, t0, nf)
            w1, _, _ = pinhole_warp_3d(p1_map, d16, r1, t1, nf)
            w2, _, _ = pinhole_warp_3d(p2_map, d16, r2, t2, nf)
            to_tok = lambda m: m.flatten(2).transpose(1, 2)
            pred_tok = self.patch_dynamics(
                to_tok(w0), to_tok(w1), to_tok(w2), to_tok(d16), to_tok(s16),
                ns, nxyz, nrad, npres, slot_app, self.slot_encoder.pos_queries, self.c12, self.adj_nbr
            )
            return ns, nxyz, npres, pred_tok.transpose(1, 2).view(b, PATCH_DIM, GRID_H, GRID_W), vm0

    def ssi_depth_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        eps = 1e-4
        m_sum = mask.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
        p_mu = (pred * mask).sum(dim=(1, 2, 3), keepdim=True) / m_sum
        g_mu = (gt * mask).sum(dim=(1, 2, 3), keepdim=True) / m_sum
        p_c = (pred - p_mu) * mask
        g_c = (gt - g_mu) * mask
        p_s = (p_c.abs().sum(dim=(1, 2, 3), keepdim=True) / m_sum).clamp_min(eps)
        g_s = (g_c.abs().sum(dim=(1, 2, 3), keepdim=True) / m_sum).clamp_min(eps)
        pn, gn = p_c / p_s, g_c / g_s
        l1 = ((pn - gn).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        dx = ((pn[:, :, :, 1:] - pn[:, :, :, :-1]) - (gn[:, :, :, 1:] - gn[:, :, :, :-1])).abs() * (mask[:, :, :, 1:] * mask[:, :, :, :-1])
        dy = ((pn[:, :, 1:, :] - pn[:, :, :-1, :]) - (gn[:, :, 1:, :] - gn[:, :, :-1, :])).abs() * (mask[:, :, 1:, :] * mask[:, :, :-1, :])
        return l1 + 0.5 * (dx.mean() + dy.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-ckpt", required=True)
    ap.add_argument("--dorsal-ckpt", required=True)
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebound-weight", type=float, default=0.0, help="0.0 = pure bottom-up photorealistic prediction")
    ap.add_argument("--cf-weight", type=float, default=0.35, help="Gentle foreground counterfactual margin weight")
    ap.add_argument("--photoreal-only", action="store_true", help="Train only on photorealistic sources (movi/clevrer/tartanair/pointodyssey)")
    ap.add_argument("--verify-export-only", action="store_true")
    args = ap.parse_args()

    if torch is None:
        raise RuntimeError("PyTorch is required to run training")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={dev} amp={args.amp} bs={args.batch_size} epochs={args.epochs}")

    vis = FrozenVisionPyramid().to(dev).eval()
    vis.load_nrub(args.vis_ckpt)
    for p in vis.parameters():
        p.requires_grad_(False)

    model = Dorsal3dPhysicsWorldModel().to(dev)
    tpl_ck = model.load_nrub(args.dorsal_ckpt)
    print(f"[init] loaded {sum(p.numel() for p in model.parameters())} dorsal params from {args.dorsal_ckpt}")

    if args.verify_export_only:
        model.save_nrub(tpl_ck, args.out_ckpt)
        b_in = Path(args.dorsal_ckpt).read_bytes()
        b_out = Path(args.out_ckpt).read_bytes()
        print(f"[verify] round-trip exact match: {b_in == b_out} ({len(b_out)} bytes)")
        return

    ds = M36dDataset(args.train_dir, SEQ_LEN, photoreal_only=args.photoreal_only)
    print(f"[data] clips={len(ds)} photoreal_only={args.photoreal_only}", flush=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.1)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.amp]
    use_amp = args.amp != "fp32" and dev.type == "cuda"

    t0 = time.time()
    best_ema = float("inf")
    ema = None
    for ep in range(args.epochs):
        model.train()
        for step, batch in enumerate(dl):
            rgb = batch["rgb"].to(dev, non_blocking=True)  # [B, T, 3, 256, 256]
            b, t_len = rgb.shape[0], rgb.shape[1]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                s1, s2, s3 = vis.forward_dorsal_pyramid(rgb.view(b * t_len, 3, 256, 256))
            s1 = s1.float().view(b, t_len, 96, 64, 64)
            s2 = s2.float().view(b, t_len, 192, 32, 32)
            s3 = s3.float().view(b, t_len, PATCH_DIM, GRID_H, GRID_W)
            taps = [(s1[:, i], s2[:, i], s3[:, i]) for i in range(t_len)]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                states, poses, depths64 = [], [], []
                use_hr = random.random() >= 0.2
                for i in range(t_len):
                    st, pt, d64, _ = model.step_persistent(taps[i], taps[i - 1] if i > 0 else None, states[i - 1] if i > 0 else None, use_hr)
                    states.append(st)
                    poses.append(pt)
                    depths64.append(d64)

                # Multi-frame supervised depth loss (where present)
                gt_d = batch["depth"].to(dev, non_blocking=True)
                has_d = batch["has_depth"].to(dev, non_blocking=True).float()
                loss = torch.zeros((), device=dev)
                if has_d.sum() > 0:
                    ld = 0.0
                    for td in (4, 6, 8, 10):
                        dm = (gt_d[:, td] > 1e-3).float() * has_d.view(b, 1, 1, 1)
                        ld = ld + ssi_depth_loss(depths64[td], gt_d[:, td].clamp_min(1e-3), dm)
                    loss = loss + 1.5 * (ld / 4.0)

                # Supervised SE(3) relative pose loss
                c2w = batch["c2w"].numpy()
                has_p = batch["has_pose"].numpy()
                if has_p.any():
                    lp = 0.0
                    gpm = torch.tensor(has_p, device=dev, dtype=torch.float32).view(b, 1)
                    gpm_s = gpm.sum().clamp_min(1e-4)
                    for i in range(1, t_len):
                        gp = np.zeros((b, POSE_DIM), dtype=np.float32)
                        valid_i = np.zeros((b, 1), dtype=np.float32)
                        for bi in range(b):
                            if has_p[bi]:
                                rp = relative_pose_t2s(c2w[bi, i - 1], c2w[bi, i])
                                if rp is not None:
                                    gp[bi] = rp
                                    valid_i[bi, 0] = 1.0
                        gp_t = torch.from_numpy(gp).to(dev)
                        vm = torch.from_numpy(valid_i).to(dev) * gpm
                        diff = (poses[i] - gp_t).abs()
                        et = (diff[:, 0:3].mean(1, keepdim=True) * vm).sum() / gpm_s
                        er = (diff[:, 3:6].mean(1, keepdim=True) * vm).sum() / gpm_s
                        ef = (diff[:, 6:7].mean(1, keepdim=True) * vm).sum() / gpm_s
                        lp = lp + (et * 2.5 + er * 4.0 + ef)
                    loss = loss + 2.2 * (lp / (t_len - 1))

                # 4-step autoregressive 3D slot + patch rollout loss
                sw_h = [states[i]["slots"].unsqueeze(1) for i in range(WINDOW_FRAMES)]
                xw_h = [states[i]["xyz"].unsqueeze(1) for i in range(WINDOW_FRAMES)]
                vw_h = [states[i]["vel"].unsqueeze(1) for i in range(WINDOW_FRAMES)]
                pw_h = [poses[i].unsqueeze(1) for i in range(WINDOW_FRAMES)]
                fp1, fp2, fp3 = taps[7][2], taps[6][2], taps[5][2]
                l_roll = 0.0
                e8_pl = pm8 = vm8 = None
                for sk in range(4):
                    tt = 8 + sk
                    ps, px, pp, pm, vm = model.predict_next(
                        torch.cat(sw_h, 1), torch.cat(xw_h, 1), torch.cat(vw_h, 1), torch.cat(pw_h, 1),
                        poses[tt], states[tt - 1]["d16"].detach(), states[tt]["d16"].detach(), states[tt]["s16"].detach(),
                        states[tt - 1]["slot_app"], fp1, fp2, fp3,
                    )
                    mot = (taps[tt][2] - taps[tt - 1][2]).abs().mean(dim=1, keepdim=True).detach()
                    fg_w = (mot * 3.5).clamp(0.0, 2.5) + 1.0
                    w_m = vm * states[tt]["s16"] * fg_w
                    e_pl = ((pm - taps[tt][2]).abs().mean(dim=1, keepdim=True) * w_m).sum(dim=(2, 3)) / w_m.sum(dim=(2, 3)).clamp_min(1e-4)
                    unocc = (1.0 - states[tt]["occ"].detach())
                    slot_l = (((ps - states[tt]["slots"].detach()).abs().mean(dim=2, keepdim=True)
                              + (px - states[tt]["obs_xyz"].detach()).abs().mean(dim=2, keepdim=True) * 0.65) * unocc).mean()
                    pres_l = (pp - states[tt]["pres"].detach()).abs().mean()
                    sw = 1.0 if sk == 0 else 0.65
                    l_roll = l_roll + (e_pl.mean() + 0.70 * slot_l + 0.25 * pres_l) * sw
                    if sk == 0:
                        e8_pl, pm8, vm8 = e_pl, pm, vm
                    pvel = px - xw_h[-1].squeeze(1)
                    sw_h.pop(0); sw_h.append(ps.unsqueeze(1))
                    xw_h.pop(0); xw_h.append(px.unsqueeze(1))
                    vw_h.pop(0); vw_h.append(pvel.unsqueeze(1))
                    pw_h.pop(0); pw_h.append(poses[tt].unsqueeze(1))
                    fp3, fp2, fp1 = fp2, fp1, pm
                loss = loss + 1.40 * (l_roll / 2.95)

                # Optional gentle counterfactual margin loss (disabled/small for pure bottom-up)
                if args.cf_weight > 0.0 and e8_pl is not None:
                    mot8 = (taps[8][2] - taps[7][2]).abs().mean(dim=1, keepdim=True).detach()
                    fg = (mot8 > (mot8.mean(dim=(2, 3), keepdim=True) + 0.02)).float()
                    bg = 1.0 - fg
                    w8 = vm8 * states[8]["s16"] * ((mot8 * 3.5).clamp(0.0, 2.5) + 1.0)
                    def perr(tgt):
                        return ((pm8 - tgt).abs().mean(dim=1, keepdim=True) * w8).sum(dim=(2, 3)) / w8.sum(dim=(2, 3)).clamp_min(1e-4)
                    cf_time = perr(taps[1][2])
                    cf_swap = perr(taps[8][2].roll(1, dims=0) * fg + taps[8][2] * bg)
                    cf_van = perr(taps[0][2] * fg + taps[8][2] * bg)
                    l_cf = (F.relu(e8_pl - cf_time + 0.35).mean() + F.relu(e8_pl - cf_swap + 0.30).mean() + F.relu(e8_pl - cf_van + 0.25).mean()) / 3.0
                    loss = loss + args.cf_weight * l_cf

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            lv = float(loss.detach().cpu())
            if math.isfinite(lv):
                ema = lv if ema is None else 0.9 * ema + 0.1 * lv
            if step == 0 or (step + 1) % 25 == 0:
                print(f"[ep {ep+1}/{args.epochs} step {step+1}/{len(dl)}] loss={lv:.4f} ema={ema:.4f} lr={sched.get_last_lr()[0]:.2e} t={time.time()-t0:.1f}s", flush=True)
                if step >= 50 and ema < best_ema:
                    best_ema = ema
                    model.save_nrub(tpl_ck, args.out_ckpt)
        model.save_nrub(tpl_ck, args.out_ckpt)
        ep_out = Path(args.out_ckpt).with_name(f"dorsal_3d_ep{ep+1}.bpk")
        model.save_nrub(tpl_ck, ep_out)
        print(f"=== saved {ep_out} (ema={ema:.4f}, {time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
