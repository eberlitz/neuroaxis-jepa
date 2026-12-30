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

# Frozen I-JEPA spatial tower constants (mirroring `vision_dual_tower.rs`)
IJEPA_D_MODEL = 256
IJEPA_N_HEADS = 4
IJEPA_N_LAYERS = 6
IJEPA_D_FF = 1024

M36D_FLAG_HAS_DEPTH_GT = 1 << 0
M36D_FLAG_HAS_POSE_GT = 1 << 1
M36D_FLAG_SYNTH_DISTILLABLE_DEPTH = 1 << 2


def vision_groups_for(channels: int) -> int:
    """Exact mirror of `vision_dual_tower.rs::groups_for` (`ConvNeXtPicoTower`)."""
    for g in (16, 8, 4, 2, 1):
        if channels >= g * 8 and channels % g == 0:
            return g
    return 1


def dorsal_groups_for(channels: int) -> int:
    """Exact mirror of `dorsal_3d.rs::groups_for` (`DorsalDepthHead` / `DorsalPose6DHead`)."""
    for g in (16, 8, 4, 2, 1):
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
        raw_end = 10 + meta_len
        meta, _ = read_cbor(raw[10:raw_end])
        # Burnpack NRUB v1 aligns tensor data start to a 256-byte boundary.
        aligned_start = (raw_end + 255) & ~255
        self.data_start = aligned_start
        self.header = raw[: self.data_start]
        self.payload = bytearray(raw[self.data_start :])
        self.tensors: Dict[str, dict] = meta["tensors"]
        max_end = max(v["data_offsets"][1] for v in self.tensors.values())
        if len(self.payload) != max_end:
            raise ValueError(
                f"{path}: NRUB payload length mismatch {len(self.payload)} vs max_offset={max_end} "
                f"(raw_end={raw_end}, aligned_start={aligned_start})"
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
# `.m36d` v1 shard reader (mirrors `m36d_io.rs`)
# ---------------------------------------------------------------------------
def _reflect_coords(v: np.ndarray, max_coord: float) -> np.ndarray:
    if max_coord <= 0.0:
        return np.zeros_like(v)
    period = 2.0 * max_coord
    r = np.mod(v, period)
    return np.where(r > max_coord, period - r, r)


def rotate_rgb_u8_bilinear(rgb: np.ndarray, angle_rad: float) -> np.ndarray:
    """Exact mirror of `m36d_io.rs::rotate_rgb_u8_bilinear` (reflected border)."""
    hw = rgb.shape[0]
    c = (hw - 1.0) * 0.5
    max_coord = max(hw - 1.0, 0.0)
    sa, ca = math.sin(angle_rad), math.cos(angle_rad)
    ys, xs = np.meshgrid(np.arange(hw, dtype=np.float32) - c, np.arange(hw, dtype=np.float32) - c, indexing="ij")
    sx = _reflect_coords(ca * xs + sa * ys + c, max_coord)
    sy = _reflect_coords(-sa * xs + ca * ys + c, max_coord)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, hw - 1)
    y1 = np.minimum(y0 + 1, hw - 1)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    src = rgb.astype(np.float32)
    out = src[y0, x0] * w00 + src[y0, x1] * w01 + src[y1, x0] * w10 + src[y1, x1] * w11
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def rotate_f32_bilinear_with_mask(src: np.ndarray, angle_rad: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `m36d_io.rs::rotate_f32_bilinear_with_mask`."""
    hw = src.shape[0]
    c = (hw - 1.0) * 0.5
    max_coord = max(hw - 1.0, 0.0)
    sa, ca = math.sin(angle_rad), math.cos(angle_rad)
    ys, xs = np.meshgrid(np.arange(hw, dtype=np.float32) - c, np.arange(hw, dtype=np.float32) - c, indexing="ij")
    raw_sx = ca * xs + sa * ys + c
    raw_sy = -sa * xs + ca * ys + c
    in_bounds = ((raw_sx >= 0.0) & (raw_sx <= max_coord) & (raw_sy >= 0.0) & (raw_sy <= max_coord)).astype(np.float32)
    sx = _reflect_coords(raw_sx, max_coord)
    sy = _reflect_coords(raw_sy, max_coord)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, hw - 1)
    y1 = np.minimum(y0 + 1, hw - 1)
    fx = sx - x0
    fy = sy - y0
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    out = src[y0, x0] * w00 + src[y0, x1] * w01 + src[y1, x0] * w10 + src[y1, x1] * w11
    return out.astype(np.float32), in_bounds


def rotate_relative_pose_inplane(pose: np.ndarray, roll_rad: float) -> np.ndarray:
    """Exact mirror of `m36d_io.rs::rotate_relative_pose_inplane`."""
    if abs(roll_rad) <= 1e-6:
        return pose.astype(np.float32)
    sa, ca = math.sin(roll_rad), math.cos(roll_rad)
    out = pose.astype(np.float32).copy()
    tx, ty = float(pose[0]), float(pose[1])
    rx, ry = float(pose[3]), float(pose[4])
    out[0] = ca * tx - sa * ty
    out[1] = sa * tx + ca * ty
    out[3] = ca * rx - sa * ry
    out[4] = sa * rx + ca * ry
    return out


DT2_TARGETS = (3, 6, 8, 9, 11)
DT3_TARGETS = (4, 7, 10)


def load_m36d_clip(
    path: str | Path,
    seq_len: int = SEQ_LEN,
    deterministic: bool = False,
    allow_roll_aug: bool = True,
    roll_prob: float = 0.5,
    bar_aug_prob: float = 0.0,
    allow_stride2: bool = False,
    rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Optional[dict]:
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
    raw_u8 = []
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
        raw_u8.append(np.asarray(img, dtype=np.uint8))
        if has_depth:
            nbytes = depth_hw * depth_hw * 2
            if pos + nbytes > len(raw):
                return None
            d = np.frombuffer(raw, dtype="<f2", count=depth_hw * depth_hw, offset=pos).astype(
                np.float32
            )
            pos += nbytes
            depths.append(d.reshape(depth_hw, depth_hw))
        if has_pose:
            nbytes = 13 * 4
            if pos + nbytes > len(raw):
                return None
            p = np.frombuffer(raw, dtype="<f4", count=13, offset=pos).copy()
            pos += nbytes
            c2ws.append(p)
    stride = 2 if (allow_stride2 and not deterministic and num_frames >= 24 and random.random() < 0.25) else 1
    span = 1 + (seq_len - 1) * stride
    start = 0 if deterministic or num_frames <= span else random.randint(0, num_frames - span)
    frame_idxs = [start + t * stride for t in range(seq_len)]

    # Optional 3D-consistent static-camera thin vertical bar occluder aug (BEFORE in-plane roll!).
    do_bars = False
    bars_spec = []
    d_bar_val = 1.0
    if bar_aug_prob > 0.0 and not deterministic and has_depth and depths is not None and random.random() < bar_aug_prob:
        is_static = False
        if has_pose and c2ws is not None:
            is_static = True
            for fi in frame_idxs[1:]:
                rp_chk = relative_pose_t2s(c2ws[frame_idxs[0]], c2ws[fi])
                if rp_chk is None or float(np.max(np.abs(rp_chk[:6]))) > 1e-4:
                    is_static = False
                    break
        elif Path(path).name.startswith("clevrer_"):
            is_static = True
        if is_static:
            do_bars = True
            n_bars = random.randint(1, 3)
            d0 = depths[frame_idxs[0]]
            d_bar_val = max(float(np.percentile(d0, 95)) * 1.4, 0.8)
            for _ in range(n_bars):
                bw = random.randint(8, 18)
                bx0 = random.randint(25, 256 - 25 - bw)
                base_col = np.array([random.randint(35, 135) for _ in range(3)], dtype=np.int16)
                tex = np.random.randint(-14, 15, size=(256, bw, 3), dtype=np.int16)
                patch_rgb = np.clip(base_col[None, None, :] + tex, 0, 255).astype(np.uint8)
                bars_spec.append((bx0, bx0 + bw, patch_rgb))

    # Exact SE(3)-covariant in-plane roll augmentation (±45°) matching Rust trainer.
    if allow_roll_aug and not deterministic and random.random() < roll_prob:
        roll_rad = math.radians(float(random.randint(-45, 45)))
    else:
        roll_rad = 0.0
    mean_rgb = np.array(rgb_mean, dtype=np.float32)
    std_rgb = np.array(rgb_std, dtype=np.float32)
    frames_rgb = []
    d_list = []
    dm_list = []
    for t in range(seq_len):
        idx = frame_idxs[t]
        u8 = raw_u8[idx]
        if do_bars:
            u8 = u8.copy()
            for bx0, bx1, patch_rgb in bars_spec:
                u8[:, bx0:bx1, :] = patch_rgb
        if abs(roll_rad) > 1e-3:
            u8 = rotate_rgb_u8_bilinear(u8, roll_rad)
        arr = (u8.astype(np.float32) / 255.0 - mean_rgb) / std_rgb
        frames_rgb.append(arr.transpose(2, 0, 1))
        if has_depth and depths is not None:
            d_hw = depths[idx]
            if depth_hw != DEPTH_HW:
                d_pil = Image.fromarray(d_hw, mode="F").resize((DEPTH_HW, DEPTH_HW), Image.BILINEAR)
                d_hw = np.asarray(d_pil, dtype=np.float32)
            if do_bars:
                d_hw = d_hw.copy()
                for bx0, bx1, _ in bars_spec:
                    x0_64 = max(0, bx0 // 4)
                    x1_64 = min(DEPTH_HW, max(x0_64 + 1, (bx1 + 3) // 4))
                    d_hw[:, x0_64:x1_64] = d_bar_val
            if abs(roll_rad) > 1e-3 and t in (4, 6, 8, 10):
                d_rot, dm_rot = rotate_f32_bilinear_with_mask(d_hw, roll_rad)
            else:
                d_rot = d_hw
                dm_rot = np.ones((DEPTH_HW, DEPTH_HW), dtype=np.float32)
            d_list.append(d_rot[None, :, :])
            dm_list.append(dm_rot[None, :, :])
    out = {
        "rgb": np.stack(frames_rgb, axis=0),  # [T, 3, 256, 256]
        "has_depth": has_depth,
        "has_pose": has_pose,
        "is_metric": is_metric,
        "roll_rad": np.float32(roll_rad),
    }
    if has_depth and depths is not None:
        out["depth"] = np.stack(d_list, axis=0)
        out["depth_mask"] = np.stack(dm_list, axis=0)
    else:
        out["depth"] = np.zeros((seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32)
        out["depth_mask"] = np.zeros((seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32)
    rel_pose = np.zeros((seq_len - 1, POSE_DIM), dtype=np.float32)
    rel_pose_valid = np.zeros((seq_len - 1, 1), dtype=np.float32)
    rel_pose_rev87 = np.zeros((POSE_DIM,), dtype=np.float32)
    rel_pose_rev87_valid = np.float32(0.0)
    rel_pose_dt2 = np.zeros((len(DT2_TARGETS), POSE_DIM), dtype=np.float32)
    rel_pose_dt2_valid = np.zeros((len(DT2_TARGETS), 1), dtype=np.float32)
    rel_pose_dt3 = np.zeros((len(DT3_TARGETS), POSE_DIM), dtype=np.float32)
    rel_pose_dt3_valid = np.zeros((len(DT3_TARGETS), 1), dtype=np.float32)
    if has_pose and c2ws is not None:
        c2w_slice = np.stack([c2ws[idx] for idx in frame_idxs], axis=0)
        out["c2w"] = c2w_slice
        for i in range(1, seq_len):
            rp = relative_pose_t2s(c2w_slice[i - 1], c2w_slice[i])
            if rp is not None:
                rel_pose[i - 1] = rotate_relative_pose_inplane(rp, float(roll_rad))
                rel_pose_valid[i - 1, 0] = 1.0
            if i == 8:
                rev = relative_pose_t2s(c2w_slice[i], c2w_slice[i - 1])
                if rev is not None:
                    rel_pose_rev87 = rotate_relative_pose_inplane(rev, float(roll_rad))
                    rel_pose_rev87_valid = np.float32(1.0)
        for ti, tt in enumerate(DT2_TARGETS):
            if tt < seq_len and tt >= 2:
                rp2 = relative_pose_t2s(c2w_slice[tt - 2], c2w_slice[tt])
                if rp2 is not None:
                    rel_pose_dt2[ti] = rotate_relative_pose_inplane(rp2, float(roll_rad))
                    rel_pose_dt2_valid[ti, 0] = 1.0
        for ti, tt in enumerate(DT3_TARGETS):
            if tt < seq_len and tt >= 3:
                rp3 = relative_pose_t2s(c2w_slice[tt - 3], c2w_slice[tt])
                if rp3 is not None:
                    rel_pose_dt3[ti] = rotate_relative_pose_inplane(rp3, float(roll_rad))
                    rel_pose_dt3_valid[ti, 0] = 1.0
    else:
        out["c2w"] = np.zeros((seq_len, 13), dtype=np.float32)
    out["rel_pose"] = rel_pose
    out["rel_pose_valid"] = rel_pose_valid
    out["rel_pose_rev87"] = rel_pose_rev87
    out["rel_pose_rev87_valid"] = rel_pose_rev87_valid
    out["rel_pose_dt2"] = rel_pose_dt2
    out["rel_pose_dt2_valid"] = rel_pose_dt2_valid
    out["rel_pose_dt3"] = rel_pose_dt3
    out["rel_pose_dt3_valid"] = rel_pose_dt3_valid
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
    def __init__(
        self,
        root: str | Path,
        seq_len: int = SEQ_LEN,
        photoreal_only: bool = False,
        photoreal_ratio: Optional[float] = None,
        pose_only: bool = False,
        allow_roll_aug: bool = True,
        roll_prob: float = 0.5,
        bar_aug_prob: float = 0.0,
        allow_stride2: bool = False,
        rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        all_files = sorted(str(p) for p in Path(root).rglob("*.m36d"))
        if pose_only:
            all_files = [f for f in all_files if not Path(f).name.startswith("clevrer_")]
        keep_prefixes = ("movi_", "clevrer_", "tartanair_", "pointodyssey_")
        self.photoreal_files = [f for f in all_files if Path(f).name.startswith(keep_prefixes)]
        self.primitive_files = [f for f in all_files if not Path(f).name.startswith(keep_prefixes)]
        if photoreal_ratio is None and photoreal_only:
            photoreal_ratio = 1.0
        self.photoreal_ratio = photoreal_ratio
        if photoreal_ratio is not None and photoreal_ratio >= 0.999:
            self.files = self.photoreal_files
            self._n_prim_draw = 0
        elif photoreal_ratio is not None and 0.0 < photoreal_ratio < 0.999 and self.photoreal_files and self.primitive_files:
            self.files = self.photoreal_files
            self._n_prim_draw = max(1, int(round(len(self.photoreal_files) * (1.0 - photoreal_ratio) / photoreal_ratio)))
        else:
            self.files = all_files
            self._n_prim_draw = 0
        self.seq_len = seq_len
        self.allow_roll_aug = allow_roll_aug
        self.roll_prob = roll_prob
        self.bar_aug_prob = bar_aug_prob
        self.allow_stride2 = allow_stride2
        self.rgb_mean = rgb_mean
        self.rgb_std = rgb_std

    def __len__(self) -> int:
        return len(self.files) + self._n_prim_draw

    def __getitem__(self, idx: int) -> dict:
        use_prim = self._n_prim_draw > 0 and idx >= len(self.files)
        pool = self.primitive_files if use_prim else self.files
        for attempt in range(4):
            pick = pool[random.randrange(len(pool))] if use_prim else pool[(idx + attempt) % len(pool)]
            item = load_m36d_clip(
                pick,
                self.seq_len,
                allow_roll_aug=self.allow_roll_aug,
                roll_prob=self.roll_prob,
                bar_aug_prob=self.bar_aug_prob,
                allow_stride2=self.allow_stride2,
                rgb_mean=self.rgb_mean,
                rgb_std=self.rgb_std,
            )
            if item is not None:
                return item
        return {
            "rgb": np.zeros((self.seq_len, 3, 256, 256), dtype=np.float32),
            "depth": np.zeros((self.seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32),
            "depth_mask": np.zeros((self.seq_len, 1, DEPTH_HW, DEPTH_HW), dtype=np.float32),
            "c2w": np.zeros((self.seq_len, 13), dtype=np.float32),
            "has_depth": False,
            "has_pose": False,
            "is_metric": False,
            "roll_rad": np.float32(0.0),
            "rel_pose": np.zeros((self.seq_len - 1, POSE_DIM), dtype=np.float32),
            "rel_pose_valid": np.zeros((self.seq_len - 1, 1), dtype=np.float32),
            "rel_pose_rev87": np.zeros((POSE_DIM,), dtype=np.float32),
            "rel_pose_rev87_valid": np.float32(0.0),
            "rel_pose_dt2": np.zeros((len(DT2_TARGETS), POSE_DIM), dtype=np.float32),
            "rel_pose_dt2_valid": np.zeros((len(DT2_TARGETS), 1), dtype=np.float32),
            "rel_pose_dt3": np.zeros((len(DT3_TARGETS), POSE_DIM), dtype=np.float32),
            "rel_pose_dt3_valid": np.zeros((len(DT3_TARGETS), 1), dtype=np.float32),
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
        def __init__(
            self,
            blocks: Tuple[int, int, int] = (2, 3, 4),
            repeats: Tuple[int, int, int] = (1, 1, 1),
            kernel_size: int = 5,
            expand: int = 3,
            use_v2: bool = False,
        ):
            super().__init__()
            b1, b2, b3 = int(blocks[0]), int(blocks[1]), int(blocks[2])
            self.repeats = (max(int(repeats[0]), 1), max(int(repeats[1]), 1), max(int(repeats[2]), 1))
            self.stem_conv = nn.Conv2d(3, 64, 4, stride=4)
            self.stem_gn = nn.GroupNorm(vision_groups_for(64), 64)
            self.s1_down = nn.Conv2d(64, 96, 1)
            self.s1_gn = nn.GroupNorm(vision_groups_for(96), 96)
            self.s1_blocks = nn.ModuleList([ConvNeXtBlock(96, kernel_size, expand, use_v2) for _ in range(b1)])
            self.s2_down = nn.Conv2d(96, 192, 2, stride=2)
            self.s2_gn = nn.GroupNorm(vision_groups_for(192), 192)
            self.s2_blocks = nn.ModuleList([ConvNeXtBlock(192, kernel_size, expand, use_v2) for _ in range(b2)])
            self.s3_down = nn.Conv2d(192, PATCH_DIM, 2, stride=2)
            self.s3_gn = nn.GroupNorm(vision_groups_for(PATCH_DIM), PATCH_DIM)
            self.s3_blocks = nn.ModuleList([ConvNeXtBlock(PATCH_DIM, kernel_size, expand, use_v2) for _ in range(b3)])
            self.se3 = DualSeBlock(PATCH_DIM)

        def forward_pyramid(self, images: torch.Tensor):
            x = F.gelu(self.stem_gn(self.stem_conv(images)))
            x = self.s1_gn(self.s1_down(x))
            for _ in range(self.repeats[0]):
                for blk in self.s1_blocks:
                    x = blk(x)
            s1 = x
            x = self.s2_gn(self.s2_down(x))
            for _ in range(self.repeats[1]):
                for blk in self.s2_blocks:
                    x = blk(x)
            s2 = x
            x = self.s3_gn(self.s3_down(x))
            for _ in range(self.repeats[2]):
                for blk in self.s3_blocks:
                    x = blk(x)
            return s1, s2, self.se3(x)

    def build_2d_rope(gh: int, gw: int, head_dim: int, device: torch.device):
        """Exact mirror of `vision_dual_tower.rs::build_2d_grid_coords_xy` + `build_2d_rope_cos_sin`."""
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
            row_c, row_s = [], []
            for k in range(x_pairs):
                theta = cx * math.pi * (8.0 ** (float(k) / x_denom))
                row_c.append(math.cos(theta))
                row_s.append(math.sin(theta))
            for k in range(y_pairs):
                theta = cy * math.pi * (8.0 ** (float(k) / y_denom))
                row_c.append(math.cos(theta))
                row_s.append(math.sin(theta))
            cos_l.append(row_c)
            sin_l.append(row_s)
        cos = torch.tensor(cos_l, dtype=torch.float32, device=device).view(1, 1, len(coords), half_dim)
        sin = torch.tensor(sin_l, dtype=torch.float32, device=device).view(1, 1, len(coords), half_dim)
        return cos, sin

    def apply_2d_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Exact mirror of `vision_dual_tower.rs::apply_2d_rope_4d` (split-half)."""
        half = t.shape[-1] // 2
        x0 = t[..., :half]
        x1 = t[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)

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
        def __init__(self, arch_cfg: Optional[dict] = None):
            super().__init__()
            ac = arch_cfg or {}
            c_blocks = tuple(int(x) for x in ac.get("convnext_blocks", [2, 3, 4]))
            c_repeats = tuple(int(x) for x in ac.get("convnext_repeats", [1, 1, 1]))
            c_kernel = int(ac.get("convnext_kernel", 5))
            c_expand = int(ac.get("convnext_expand", 3))
            c_v2 = bool(ac.get("convnext_v2", False))
            self.ijepa_d_model = int(ac.get("ijepa_d_model", IJEPA_D_MODEL))
            self.ijepa_n_heads = int(ac.get("ijepa_n_heads", IJEPA_N_HEADS))
            self.ijepa_n_layers = int(ac.get("ijepa_n_layers", IJEPA_N_LAYERS))
            self.ijepa_d_ff = int(ac.get("ijepa_d_ff", IJEPA_D_FF))
            self.semantic = ConvNeXtPicoTower(
                blocks=c_blocks,
                repeats=c_repeats,
                kernel_size=c_kernel,
                expand=c_expand,
                use_v2=c_v2,
            )
            self.patch_embed = nn.Conv2d(3, self.ijepa_d_model, 16, stride=16)
            self.blocks = nn.ModuleList(
                [
                    DualVitBlock(self.ijepa_d_model, self.ijepa_n_heads, self.ijepa_d_ff)
                    for _ in range(self.ijepa_n_layers)
                ]
            )
            self.ln_final = nn.LayerNorm(self.ijepa_d_model)
            self.spatial_proj = nn.Linear(self.ijepa_d_model, PATCH_DIM)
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
                    if blk.use_v2:
                        blk.grn_gamma.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.grn_gamma")))
                        blk.grn_beta.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.grn_beta")))
                        blk.layer_scale.data.copy_(torch.from_numpy(ck.get_numpy(f"{p}.v2.layer_scale")))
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
        def forward_dorsal_pyramid(self, images: torch.Tensor, max_chunk: int = 384):
            if images.shape[0] > max_chunk:
                s1s, s2s, s3s = [], [], []
                for start in range(0, images.shape[0], max_chunk):
                    c1, c2, c3 = self.forward_dorsal_pyramid(
                        images[start : start + max_chunk], max_chunk=max_chunk
                    )
                    s1s.append(c1)
                    s2s.append(c2)
                    s3s.append(c3)
                return torch.cat(s1s, dim=0), torch.cat(s2s, dim=0), torch.cat(s3s, dim=0)
            s1, s2, map_sem = self.semantic.forward_pyramid(images)
            feat = self.patch_embed(images)
            b, _, gh, gw = feat.shape
            x = feat.view(b, self.ijepa_d_model, gh * gw).transpose(1, 2)
            key = (gh, gw, str(images.device))
            if key not in self._rope_cache:
                self._rope_cache[key] = build_2d_rope(
                    gh, gw, self.ijepa_d_model // self.ijepa_n_heads, images.device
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

    def se3_inverse_batched(trans: torch.Tensor, rot_omega: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `dorsal_3d.rs::se3_inverse_batched`."""
        r_fwd = rodrigues_so3(rot_omega)
        r_t2s = r_fwd.transpose(1, 2)
        t_t2s = (r_t2s @ (-trans).unsqueeze(-1)).squeeze(-1)
        return r_t2s, t_t2s

    def pool_inv_depth_64_to_16(d64: torch.Tensor, s64: torch.Tensor):
        """Exact mirror of `dorsal_3d.rs::pool_inv_depth_64_to_16`."""
        b, _, h, w = d64.shape
        gh, gw = h // 4, w // 4
        wd = (d64 * s64).view(b, 1, gh, 4, gw, 4).permute(0, 1, 2, 4, 3, 5).reshape(b, 1, gh, gw, 16).sum(dim=-1)
        ws = s64.view(b, 1, gh, 4, gw, 4).permute(0, 1, 2, 4, 3, 5).reshape(b, 1, gh, gw, 16)
        w_sum = ws.sum(dim=-1) + 1e-5
        return wd / w_sum, ws.mean(dim=-1)

    # -----------------------------------------------------------------------
    # Trainable Dorsal3dPhysicsWorldModel (300 tensors, 8,532,636 params)
    # -----------------------------------------------------------------------
    class DepthConvNeXtV2Block(nn.Module):
        """Exact mirror of `dorsal_3d.rs::DepthConvNeXtV2Block` (`7x7` dw + FP32 GRN + LayerScale)."""

        def __init__(self, channels: int):
            super().__init__()
            mid = channels * 4
            self.dw_conv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
            self.gn = nn.GroupNorm(dorsal_groups_for(channels), channels)
            self.pw_expand = nn.Conv2d(channels, mid, 1)
            self.pw_proj = nn.Conv2d(mid, channels, 1)
            self.grn_gamma = nn.Parameter(torch.zeros(1, mid, 1, 1))
            self.grn_beta = nn.Parameter(torch.zeros(1, mid, 1, 1))
            self.layer_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.gn(self.dw_conv(x))
            h = F.gelu(self.pw_expand(h))
            hf = h.float()
            gx = (hf * hf).sum(dim=(2, 3), keepdim=True).clamp_min(1e-12).sqrt()
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
            g_out = self.grn_gamma.float() * (hf * nx) + self.grn_beta.float() + hf
            proj = self.pw_proj(g_out.to(dtype=h.dtype)) * self.layer_scale.to(dtype=h.dtype)
            return x + proj

    class DorsalDepthHead(nn.Module):
        def __init__(self, looped_v2_passes: int = 0):
            super().__init__()
            self.looped_v2_passes = int(looped_v2_passes)
            st = DEPTH_STATE_CH
            self.s1_proj = nn.Conv2d(96, 64, 1)
            self.s1_gn = nn.GroupNorm(dorsal_groups_for(64), 64)
            self.s2_proj = nn.Conv2d(192, 96, 1)
            self.s2_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.s3_proj = nn.Conv2d(PATCH_DIM, st, 1)
            self.s3_gn = nn.GroupNorm(dorsal_groups_for(st), st)
            if self.looped_v2_passes > 0:
                self.s3_loop_v2 = DepthConvNeXtV2Block(st)
                self.s3_dil1 = None
                self.s3_dil1_gn = None
                self.s3_dil2 = None
                self.s3_dil2_gn = None
            else:
                self.s3_loop_v2 = None
                self.s3_dil1 = nn.Conv2d(st, st, 3, padding=1)
                self.s3_dil1_gn = nn.GroupNorm(dorsal_groups_for(st), st)
                self.s3_dil2 = nn.Conv2d(st, st, 3, padding=2, dilation=2)
                self.s3_dil2_gn = nn.GroupNorm(dorsal_groups_for(st), st)
            self.gru_gate = nn.Conv2d(st * 2, st, 1)
            self.gru_cand = nn.Conv2d(st * 2, st, 1)
            self.up32_conv = nn.Conv2d(st + 96, 96, 3, padding=1)
            self.up32_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.up32_ref = nn.Conv2d(96, 96, 3, padding=1)
            self.up32_ref_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.up64_conv = nn.Conv2d(96 + 64, 64, 3, padding=1)
            self.up64_gn = nn.GroupNorm(dorsal_groups_for(64), 64)
            self.up64_ref = nn.Conv2d(64, 64, 3, padding=1)
            self.up64_ref_gn = nn.GroupNorm(dorsal_groups_for(64), 64)
            self.out_head = nn.Conv2d(64, 2, 1)

        def forward(self, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, prev_h: Optional[torch.Tensor]):
            b = s3.shape[0]
            p1 = F.gelu(self.s1_gn(self.s1_proj(s1)))
            p2 = F.gelu(self.s2_gn(self.s2_proj(s2)))
            p3 = F.gelu(self.s3_gn(self.s3_proj(s3)))
            if self.s3_loop_v2 is not None:
                d2 = p3
                for _ in range(max(self.looped_v2_passes, 1)):
                    d2 = self.s3_loop_v2(d2)
            else:
                d1 = F.gelu(self.s3_dil1_gn(self.s3_dil1(p3))) + p3
                d2 = F.gelu(self.s3_dil2_gn(self.s3_dil2(d1))) + d1
            hp = prev_h if prev_h is not None else torch.zeros(b, DEPTH_STATE_CH, GRID_H, GRID_W, device=s3.device, dtype=s3.dtype)
            ch = torch.cat([d2, hp], dim=1)
            z = torch.sigmoid(self.gru_gate(ch))
            cand = torch.tanh(self.gru_cand(ch))
            hn = hp * (1.0 - z) + cand * z
            # `align_corners=False` matches Rust `dorsal_3d.rs::upsample_bilinear_4d`.
            u32 = F.interpolate(hn, size=(32, 32), mode="bilinear", align_corners=False)
            u32 = F.gelu(self.up32_gn(self.up32_conv(torch.cat([u32, p2], dim=1))))
            u32 = F.gelu(self.up32_ref_gn(self.up32_ref(u32))) + u32
            u64 = F.interpolate(u32, size=(DEPTH_HW, DEPTH_HW), mode="bilinear", align_corners=False)
            u64 = F.gelu(self.up64_gn(self.up64_conv(torch.cat([u64, p1], dim=1))))
            u64 = F.gelu(self.up64_ref_gn(self.up64_ref(u64))) + u64
            raw = self.out_head(u64)
            d64 = F.softplus(raw[:, 0:1]) + 1e-3
            s64 = torch.sigmoid(raw[:, 1:2]).clamp(0.05, 1.0)
            d16, s16 = pool_inv_depth_64_to_16(d64, s64)
            return d64, s64, d16, s16, hn

    class PoseRefineHead(nn.Module):
        """Exact mirror of `dorsal_3d.rs::PoseRefineHead` (zero-init residual `fc_out`)."""

        def __init__(self):
            super().__init__()
            in_ch = PATCH_DIM * 2 + 1 + 1 + 48 + 2  # 692
            self.s2_res_conv = nn.Conv2d(192, 48, 2, stride=2)
            self.s2_res_gn = nn.GroupNorm(dorsal_groups_for(48), 48)
            self.in_proj = nn.Conv2d(in_ch, 96, 1)
            self.in_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.down1 = nn.Conv2d(96, 96, 3, stride=2, padding=1)
            self.down1_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.down2 = nn.Conv2d(96, 96, 3, stride=2, padding=1)
            self.down2_gn = nn.GroupNorm(dorsal_groups_for(96), 96)
            self.fc1 = nn.Linear(96 * 4 * 4 + POSE_DIM, 192)
            self.fc_out = nn.Linear(192, POSE_DIM)
            nn.init.zeros_(self.fc_out.weight)
            nn.init.zeros_(self.fc_out.bias)

    class DorsalPose6DHead(nn.Module):
        def __init__(self, two_pass: bool = False):
            super().__init__()
            self.two_pass = bool(two_pass)
            in_ch = PATCH_DIM * 3 + 98
            self.s1_diff_conv = nn.Conv2d(96, 48, 4, stride=4)
            self.s1_diff_gn = nn.GroupNorm(dorsal_groups_for(48), 48)
            self.s2_diff_conv = nn.Conv2d(192, 48, 2, stride=2)
            self.s2_diff_gn = nn.GroupNorm(dorsal_groups_for(48), 48)
            self.in_proj = nn.Conv2d(in_ch, 128, 1)
            self.in_gn = nn.GroupNorm(dorsal_groups_for(128), 128)
            self.down1 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.down1_gn = nn.GroupNorm(dorsal_groups_for(128), 128)
            self.down2 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.down2_gn = nn.GroupNorm(dorsal_groups_for(128), 128)
            self.fc1 = nn.Linear(128 * 4 * 4, 256)
            self.fc_out = nn.Linear(256, POSE_DIM)
            self.refine = PoseRefineHead() if self.two_pass else None

        def forward(self, prev_tap, cur_tap, use_highres: bool = True, tgt_d16=None, tgt_d64=None):
            p_fin, _ = self.forward_with_coarse(prev_tap, cur_tap, tgt_d16, tgt_d64, use_highres=use_highres)
            return p_fin

        def forward_with_coarse(
            self,
            prev_tap,
            cur_tap,
            tgt_d16=None,
            tgt_d64=None,
            use_highres: bool = True,
            detach_p1_compose: bool = False,
        ):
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
            p1 = torch.cat(
                [torch.tanh(raw[:, 0:3]) * 1.5, torch.tanh(raw[:, 3:6]) * 0.8, torch.sigmoid(raw[:, 6:7]) * 1.5 + 0.5],
                dim=1,
            )
            if self.refine is None or tgt_d16 is None:
                return p1, p1
            p1_d = p1.detach()
            d16_d = tgt_d16.detach()
            t1_d = p1_d[:, 0:3]
            r1_d = rodrigues_so3(p1_d[:, 3:6])
            f1_d = p1_d[:, 6:7]
            w16, vm16, _ = pinhole_warp_3d(f_p, d16_d, r1_d, t1_d, f1_d)
            res16 = (f_c - w16) * vm16
            if use_highres and tgt_d64 is not None:
                d32 = F.avg_pool2d(tgt_d64.detach(), kernel_size=2, stride=2)
                w32, vm32, _ = pinhole_warp_3d(s2_p, d32, r1_d, t1_d, f1_d)
                res32 = (s2_c - w32) * vm32
                s2_res = F.gelu(self.refine.s2_res_gn(self.refine.s2_res_conv(res32)))
            else:
                s2_res = torch.zeros(b, 48, h, w, device=f_c.device, dtype=f_c.dtype)
            log_d16 = d16_d.clamp_min(1e-3).log()
            x2 = torch.cat([f_c, res16, vm16, log_d16, s2_res, uv], dim=1)
            rh0 = F.gelu(self.refine.in_gn(self.refine.in_proj(x2)))
            rh1 = F.gelu(self.refine.down1_gn(self.refine.down1(rh0)))
            rh2 = F.gelu(self.refine.down2_gn(self.refine.down2(rh1)))
            rflat = torch.cat([rh2.flatten(1), p1_d], dim=1)
            raw2 = self.refine.fc_out(F.gelu(self.refine.fc1(rflat)))
            dt = torch.tanh(raw2[:, 0:3]) * 0.75
            domega = torch.tanh(raw2[:, 3:6]) * 0.4
            df = torch.tanh(raw2[:, 6:7]) * 0.25
            if detach_p1_compose:
                t2 = ((r1_d @ dt.unsqueeze(-1)).squeeze(-1) + t1_d).clamp(-1.5, 1.5)
                omega2 = (p1_d[:, 3:6] + domega).clamp(-0.8, 0.8)
                f2 = (f1_d + df).clamp(0.5, 2.0)
            else:
                r1 = rodrigues_so3(p1[:, 3:6])
                t2 = ((r1 @ dt.unsqueeze(-1)).squeeze(-1) + p1[:, 0:3]).clamp(-1.5, 1.5)
                omega2 = (p1[:, 3:6] + domega).clamp(-0.8, 0.8)
                f2 = (p1[:, 6:7] + df).clamp(0.5, 2.0)
            p2 = torch.cat([t2, omega2, f2], dim=1)
            return p2, p1

    class DorsalSlotEncoder3D(nn.Module):
        def __init__(
            self,
            spatial_demean: bool = False,
            null_sink_bias: Optional[float] = None,
            qk_norm_tau: Optional[float] = None,
            d64_zbuf: bool = False,
            mass_gated_slots: bool = False,
        ):
            super().__init__()
            self.spatial_demean = bool(spatial_demean)
            self.null_sink_bias = None if null_sink_bias is None else float(null_sink_bias)
            self.qk_norm_tau = None if qk_norm_tau is None else float(qk_norm_tau)
            self.d64_zbuf = bool(d64_zbuf)
            self.mass_gated_slots = bool(mass_gated_slots)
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

        def bind_3d_slots(self, patches_t, d16_tok, s16_tok, prior_slots, focal_norm, c12, pose_t2s=None, d64_map=None):
            b = patches_t.shape[0]
            dev = patches_t.device
            f_px = focal_norm.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
            cx, cy = (GRID_W - 1.0) * 0.5, (GRID_H - 1.0) * 0.5
            ys = torch.arange(GRID_H, device=dev, dtype=patches_t.dtype) - cy
            xs = torch.arange(GRID_W, device=dev, dtype=patches_t.dtype) - cx
            dy, dx = torch.meshgrid(ys, xs, indexing="ij")
            rx = dx.reshape(1, NUM_PATCHES, 1) / f_px
            ry = dy.reshape(1, NUM_PATCHES, 1) / f_px
            patches_in = patches_t - patches_t.mean(dim=1, keepdim=True) if self.spatial_demean else patches_t
            inp = torch.cat(
                [patches_in, d16_tok.clamp_min(1e-3).log(), s16_tok, rx, ry, c12.expand(b, -1, -1)],
                dim=2,
            )
            h1 = F.gelu(self.in_norm1(self.in_proj1(inp)))
            h2 = self.in_norm2(self.in_proj2(h1))
            kf_cur, vf = self.k_proj(h2), self.v_proj(h2)
            kf_prev = None
            if prior_slots is not None and pose_t2s is not None:
                trans_t, rot_d = pose_t2s
                z_c = d16_tok.clamp(0.04, 20.0).reciprocal()
                p_cur = torch.cat([rx * z_c, ry * z_c, z_c], dim=2)
                p_prev = p_cur @ rot_d.transpose(1, 2) + trans_t.unsqueeze(1)
                z_p = p_prev[:, :, 2:3].clamp(0.05, 25.0)
                log_d_p = z_p.reciprocal().clamp_min(1e-3).log()
                xn = ((p_prev[:, :, 0:1] / z_p) * f_px / cx).clamp(-1.05, 1.05)
                yn = ((p_prev[:, :, 1:2] / z_p) * f_px / cy).clamp(-1.05, 1.05)
                rx_p = xn * (cx / f_px)
                ry_p = yn * (cy / f_px)
                c12_p = torch.cat(
                    [
                        xn, yn,
                        torch.sin(xn * math.pi), torch.cos(xn * math.pi),
                        torch.sin(yn * math.pi), torch.cos(yn * math.pi),
                        torch.sin(xn * (2.0 * math.pi)), torch.cos(xn * (2.0 * math.pi)),
                        torch.sin(yn * (2.0 * math.pi)), torch.cos(yn * (2.0 * math.pi)),
                        xn * xn + yn * yn, (xn * yn).abs(),
                    ],
                    dim=2,
                )
                inp_p = torch.cat([patches_in, log_d_p, s16_tok, rx_p, ry_p, c12_p], dim=2)
                h1_p = F.gelu(self.in_norm1(self.in_proj1(inp_p)))
                h2_p = self.in_norm2(self.in_proj2(h1_p))
                kf_prev = self.k_proj(h2_p)
            slots = (
                self.slot_norm(self.carry_proj(prior_slots))
                if prior_slots is not None
                else self.slot_init.expand(b, -1, -1)
            )
            scale = SLOT_DIM ** -0.5
            kf_cur_att = F.normalize(kf_cur, dim=-1, eps=1e-6) if self.qk_norm_tau is not None else kf_cur
            if kf_prev is not None:
                kf_mid = (kf_prev + kf_cur) * 0.5
                kf_prev_att = F.normalize(kf_prev, dim=-1, eps=1e-6) if self.qk_norm_tau is not None else kf_prev
                kf_mid_att = F.normalize(kf_mid, dim=-1, eps=1e-6) if self.qk_norm_tau is not None else kf_mid
            else:
                kf_prev_att = kf_mid_att = kf_cur_att
            last_masks = None
            last_sink_mask = None
            last_masks_full = None
            for it in range(SLOT_ITERS):
                kf_att = kf_prev_att if (kf_prev is not None and it == 0) else (kf_mid_att if (kf_prev is not None and it == 1) else kf_cur_att)
                q = self.q_proj(self.slot_norm(slots))
                if self.qk_norm_tau is not None:
                    q_att = F.normalize(q, dim=-1, eps=1e-6)
                    logits = (q_att @ kf_att.transpose(1, 2)) * float(self.qk_norm_tau)
                else:
                    logits = (q @ kf_att.transpose(1, 2)) * scale
                if self.null_sink_bias is not None:
                    sink = torch.full(
                        (b, 1, NUM_PATCHES),
                        float(self.null_sink_bias),
                        device=logits.device,
                        dtype=logits.dtype,
                    )
                    attn_full = F.softmax(torch.cat([logits, sink], dim=1), dim=1)
                    attn = attn_full[:, :NUM_SLOTS, :]
                    sink_mask = attn_full[:, NUM_SLOTS:, :]
                else:
                    attn_full = F.softmax(logits, dim=1)
                    attn = attn_full
                    sink_mask = None
                w_norm = attn / (attn.sum(dim=2, keepdim=True) + 1e-5)
                upd = w_norm @ vf
                cat = torch.cat([upd, slots], dim=2)
                g = torch.sigmoid(self.upd_gate(cat))
                if self.mass_gated_slots:
                    m_it = attn.mean(dim=2, keepdim=True)
                    g = g * (m_it / (m_it + 0.004))
                cand = F.gelu(self.upd_fc2(F.gelu(self.upd_fc1(cat))))
                slots = self.slot_norm(slots * (1.0 - g) + cand * g)
                last_masks = attn
                last_sink_mask = sink_mask
                last_masks_full = attn_full
            w_pool = last_masks / (last_masks.sum(dim=2, keepdim=True) + 1e-5)
            e_rx = w_pool @ rx
            e_ry = w_pool @ ry
            if self.d64_zbuf and d64_map is not None:
                f_px64 = focal_norm.clamp(0.35, 3.0).view(b, 1, 1) * float(DEPTH_HW)
                c64 = (DEPTH_HW - 1.0) * 0.5
                e_u64 = e_rx * f_px64 + c64
                e_v64 = e_ry * f_px64 + c64
                d_bil, _ = sample_scalar_map_bilinear(d64_map, e_u64, e_v64)
            else:
                e_u = e_rx * f_px + cx
                e_v = e_ry * f_px + cy
                d16_map = d16_tok.transpose(1, 2).reshape(b, 1, GRID_H, GRID_W)
                d_bil, _ = sample_scalar_map_bilinear(d16_map, e_u, e_v)
            d_cent = (d_bil * 0.7 + (w_pool @ d16_tok) * 0.3).clamp(0.04, 20.0)
            z_cent = d_cent.reciprocal()
            obs_xyz = torch.cat([e_rx * z_cent, e_ry * z_cent, z_cent], dim=2)
            return slots, obs_xyz, last_masks, last_sink_mask, last_masks_full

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
            self._last_fine_l2: Optional[torch.Tensor] = None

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
            self._last_fine_l2 = fine.float().pow(2).mean()
            fg_gate = torch.sigmoid(self.gate_head(ho) - 1.5)
            return f0 * (1.0 - fg_gate) + (readout + fine) * fg_gate

    class Dorsal3dPhysicsWorldModel(nn.Module):
        def __init__(
            self,
            spatial_demean: bool = False,
            null_sink_bias: Optional[float] = None,
            qk_norm_tau: Optional[float] = None,
            d64_zbuf: bool = False,
            mass_gated_slots: bool = False,
            bidir_pres_drop: bool = False,
            depth_looped_v2_passes: int = 0,
            pose_two_pass: bool = False,
        ):
            super().__init__()
            self.bidir_pres_drop = bool(bidir_pres_drop)
            self.depth_looped_v2_passes = int(depth_looped_v2_passes)
            self.pose_two_pass = bool(pose_two_pass)
            self.depth_head = DorsalDepthHead(looped_v2_passes=self.depth_looped_v2_passes)
            self.pose_head = DorsalPose6DHead(two_pass=self.pose_two_pass)
            self.slot_encoder = DorsalSlotEncoder3D(
                spatial_demean=spatial_demean,
                null_sink_bias=null_sink_bias,
                qk_norm_tau=qk_norm_tau,
                d64_zbuf=d64_zbuf,
                mass_gated_slots=mass_gated_slots,
            )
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

        def _sync_nrub(self, ck: NrubCheckpoint, save: bool = False, partial: bool = False) -> Tuple[int, int]:
            loaded = 0
            skipped = 0
            def _has(k: str) -> bool:
                return f"{k}.weight" in ck.tensors or f"{k}.gamma" in ck.tensors
            def lin(mod, c, k):
                nonlocal loaded, skipped
                if save: save_linear(mod, c, k); loaded += 1
                elif partial and not _has(k): skipped += 1
                else: load_linear(mod, c, k); loaded += 1
            def conv(mod, c, k):
                nonlocal loaded, skipped
                if save: save_conv2d(mod, c, k); loaded += 1
                elif partial and not _has(k): skipped += 1
                else: load_conv2d(mod, c, k); loaded += 1
            def norm(mod, c, k):
                nonlocal loaded, skipped
                if save: save_norm(mod, c, k); loaded += 1
                elif partial and not _has(k): skipped += 1
                else: load_norm(mod, c, k); loaded += 1
            dh = self.depth_head
            dh_convs = ("s1_proj", "s2_proj", "s3_proj", "gru_gate", "gru_cand", "up32_conv", "up32_ref", "up64_conv", "up64_ref", "out_head")
            dh_norms = ("s1_gn", "s2_gn", "s3_gn", "up32_gn", "up32_ref_gn", "up64_gn", "up64_ref_gn")
            if dh.s3_loop_v2 is not None:
                blk = dh.s3_loop_v2
                bp = "depth_head.s3_loop_v2"
                for cn in ("dw_conv", "pw_expand", "pw_proj"):
                    conv(getattr(blk, cn), ck, f"{bp}.{cn}")
                norm(blk.gn, ck, f"{bp}.gn")
                for pn in ("grn_gamma", "grn_beta", "layer_scale"):
                    pk = f"{bp}.{pn}"
                    if save:
                        ck.set_numpy(pk, getattr(blk, pn).detach().float().cpu().numpy())
                        loaded += 1
                    elif partial and pk not in ck.tensors:
                        skipped += 1
                    else:
                        getattr(blk, pn).data.copy_(torch.from_numpy(ck.get_numpy(pk)))
                        loaded += 1
            else:
                dh_convs = dh_convs + ("s3_dil1", "s3_dil2")
                dh_norms = dh_norms + ("s3_dil1_gn", "s3_dil2_gn")
            for n in dh_convs:
                conv(getattr(dh, n), ck, f"depth_head.{n}")
            for n in dh_norms:
                norm(getattr(dh, n), ck, f"depth_head.{n}")
            ph = self.pose_head
            for n in ("s1_diff_conv", "s2_diff_conv", "in_proj", "down1", "down2"):
                conv(getattr(ph, n), ck, f"pose_head.{n}")
            for n in ("s1_diff_gn", "s2_diff_gn", "in_gn", "down1_gn", "down2_gn"):
                norm(getattr(ph, n), ck, f"pose_head.{n}")
            lin(ph.fc1, ck, "pose_head.fc1")
            lin(ph.fc_out, ck, "pose_head.fc_out")
            if ph.refine is not None:
                rf = ph.refine
                rp = "pose_head.refine"
                for n in ("s2_res_conv", "in_proj", "down1", "down2"):
                    conv(getattr(rf, n), ck, f"{rp}.{n}")
                for n in ("s2_res_gn", "in_gn", "down1_gn", "down2_gn"):
                    norm(getattr(rf, n), ck, f"{rp}.{n}")
                lin(rf.fc1, ck, f"{rp}.fc1")
                lin(rf.fc_out, ck, f"{rp}.fc_out")
            se = self.slot_encoder
            for n in ("in_proj1", "in_proj2", "carry_proj", "q_proj", "k_proj", "v_proj", "upd_gate", "upd_fc1", "upd_fc2"):
                lin(getattr(se, n), ck, f"slot_encoder.{n}")
            for n in ("in_norm1", "in_norm2", "slot_norm"):
                norm(getattr(se, n), ck, f"slot_encoder.{n}")
            if save:
                ck.set_numpy("slot_encoder.slot_init", se.slot_init.detach().float().cpu().numpy())
                ck.set_numpy("slot_encoder.pos_queries", se.pos_queries.detach().float().cpu().numpy())
                loaded += 2
            else:
                se.slot_init.data.copy_(torch.from_numpy(ck.get_numpy("slot_encoder.slot_init")))
                se.pos_queries.data.copy_(torch.from_numpy(ck.get_numpy("slot_encoder.pos_queries")))
                loaded += 2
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
            return loaded, skipped

        def load_nrub(self, path: str | Path, partial: bool = False) -> NrubCheckpoint:
            ck = NrubCheckpoint(path)
            loaded, skipped = self._sync_nrub(ck, save=False, partial=partial)
            if partial:
                print(f"[init] partial warm-start from {path}: loaded={loaded} skipped_new={skipped}", flush=True)
            return ck

        def save_nrub(self, template_ck: NrubCheckpoint, out_path: str | Path) -> None:
            self._sync_nrub(template_ck, save=True)
            template_ck.save(out_path)
            meta_path = Path(out_path).with_suffix(".meta.json")
            meta = {
                "milestone": "M142-p3a-p3c2" if (self.depth_looped_v2_passes > 0 or self.pose_two_pass or self.slot_encoder.d64_zbuf or self.slot_encoder.mass_gated_slots or self.bidir_pres_drop) else "M142-2a",
                "version": 1,
                "metric": "voe_3d_pred_err",
                "control": "ctrl_6d_depth_warped_copy_last",
                "depth_hw": DEPTH_HW,
                "grid": [GRID_H, GRID_W],
                "patch_dim": PATCH_DIM,
                "num_slots": NUM_SLOTS,
                "slot_dim": SLOT_DIM,
                "spatial_demean": bool(self.slot_encoder.spatial_demean),
                "null_sink_bias": self.slot_encoder.null_sink_bias,
                "qk_norm_tau": self.slot_encoder.qk_norm_tau,
                "d64_zbuf": bool(self.slot_encoder.d64_zbuf),
                "mass_gated_slots": bool(self.slot_encoder.mass_gated_slots),
                "bidir_pres_drop": bool(self.bidir_pres_drop),
                "depth_looped_v2_passes": int(self.depth_looped_v2_passes),
                "pose_two_pass": bool(self.pose_two_pass),
                "params": sum(p.numel() for p in self.parameters()),
            }
            meta_path.write_text(json.dumps(meta, indent=2))

        def step_persistent(self, tap, prev_tap, prior, use_hr: bool = True, detach_pose_slots: bool = False):
            st, pose_t, _p1, d64, s64 = self.step_persistent_with_coarse(tap, prev_tap, prior, use_hr, detach_pose_slots)
            return st, pose_t, d64, s64

        def step_persistent_with_coarse(self, tap, prev_tap, prior, use_hr: bool = True, detach_pose_slots: bool = False):
            s1, s2, s3 = tap
            b, c, h, w = s3.shape
            d64, s64, d16, s16, h_next = self.depth_head(s1, s2, s3, prior["h"] if prior else None)
            if prev_tap is not None:
                pose_t, pose_coarse = self.pose_head.forward_with_coarse(prev_tap, tap, d16, d64, use_highres=use_hr)
            else:
                pose_t = torch.zeros(b, POSE_DIM, device=s3.device, dtype=s3.dtype)
                pose_t[:, 6] = 0.85
                pose_coarse = pose_t
            trans_t, rot_w, focal_t = pose_t[:, 0:3], pose_t[:, 3:6], pose_t[:, 6:7]
            patches_tok = s3.flatten(2).transpose(1, 2)
            d16_tok = d16.flatten(2).transpose(1, 2)
            s16_tok = s16.flatten(2).transpose(1, 2)
            rot_d = rodrigues_so3(rot_w) if prior is not None else None
            pose_t2s = (
                ((trans_t.detach(), rot_d.detach()) if detach_pose_slots else (trans_t, rot_d))
                if rot_d is not None
                else None
            )
            obs_slots, obs_xyz, obs_masks, obs_sink_mask, obs_masks_full = self.slot_encoder.bind_3d_slots(
                patches_tok, d16_tok, s16_tok, prior["slots"] if prior else None,
                focal_t.detach() if detach_pose_slots else focal_t, self.c12,
                pose_t2s=pose_t2s, d64_map=d64,
            )
            obs_mass = obs_masks.mean(dim=2, keepdim=True)
            w_pool = obs_masks / (obs_masks.sum(dim=2, keepdim=True) + 1e-5)
            obs_app = w_pool @ patches_tok
            if prior is not None:
                prev_xyz_in_cur = (prior["xyz"] - trans_t.unsqueeze(1)) @ rot_d
                prev_vel_in_cur = prior["vel"] @ rot_d
                coast_xyz = prev_xyz_in_cur + prev_vel_in_cur
                zc = coast_xyz[:, :, 2:3].clamp(0.05, 25.0)
                f_px = focal_t.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
                u_c = coast_xyz[:, :, 0:1] / zc * f_px + (GRID_W - 1.0) * 0.5
                v_c = coast_xyz[:, :, 1:2] / zc * f_px + (GRID_H - 1.0) * 0.5
                if self.slot_encoder.d64_zbuf:
                    f_px64 = focal_t.clamp(0.35, 3.0).view(b, 1, 1) * float(DEPTH_HW)
                    c64 = (DEPTH_HW - 1.0) * 0.5
                    u_c64 = coast_xyz[:, :, 0:1] / zc * f_px64 + c64
                    v_c64 = coast_xyz[:, :, 1:2] / zc * f_px64 + c64
                    d_surf, _ = sample_scalar_map_bilinear(d64, u_c64, v_c64)
                    in_fr = ((u_c >= 0.0) & (u_c <= GRID_W - 1.0) & (v_c >= 0.0) & (v_c <= GRID_H - 1.0)).float()
                else:
                    d_surf, in_fr = sample_scalar_map_bilinear(d16, u_c, v_c)
                d_coast = zc.reciprocal()
                occ_s = torch.sigmoid((d_surf - d_coast) / (d_surf + d_coast + 1e-5) * 10.0 - 0.5) * in_fr
                if self.slot_encoder.null_sink_bias is not None:
                    mass_ok = torch.sigmoid((obs_mass - 0.002) * 500.0)
                    safe_obs_xyz = obs_xyz * mass_ok + coast_xyz * (1.0 - mass_ok)
                    safe_obs_app = obs_app * mass_ok + prior["slot_app"] * (1.0 - mass_ok)
                else:
                    safe_obs_xyz = obs_xyz
                    safe_obs_app = obs_app
                slot_l1 = (obs_slots - prior["slots"]).abs().mean(dim=2, keepdim=True)
                xyz_dist = torch.sqrt(((safe_obs_xyz - coast_xyz) ** 2).sum(dim=2, keepdim=True) + 1e-6)
                d16_mean = d16.mean(dim=(2, 3), keepdim=True).squeeze(-1).expand(b, NUM_SLOTS, 1)
                gate_in = torch.cat([obs_slots, prior["slots"], obs_mass, prior["pres"], occ_s, slot_l1, xyz_dist, prior["rad"], d16_mean], dim=2)
                learned_vis = torch.sigmoid(self.vis_gate_head(gate_in))
                if self.slot_encoder.mass_gated_slots:
                    unocc_floor = in_fr * (1.0 - occ_s) * 0.55 * (obs_mass / (obs_mass + 0.004))
                else:
                    unocc_floor = in_fr * (1.0 - occ_s) * 0.55
                vis_fg = torch.maximum(learned_vis * (1.0 - occ_s), unocc_floor).clamp(0.0, 1.0)
                vis_bg = (learned_vis * 0.5 + 0.5).clamp(0.5, 1.0)
                vis = torch.cat([vis_fg[:, :FG_SLOTS], vis_bg[:, FG_SLOTS:]], dim=1)
                iv = 1.0 - vis
                slots = obs_slots * vis + prior["slots"] * iv
                slot_app = safe_obs_app * vis + prior["slot_app"] * iv
                xyz = safe_obs_xyz * vis + coast_xyz * iv
                obs_vel = safe_obs_xyz - prev_xyz_in_cur
                vel = (prev_vel_in_cur * 0.35 + obs_vel * 0.65) * vis + (prev_vel_in_cur * 0.95) * iv
                prior_pres = prior["pres"]
            else:
                slots, slot_app, xyz = obs_slots, obs_app, obs_xyz
                safe_obs_xyz = obs_xyz
                vel = torch.zeros_like(obs_xyz)
                learned_vis = torch.ones_like(obs_mass)
                occ_s = torch.zeros_like(obs_mass)
                prior_pres = (
                    torch.sigmoid((obs_mass - 0.004) * 500.0)
                    if self.slot_encoder.null_sink_bias is not None
                    else torch.sigmoid((obs_mass - 0.015) * 150.0)
                )
            rad = F.softplus(self.radius_head(slots)).clamp(0.05, 5.0)
            pres = torch.sigmoid(self.presence_head(torch.cat([slots, obs_mass, learned_vis, occ_s, prior_pres], dim=2)))
            st = {
                "slots": slots, "obs_slots": obs_slots, "slot_app": slot_app, "xyz": xyz, "obs_xyz": obs_xyz, "safe_obs_xyz": safe_obs_xyz,
                "obs_masks": obs_masks, "obs_sink_mask": obs_sink_mask, "obs_masks_full": obs_masks_full, "obs_app": obs_app, "obs_mass": obs_mass,
                "learned_vis": learned_vis, "prior_pres": prior_pres,
                "vel": vel, "rad": rad, "pres": pres, "occ": occ_s, "h": h_next, "d16": d16, "s16": s16, "d64": d64, "s64": s64,
            }
            return st, pose_t, pose_coarse, d64, s64

        def predict_next(self, slot_w, xyz_w, vel_w, pose_w, next_pose_t, prev_d16, d16, s16, slot_app, cur_map, p1_map, p2_map, prev_d64=None, s64=None):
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
            if self.slot_encoder.d64_zbuf and prev_d64 is not None and s64 is not None:
                clr_d_map, clr_s_map, clr_hw = prev_d64, s64, DEPTH_HW
            else:
                clr_d_map, clr_s_map, clr_hw = prev_d16, s16, GRID_H
            f_px = nf.clamp(0.35, 3.0).view(b, 1, 1) * float(clr_hw)
            cx, cy = (clr_hw - 1.0) * 0.5, (clr_hw - 1.0) * 0.5
            def proj_clr(pts):
                pz = pts[:, :, 2:3].clamp(0.05, 25.0)
                u = pts[:, :, 0:1] / pz * f_px + cx
                v = pts[:, :, 1:2] / pz * f_px + cy
                ds, ifr = sample_scalar_map_bilinear(clr_d_map, u, v)
                sa, _ = sample_scalar_map_bilinear(clr_s_map, u, v)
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
        """Exact mirror of `dorsal_3d.rs::ssi_depth_and_grad_loss` (per-sample valid gate)."""
        eps = 1e-5
        m_raw = mask.clamp(0.0, 1.0)
        raw_sum = m_raw.sum(dim=(2, 3), keepdim=True)
        sample_valid = (raw_sum > 1.0).float()
        m = m_raw * sample_valid
        inv_valid = 1.0 - sample_valid
        safe_denom = raw_sum * sample_valid + inv_valid

        p_med = (pred * m).sum(dim=(2, 3), keepdim=True) / safe_denom
        g_med = (gt * m).sum(dim=(2, 3), keepdim=True) / safe_denom
        p_scale = ((pred - p_med).abs() * m).sum(dim=(2, 3), keepdim=True) / safe_denom + inv_valid + eps
        g_scale = ((gt - g_med).abs() * m).sum(dim=(2, 3), keepdim=True) / safe_denom + inv_valid + eps
        pn = (pred - p_med) / p_scale
        gn = (gt - g_med) / g_scale

        l1_per = ((pn - gn).abs() * m).sum(dim=(2, 3), keepdim=True) / safe_denom
        valid_count = sample_valid.sum().clamp_min(1.0)
        l1 = (l1_per * sample_valid).sum() / valid_count

        dx_p = pn[:, :, :, 1:] - pn[:, :, :, :-1]
        dx_g = gn[:, :, :, 1:] - gn[:, :, :, :-1]
        mx = m[:, :, :, 1:] * m[:, :, :, :-1]
        mx_sum = mx.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        l_gx = (((dx_p - dx_g).abs() * mx).sum(dim=(2, 3), keepdim=True) / mx_sum * sample_valid).sum() / valid_count

        dy_p = pn[:, :, 1:, :] - pn[:, :, :-1, :]
        dy_g = gn[:, :, 1:, :] - gn[:, :, :-1, :]
        my = m[:, :, 1:, :] * m[:, :, :-1, :]
        my_sum = my.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        l_gy = (((dy_p - dy_g).abs() * my).sum(dim=(2, 3), keepdim=True) / my_sum * sample_valid).sum() / valid_count
        return l1 + 0.5 * (l_gx + l_gy)

    def monodepth2_scsfm_reproj_loss(
        prev_map: torch.Tensor,
        cur_map: torch.Tensor,
        next_map: torch.Tensor,
        cur_d16: torch.Tensor,
        prev_d16: torch.Tensor,
        next_d16: torch.Tensor,
        pose_prev_to_cur: torch.Tensor,
        pose_cur_to_next: torch.Tensor,
    ) -> torch.Tensor:
        """Exact mirror of `dorsal_3d.rs::monodepth2_scsfm_reproj_loss`."""
        focal = pose_cur_to_next[:, 6:7]
        r_c2p = rodrigues_so3(pose_prev_to_cur[:, 3:6])
        t_c2p = pose_prev_to_cur[:, 0:3]
        w_p2c, vm_p, pz_p = pinhole_warp_3d(prev_map, cur_d16, r_c2p, t_c2p, focal)
        d_pw, _, _ = pinhole_warp_3d(prev_d16, cur_d16, r_c2p, t_c2p, focal)

        r_c2n, t_c2n = se3_inverse_batched(pose_cur_to_next[:, 0:3], pose_cur_to_next[:, 3:6])
        w_n2c, vm_n, pz_n = pinhole_warp_3d(next_map, cur_d16, r_c2n, t_c2n, focal)
        d_nw, _, _ = pinhole_warp_3d(next_d16, cur_d16, r_c2n, t_c2n, focal)

        zp_s = d_pw.clamp(0.04, 20.0).reciprocal()
        zn_s = d_nw.clamp(0.04, 20.0).reciprocal()
        gc_p = torch.exp(-(pz_p - zp_s).abs() / (zp_s + 1e-3))
        gc_n = torch.exp(-(pz_n - zn_s).abs() / (zn_s + 1e-3))

        e_p = (w_p2c - cur_map).abs().mean(dim=1, keepdim=True)
        e_n = (w_n2c - cur_map).abs().mean(dim=1, keepdim=True)
        e_id_p = (prev_map - cur_map).abs().mean(dim=1, keepdim=True)
        e_id_n = (next_map - cur_map).abs().mean(dim=1, keepdim=True)

        min_warp = torch.minimum(e_p, e_n)
        min_id = torch.minimum(e_id_p, e_id_n)
        auto_mask = (min_id > min_warp).float()
        valid = torch.maximum(vm_p * gc_p, vm_n * gc_n)
        w_eff = valid * auto_mask

        d_gx = (cur_d16[:, :, :, 1:] - cur_d16[:, :, :, :-1]).abs().mean()
        d_gy = (cur_d16[:, :, 1:, :] - cur_d16[:, :, :-1, :]).abs().mean()
        reproj = (min_warp * w_eff).sum() / (w_eff.sum() + 1e-4)
        return reproj + 0.05 * (d_gx + d_gy)

    def uncollapse_slots(model: Dorsal3dPhysicsWorldModel) -> None:
        """Full clean re-init of `slot_encoder` (preserves pretrained `depth_head` & `pose_head`)."""
        se = model.slot_encoder
        with torch.no_grad():
            g = torch.Generator(device=se.slot_init.device).manual_seed(13910)
            for mod in (se.in_proj1, se.in_proj2, se.k_proj, se.v_proj, se.q_proj, se.upd_fc1, se.upd_fc2):
                nn.init.xavier_uniform_(mod.weight, generator=g)
                if mod.bias is not None:
                    mod.bias.data.zero_()
            # Sharpen Q/K projections for healthy initial softmax temperature.
            se.q_proj.weight.data.mul_(2.0)
            se.k_proj.weight.data.mul_(2.0)
            # Identity-preserving update gate (bias=-1.0 => g~=0.27) and carry projection.
            nn.init.xavier_uniform_(se.upd_gate.weight, generator=g)
            if se.upd_gate.bias is not None:
                se.upd_gate.bias.data.fill_(-1.0)
            eye = torch.eye(SLOT_DIM, device=se.carry_proj.weight.device, dtype=torch.float32)
            noise = torch.randn(SLOT_DIM, SLOT_DIM, generator=g, device=se.carry_proj.weight.device, dtype=torch.float32)
            se.carry_proj.weight.data.copy_((0.85 * eye + 0.02 * noise).to(se.carry_proj.weight.dtype))
            if se.carry_proj.bias is not None:
                se.carry_proj.bias.data.zero_()
            for ln in (se.in_norm1, se.in_norm2, se.slot_norm):
                ln.weight.data.fill_(1.0)
                ln.bias.data.zero_()
            # Orthogonalize slot_init[0] rows and scale so per-slot std == 0.50.
            q_mat = torch.empty(NUM_SLOTS, SLOT_DIM, device=se.slot_init.device, dtype=torch.float32)
            nn.init.orthogonal_(q_mat, gain=1.0, generator=g)
            q_mat = q_mat * (math.sqrt(float(SLOT_DIM)) * 0.5)
            se.slot_init.data[0].copy_(q_mat.to(se.slot_init.dtype))
            # Recalibrate downstream slot-head biases & damp fine_head bypass.
            if model.presence_head.bias is not None:
                model.presence_head.bias.data.fill_(0.0)
            if model.pres_pred_head.bias is not None:
                model.pres_pred_head.bias.data.fill_(0.0)
            if model.radius_head.bias is not None:
                model.radius_head.bias.data.fill_(-0.5)
            if model.vis_gate_head.bias is not None:
                model.vis_gate_head.bias.data.fill_(0.5)
            model.patch_dynamics.fine_head.weight.data.mul_(0.5)
            # Log quick sanity stats.
            rows = F.normalize(se.slot_init.data[0].float(), dim=-1)
            cos = (rows @ rows.T)
            off = cos[~torch.eye(NUM_SLOTS, dtype=torch.bool, device=cos.device)]
            print(
                f"[uncollapse] full slot_encoder re-init: slot_init std={float(se.slot_init.data[0].float().std()):.4f} "
                f"max_offdiag_cos={float(off.abs().max()):.4f} "
                f"q_norm={float(se.q_proj.weight.data.float().norm()):.2f} "
                f"k_norm={float(se.k_proj.weight.data.float().norm()):.2f} "
                f"upd_gate_b={float(se.upd_gate.bias.data.mean().item()):.2f} "
                f"vis_gate_b={float(model.vis_gate_head.bias.data.item()):.2f} "
                f"pres_b={float(model.presence_head.bias.data.item()):.2f} "
                f"pres_pred_b={float(model.pres_pred_head.bias.data.item()):.2f} "
                f"rad_b={float(model.radius_head.bias.data.item()):.2f} "
                f"fine_norm={float(model.patch_dynamics.fine_head.weight.data.float().norm()):.2f}",
                flush=True,
            )

    def run_parity_check(
        vis: FrozenVisionPyramid,
        model: Dorsal3dPhysicsWorldModel,
        clip_path: str,
        dev: torch.device,
        rgb_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        rgb_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        item = load_m36d_clip(
            clip_path,
            SEQ_LEN,
            deterministic=True,
            allow_roll_aug=False,
            rgb_mean=rgb_mean,
            rgb_std=rgb_std,
        )
        if item is None:
            raise RuntimeError(f"failed to load parity clip: {clip_path}")
        rgb = torch.from_numpy(item["rgb"]).unsqueeze(0).to(dev)
        prev_matmul_tf32 = None
        prev_cudnn_tf32 = None
        prev_fp32_prec = None
        prev_cudnn_bench = None
        prev_cudnn_det = None
        if dev.type == "cuda":
            prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            prev_fp32_prec = torch.get_float32_matmul_precision()
            prev_cudnn_bench = torch.backends.cudnn.benchmark
            prev_cudnn_det = torch.backends.cudnn.deterministic
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        try:
            with torch.no_grad():
                s1, s2, s3 = vis.forward_dorsal_pyramid(rgb.view(SEQ_LEN, 3, 256, 256))
                taps = [(s1[i : i + 1], s2[i : i + 1], s3[i : i + 1]) for i in range(SEQ_LEN)]
                states, poses, d64s = [], [], []
                for i in range(SEQ_LEN):
                    st, pt, d64, _ = model.step_persistent(taps[i], taps[i - 1] if i > 0 else None, states[i - 1] if i > 0 else None, use_hr=(i > 0))
                    states.append(st)
                    poses.append(pt)
                    d64s.append(d64)
                sw = torch.cat([states[i]["slots"].unsqueeze(1) for i in range(WINDOW_FRAMES)], 1)
                xw = torch.cat([states[i]["xyz"].unsqueeze(1) for i in range(WINDOW_FRAMES)], 1)
                vw = torch.cat([states[i]["vel"].unsqueeze(1) for i in range(WINDOW_FRAMES)], 1)
                pw = torch.cat([poses[i].unsqueeze(1) for i in range(WINDOW_FRAMES)], 1)
                ps, px, pp, pm8, vm8 = model.predict_next(
                    sw, xw, vw, pw, poses[8],
                    states[7]["d16"], states[8]["d16"], states[8]["s16"],
                    states[7]["slot_app"], taps[7][2], taps[6][2], taps[5][2],
                    prev_d64=states[7]["d64"], s64=states[8]["s64"],
                )
                stats = {
                    "clip": Path(clip_path).name,
                    "s1_mean": float(s1.mean()), "s1_std": float(s1.std(unbiased=False)), "s1_abs_max": float(s1.abs().max()),
                    "s2_mean": float(s2.mean()), "s2_std": float(s2.std(unbiased=False)),
                    "s3_mean": float(s3.mean()), "s3_std": float(s3.std(unbiased=False)), "s3_0_0_0": float(s3[0, 0, 0, 0]),
                    "d64_t8_mean": float(d64s[8].mean()), "d64_t8_std": float(d64s[8].std(unbiased=False)), "d64_t8_0": float(d64s[8][0, 0, 0, 0]),
                    "d16_t8_mean": float(states[8]["d16"].mean()), "s16_t8_mean": float(states[8]["s16"].mean()),
                    "pose_t8": [float(x) for x in poses[8][0].cpu().tolist()],
                    "slot_t8_mean": float(states[8]["slots"].mean()), "xyz_t8_mean": float(states[8]["xyz"].mean()),
                    "pm8_mean": float(pm8.mean()), "pm8_std": float(pm8.std(unbiased=False)), "vm8_sum": float(vm8.sum()),
                    "ps8_mean": float(ps.mean()), "px8_mean": float(px.mean()), "pp8_mean": float(pp.mean()),
                    "l1_t8_frustum": float(
                        ((pm8 - taps[8][2]).abs().mean(dim=1, keepdim=True) * vm8).sum() / vm8.sum().clamp_min(1.0)
                    ),
                }
                print("[parity]", json.dumps(stats, indent=2), flush=True)
        finally:
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = bool(prev_matmul_tf32)
                torch.backends.cudnn.allow_tf32 = bool(prev_cudnn_tf32)
                if prev_fp32_prec is not None:
                    torch.set_float32_matmul_precision(prev_fp32_prec)
                torch.backends.cudnn.benchmark = bool(prev_cudnn_bench)
                torch.backends.cudnn.deterministic = bool(prev_cudnn_det)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-ckpt", required=True)
    ap.add_argument("--dorsal-ckpt", required=True)
    ap.add_argument("--template-ckpt", default="", help="Optional separate NRUB template path for saving new architectures")
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebound-weight", type=float, default=0.0, help="0.0 = pure bottom-up photorealistic prediction")
    ap.add_argument("--cf-weight", type=float, default=0.35, help="Gentle foreground counterfactual margin weight")
    ap.add_argument("--metric-depth-weight", type=float, default=0.35, help="Weight on metric-only log_l1 depth scale anchor inside l_depth")
    ap.add_argument("--slot-discovery", action="store_true", help="Enable pure self-supervised 3D slot-discovery losses (L1-L5)")
    ap.add_argument("--spatial-demean", action="store_true", help="Subtract per-frame spatial mean from patches entering DorsalSlotEncoder3D")
    ap.add_argument("--null-sink-bias", type=float, default=None, help="Constant R-216 NullSink logit bias appended before slot softmax (e.g. 2.5)")
    ap.add_argument("--qk-norm-tau", type=float, default=None, help="L2-normalize Q and K in bind_3d_slots and scale cosine dot product by tau (e.g. 20.0)")
    ap.add_argument("--d64-zbuf", action="store_true", help="Sample ray-aligned z-buffer, slot centroid, and contact depth on d64/s64")
    ap.add_argument("--mass-gated-slots", action="store_true", help="Gate slot GRU updates and unocc_floor by active mass m/(m+0.004)")
    ap.add_argument("--bidir-pres-drop", action="store_true", help="Record symmetric bidirectional pres_drop in exported .meta.json")
    ap.add_argument("--depth-looped-v2", type=int, default=0, help="Looped ConvNeXtV2Block passes in DorsalDepthHead (0=legacy dilated)")
    ap.add_argument("--pose-two-pass", action="store_true", help="Enable 2-pass coarse-to-fine 3D-warped residual pose head")
    ap.add_argument("--pose-refine-only", action="store_true", help="Freeze 100% of base trunk and train only pose_head.refine on pose-labeled clips")
    ap.add_argument("--multi-stride-pose", action="store_true", help="Add dt=2/dt=3 pose + dt=2 reprojection supervision")
    ap.add_argument("--photoreal-ratio", type=float, default=None, help="Mix ratio of photoreal clips (e.g. 0.85 = 85% photoreal / 15% primitive)")
    ap.add_argument("--bar-aug-prob", type=float, default=0.0, help="Static-camera 3D-consistent thin vertical bar occluder aug probability")
    ap.add_argument("--allow-stride2", action="store_true", help="Randomly subsample stride=2 on shards with >=24 frames")
    ap.add_argument("--sink-band-weight", type=float, default=0.25, help="Penalty weight keeping mean NullSink mass inside [0.15, 0.80]")
    ap.add_argument("--align-obs-targets", action="store_true", help="Supervise slot_l/pres_l/L4 directly toward unblended obs_slots/obs_pres matching dorsal_3d.rs")
    ap.add_argument("--uncollapse-slots", action="store_true", help="One-shot symmetry break for collapsed Slot Attention weights")
    ap.add_argument("--geom-lr-scale", type=float, default=None, help="LR multiplier for depth_head/pose_head (default 0.3 with --slot-discovery else 1.0)")
    ap.add_argument("--new-arch-lr-scale", type=float, default=0.50, help="LR multiplier for newly added arch heads (s3_loop_v2, pose_head.refine)")
    ap.add_argument("--ms-pose-weight", type=float, default=0.35, help="Loss weight on multi-stride dt=2/dt=3 pose supervision")
    ap.add_argument("--slot-lr-scale", type=float, default=None, help="LR multiplier for slot_encoder/vis_gate_head (default 0.20 with --slot-discovery else 1.0)")
    ap.add_argument("--pres-lr-scale", type=float, default=1.0, help="LR multiplier for presence_head/pres_pred_head (default 1.0)")
    ap.add_argument("--warmup-steps", type=int, default=100, help="Linear LR warmup steps (0.1*lr -> lr)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on total optimizer steps (0 = full epochs)")
    ap.add_argument("--roll-prob", type=float, default=0.5, help="Probability of SE(3)-covariant in-plane ±45° roll augmentation")
    ap.add_argument("--no-roll-aug", action="store_true", help="Disable SE(3)-covariant in-plane ±45° roll augmentation")
    ap.add_argument("--mirror-dir", default="", help="Optional Google Drive dir to mirror per-epoch & best .bpk checkpoints")
    ap.add_argument("--parity-clip", default="", help="Optional .m36d clip path to run FP32 forward parity summary and exit")
    ap.add_argument("--photoreal-only", action="store_true", help="Train only on photorealistic sources (movi/clevrer/tartanair/pointodyssey)")
    ap.add_argument("--verify-export-only", action="store_true")
    args = ap.parse_args()

    if torch is None:
        raise RuntimeError("PyTorch is required to run training")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    print(f"[init] device={dev} amp={args.amp} bs={args.batch_size} epochs={args.epochs} lr={args.lr} warmup={args.warmup_steps} cf={args.cf_weight} metric_depth_weight={args.metric_depth_weight} rebound={args.rebound_weight} spatial_demean={args.spatial_demean} null_sink_bias={args.null_sink_bias} qk_norm_tau={args.qk_norm_tau} sink_band_weight={args.sink_band_weight}", flush=True)

    vis_meta_p = Path(args.vis_ckpt).with_suffix(".meta.json")
    vis_arch_cfg = None
    vis_rgb_mean = (0.485, 0.456, 0.406)
    vis_rgb_std = (0.229, 0.224, 0.225)
    if vis_meta_p.is_file():
        vis_meta = json.loads(vis_meta_p.read_text())
        if isinstance(vis_meta.get("arch_cfg"), dict):
            vis_arch_cfg = vis_meta["arch_cfg"]
        if isinstance(vis_meta.get("rgb_mean"), list) and isinstance(vis_meta.get("rgb_std"), list):
            vis_rgb_mean = tuple(float(x) for x in vis_meta["rgb_mean"][:3])
            vis_rgb_std = tuple(float(x) for x in vis_meta["rgb_std"][:3])
    vis = FrozenVisionPyramid(arch_cfg=vis_arch_cfg).to(dev).eval()
    print(
        f"[init] vision arch_cfg: convnext_blocks={list(vis_arch_cfg.get('convnext_blocks', [2,3,4])) if vis_arch_cfg else [2,3,4]} "
        f"repeats={list(vis_arch_cfg.get('convnext_repeats', [1,1,1])) if vis_arch_cfg else [1,1,1]} "
        f"v2={bool(vis_arch_cfg.get('convnext_v2', False)) if vis_arch_cfg else False} "
        f"d={vis.ijepa_d_model} h={vis.ijepa_n_heads} L={vis.ijepa_n_layers} ff={vis.ijepa_d_ff} "
        f"rgb_mean={vis_rgb_mean} rgb_std={vis_rgb_std}",
        flush=True,
    )
    vis.load_nrub(args.vis_ckpt)
    for p in vis.parameters():
        p.requires_grad_(False)

    model = Dorsal3dPhysicsWorldModel(
        spatial_demean=args.spatial_demean,
        null_sink_bias=args.null_sink_bias,
        qk_norm_tau=args.qk_norm_tau,
        d64_zbuf=args.d64_zbuf,
        mass_gated_slots=args.mass_gated_slots,
        bidir_pres_drop=args.bidir_pres_drop,
        depth_looped_v2_passes=args.depth_looped_v2,
        pose_two_pass=args.pose_two_pass,
    ).to(dev)
    if args.template_ckpt:
        tpl_ck = NrubCheckpoint(args.template_ckpt)
        model.load_nrub(args.dorsal_ckpt, partial=True)
    else:
        tpl_ck = model.load_nrub(args.dorsal_ckpt)
    print(f"[init] loaded {sum(p.numel() for p in model.parameters())} dorsal params from {args.dorsal_ckpt} (tpl={args.template_ckpt or 'same'})", flush=True)
    print(
        f"[init] p3a/p3c2: d64_zbuf={args.d64_zbuf} mass_gated={args.mass_gated_slots} bidir_pres={args.bidir_pres_drop} "
        f"depth_looped_v2={args.depth_looped_v2} pose_two_pass={args.pose_two_pass} multi_stride={args.multi_stride_pose} "
        f"photoreal_ratio={args.photoreal_ratio} bar_aug={args.bar_aug_prob} stride2={args.allow_stride2}",
        flush=True,
    )

    geom_lr_scale = args.geom_lr_scale if args.geom_lr_scale is not None else (0.3 if args.slot_discovery else 1.0)
    slot_lr_scale = args.slot_lr_scale if args.slot_lr_scale is not None else (0.20 if args.slot_discovery else 1.0)
    pres_lr_scale = float(args.pres_lr_scale)
    print(
        f"[init] slot_discovery={args.slot_discovery} align_obs_targets={args.align_obs_targets} "
        f"uncollapse_slots={args.uncollapse_slots} geom_lr_scale={geom_lr_scale} slot_lr_scale={slot_lr_scale} pres_lr_scale={pres_lr_scale} roll_prob={args.roll_prob}",
        flush=True,
    )

    if args.verify_export_only:
        model.save_nrub(tpl_ck, args.out_ckpt)
        b_in = Path(args.dorsal_ckpt).read_bytes()
        b_out = Path(args.out_ckpt).read_bytes()
        print(f"[verify] round-trip exact match: {b_in == b_out} ({len(b_out)} bytes)", flush=True)
        return

    if args.parity_clip:
        model.eval()
        run_parity_check(vis, model, args.parity_clip, dev, rgb_mean=vis_rgb_mean, rgb_std=vis_rgb_std)
        return

    if args.uncollapse_slots:
        uncollapse_slots(model)

    mirror_dir = Path(args.mirror_dir) if args.mirror_dir else None
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    ds = M36dDataset(
        args.train_dir,
        SEQ_LEN,
        photoreal_only=args.photoreal_only,
        photoreal_ratio=args.photoreal_ratio,
        pose_only=args.pose_refine_only,
        allow_roll_aug=not args.no_roll_aug,
        roll_prob=args.roll_prob,
        bar_aug_prob=args.bar_aug_prob,
        allow_stride2=args.allow_stride2,
        rgb_mean=vis_rgb_mean,
        rgb_std=vis_rgb_std,
    )
    print(f"[data] clips={len(ds)} (photo={len(ds.photoreal_files)}, prim={len(ds.primitive_files)}, prim_draw={ds._n_prim_draw}) photoreal_only={args.photoreal_only} photoreal_ratio={args.photoreal_ratio} bar_aug={args.bar_aug_prob} roll_aug={not args.no_roll_aug} roll_prob={args.roll_prob}", flush=True)
    dl_kwargs = dict(batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0))
    if args.workers > 0:
        dl_kwargs["prefetch_factor"] = 4
    dl = DataLoader(ds, **dl_kwargs)
    new_arch_decay, new_arch_nowd, geom_params, slot_nowd_params, slot_params, pres_params, main_params = [], [], [], [], [], [], []
    trainable_params = []
    if args.pose_refine_only:
        if model.pose_head.refine is None:
            raise RuntimeError("--pose-refine-only requires --pose-two-pass")
        nn.init.normal_(model.pose_head.refine.fc_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(model.pose_head.refine.fc_out.bias)
        for pname, param in model.named_parameters():
            is_rf = pname.startswith("pose_head.refine.")
            param.requires_grad = is_rf
            if is_rf:
                trainable_params.append(param)
                if param.ndim > 1:
                    new_arch_decay.append(param)
                else:
                    new_arch_nowd.append(param)
        opt_groups = []
        if new_arch_decay:
            opt_groups.append({"params": new_arch_decay, "lr": args.lr, "lr_scale": 1.0, "weight_decay": 1e-4})
        if new_arch_nowd:
            opt_groups.append({"params": new_arch_nowd, "lr": args.lr, "lr_scale": 1.0, "weight_decay": 0.0})
        opt = torch.optim.AdamW(opt_groups)
        n_train = sum(p.numel() for p in trainable_params)
        print(
            f"[opt] pose_refine_only=True trainable_params={n_train} "
            f"new_arch_decay={len(new_arch_decay)} (wd=1e-4) "
            f"new_arch_nowd={len(new_arch_nowd)} (wd=0.0) lr={args.lr}",
            flush=True,
        )
    else:
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if pname.startswith(("depth_head.s3_loop_v2.", "pose_head.refine.")):
                if param.ndim > 1:
                    new_arch_decay.append(param)
                else:
                    new_arch_nowd.append(param)
            elif pname.startswith(("depth_head.", "pose_head.")):
                geom_params.append(param)
            elif pname.startswith(("slot_encoder.carry_proj.", "vis_gate_head.")):
                slot_nowd_params.append(param)
            elif pname.startswith("slot_encoder."):
                slot_params.append(param)
            elif pname.startswith(("presence_head.", "pres_pred_head.")):
                pres_params.append(param)
            else:
                main_params.append(param)
        opt_groups = [
            {"params": geom_params, "lr": args.lr * geom_lr_scale, "lr_scale": geom_lr_scale, "weight_decay": 1e-2},
            {"params": slot_nowd_params, "lr": args.lr * slot_lr_scale, "lr_scale": slot_lr_scale, "weight_decay": 0.0},
            {"params": slot_params, "lr": args.lr * slot_lr_scale, "lr_scale": slot_lr_scale, "weight_decay": 1e-2},
            {"params": pres_params, "lr": args.lr * pres_lr_scale, "lr_scale": pres_lr_scale, "weight_decay": 1e-2},
            {"params": main_params, "lr": args.lr, "lr_scale": 1.0, "weight_decay": 1e-2},
        ]
        if new_arch_nowd:
            opt_groups.insert(0, {"params": new_arch_nowd, "lr": args.lr * args.new_arch_lr_scale, "lr_scale": args.new_arch_lr_scale, "weight_decay": 0.0})
        if new_arch_decay:
            opt_groups.insert(0, {"params": new_arch_decay, "lr": args.lr * args.new_arch_lr_scale, "lr_scale": args.new_arch_lr_scale, "weight_decay": 1e-2})
        opt = torch.optim.AdamW(opt_groups)
        print(
            f"[opt] new_arch_decay={len(new_arch_decay)} new_arch_nowd={len(new_arch_nowd)} (lr_scale={args.new_arch_lr_scale}) "
            f"geom_tensors={len(geom_params)} (lr_scale={geom_lr_scale}) "
            f"slot_nowd_tensors={len(slot_nowd_params)} (lr_scale={slot_lr_scale}, wd=0.0) "
            f"slot_tensors={len(slot_params)} (lr_scale={slot_lr_scale}) "
            f"pres_tensors={len(pres_params)} (lr_scale={pres_lr_scale}) "
            f"main_tensors={len(main_params)} (lr_scale=1.0)",
            flush=True,
        )
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * len(dl)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.amp]
    use_amp = args.amp != "fp32" and dev.type == "cuda"

    def set_lr(global_step: int) -> float:
        if args.warmup_steps > 0 and global_step < args.warmup_steps:
            lr_cur = args.lr * (0.1 + 0.9 * (global_step / float(args.warmup_steps)))
        else:
            denom = max(total_steps - args.warmup_steps, 1)
            frac = min(max((global_step - args.warmup_steps) / float(denom), 0.0), 1.0)
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur * pg.get("lr_scale", 1.0)
        return lr_cur

    ys_g = torch.arange(GRID_H, device=dev, dtype=torch.float32) - (GRID_H - 1.0) * 0.5
    xs_g = torch.arange(GRID_W, device=dev, dtype=torch.float32) - (GRID_W - 1.0) * 0.5
    dy_g, dx_g = torch.meshgrid(ys_g, xs_g, indexing="ij")
    dx_flat_g = dx_g.reshape(1, NUM_PATCHES, 1)
    dy_flat_g = dy_g.reshape(1, NUM_PATCHES, 1)
    log_num_slots = math.log(float(NUM_SLOTS))
    fg_slot_mask = torch.zeros(1, NUM_SLOTS, 1, device=dev, dtype=torch.float32)
    fg_slot_mask[:, :FG_SLOTS, :] = 1.0
    off_diag_slot_mask = 1.0 - torch.eye(NUM_SLOTS, device=dev, dtype=torch.float32).unsqueeze(0)

    def mirror_file(src: Path) -> None:
        if mirror_dir is None or not src.is_file():
            return
        dst = mirror_dir / src.name
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        meta_src = src.with_suffix(".meta.json")
        if meta_src.is_file():
            shutil.copy2(meta_src, mirror_dir / meta_src.name)

    t0 = time.time()
    best_ema = float("inf")
    ema = None
    global_step = 0
    done = False
    for ep in range(args.epochs):
        if done:
            break
        model.train()
        for step, batch in enumerate(dl):
            if args.max_steps > 0 and global_step >= args.max_steps:
                done = True
                break
            lr_cur = set_lr(global_step)
            rgb = batch["rgb"].to(dev, non_blocking=True)  # [B, T, 3, 256, 256]
            b, t_len = rgb.shape[0], rgb.shape[1]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                s1, s2, s3 = vis.forward_dorsal_pyramid(rgb.view(b * t_len, 3, 256, 256))
            s1 = s1.float().view(b, t_len, 96, 64, 64)
            s2 = s2.float().view(b, t_len, 192, 32, 32)
            s3 = s3.float().view(b, t_len, PATCH_DIM, GRID_H, GRID_W)
            taps = [(s1[:, i], s2[:, i], s3[:, i]) for i in range(t_len)]

            opt.zero_grad(set_to_none=True)
            use_hr = random.random() >= 0.2
            if args.pose_refine_only:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    depths64_rf, d16s_rf = [], []
                    prev_h_rf = None
                    for i in range(t_len):
                        d64_i, _s64_i, d16_i, _s16_i, prev_h_rf = model.depth_head(
                            taps[i][0], taps[i][1], taps[i][2], prev_h_rf
                        )
                        depths64_rf.append(d64_i)
                        d16s_rf.append(d16_i)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    p0_rf = torch.zeros(b, POSE_DIM, device=dev, dtype=s3.dtype)
                    p0_rf[:, 6] = 0.85
                    poses_rf = [p0_rf]
                    for i in range(1, t_len):
                        pf_i, _ = model.pose_head.forward_with_coarse(
                            taps[i - 1], taps[i], d16s_rf[i], depths64_rf[i],
                            use_highres=use_hr, detach_p1_compose=True,
                        )
                        poses_rf.append(pf_i)
                    p_rev_87_rf, _ = model.pose_head.forward_with_coarse(
                        taps[8], taps[7], d16s_rf[7], depths64_rf[7],
                        use_highres=use_hr, detach_p1_compose=True,
                    )
                    ms_dt2_rf = [
                        model.pose_head.forward_with_coarse(
                            taps[tt - 2], taps[tt], d16s_rf[tt], depths64_rf[tt],
                            use_highres=use_hr, detach_p1_compose=True,
                        )[0]
                        for tt in DT2_TARGETS
                    ]
                    ms_dt3_rf = [
                        model.pose_head.forward_with_coarse(
                            taps[tt - 3], taps[tt], d16s_rf[tt], depths64_rf[tt],
                            use_highres=use_hr, detach_p1_compose=True,
                        )[0]
                        for tt in DT3_TARGETS
                    ]
                gpm = batch["has_pose"].to(dev, non_blocking=True).float().view(b, 1)
                gpm_s = gpm.sum() + 1e-4
                rel_pose_all = batch["rel_pose"].to(dev, non_blocking=True).float()
                rel_valid_all = batch["rel_pose_valid"].to(dev, non_blocking=True).float()
                gp_rev = batch["rel_pose_rev87"].to(dev, non_blocking=True).float()
                rp2_all = batch["rel_pose_dt2"].to(dev, non_blocking=True).float()
                rv2_all = batch["rel_pose_dt2_valid"].to(dev, non_blocking=True).float()
                rp3_all = batch["rel_pose_dt3"].to(dev, non_blocking=True).float()
                rv3_all = batch["rel_pose_dt3_valid"].to(dev, non_blocking=True).float()
                poses_rf_f = [p.float() for p in poses_rf]
                p_rev_87_rf_f = p_rev_87_rf.float()
                d16_rf_f = [d.float() for d in d16s_rf]

                def _pose_smooth_w(pred_p, gt_p, vm):
                    diff = F.smooth_l1_loss(pred_p, gt_p, beta=0.01, reduction="none")
                    et = (diff[:, 0:3].mean(1, keepdim=True) * vm).sum() / gpm_s
                    er = (diff[:, 3:6].mean(1, keepdim=True) * vm).sum() / gpm_s
                    ef = (diff[:, 6:7].mean(1, keepdim=True) * vm).sum() / gpm_s
                    return et * 2.5 + er * 4.0 + ef

                l_dt1 = torch.zeros((), device=dev)
                for i in range(1, t_len):
                    l_dt1 = l_dt1 + _pose_smooth_w(poses_rf_f[i], rel_pose_all[:, i - 1], rel_valid_all[:, i - 1] * gpm)
                l_dt1 = l_dt1 / float(t_len - 1)
                l_rev = _pose_smooth_w(p_rev_87_rf_f, gp_rev, gpm)
                l_dt2 = sum(
                    _pose_smooth_w(pf2.float(), rp2_all[:, ti], rv2_all[:, ti] * gpm)
                    for ti, pf2 in enumerate(ms_dt2_rf)
                ) / float(max(len(ms_dt2_rf), 1))
                l_dt3 = sum(
                    _pose_smooth_w(pf3.float(), rp3_all[:, ti], rv3_all[:, ti] * gpm)
                    for ti, pf3 in enumerate(ms_dt3_rf)
                ) / float(max(len(ms_dt3_rf), 1))
                r_fwd = rodrigues_so3(poses_rf_f[8][:, 3:6])
                r_rev = rodrigues_so3(p_rev_87_rf_f[:, 3:6])
                t_fwd = poses_rf_f[8][:, 0:3]
                t_rev = p_rev_87_rf_f[:, 0:3].unsqueeze(-1)
                eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1, -1)
                l_cyc = (r_fwd @ r_rev - eye3).abs().mean() + ((r_fwd @ t_rev).squeeze(-1) + t_fwd).abs().mean()
                l_rep1 = torch.zeros((), device=dev)
                for t_mid in (7, 8, 9):
                    l_rep1 = l_rep1 + monodepth2_scsfm_reproj_loss(
                        taps[t_mid - 1][2], taps[t_mid][2], taps[t_mid + 1][2],
                        d16_rf_f[t_mid], d16_rf_f[t_mid - 1], d16_rf_f[t_mid + 1],
                        poses_rf_f[t_mid], poses_rf_f[t_mid + 1],
                    )
                l_rep1 = l_rep1 / 3.0
                l_rep2 = (
                    monodepth2_scsfm_reproj_loss(
                        taps[4][2], taps[6][2], taps[8][2],
                        d16_rf_f[6], d16_rf_f[4], d16_rf_f[8],
                        ms_dt2_rf[1].float(), ms_dt2_rf[2].float(),
                    )
                    + monodepth2_scsfm_reproj_loss(
                        taps[7][2], taps[9][2], taps[11][2],
                        d16_rf_f[9], d16_rf_f[7], d16_rf_f[11],
                        ms_dt2_rf[3].float(), ms_dt2_rf[4].float(),
                    )
                ) / 2.0
                l_reproj = l_rep1 + 0.5 * l_rep2
                loss = 1.0 * l_dt1 + 2.0 * l_dt2 + 2.0 * l_dt3 + 0.35 * l_rev + 0.15 * l_cyc + 0.25 * l_reproj
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                global_step += 1

                lv = float(loss.detach().cpu())
                if math.isfinite(lv):
                    ema = lv if ema is None else 0.9 * ema + 0.1 * lv
                if step == 0 or (step + 1) % 25 == 0:
                    w_rf = model.pose_head.refine.fc_out.weight.detach().float()
                    rf_rot_l2 = float(w_rf[0:6, :].norm().cpu())
                    rf_df_l2 = float(w_rf[6:7, :].norm().cpu())
                    print(
                        f"[ep {ep+1}/{args.epochs} step {step+1}/{len(dl)} gs={global_step}] "
                        f"loss={lv:.4f} ema={ema:.4f} dt1={float(l_dt1.detach()):.4f} "
                        f"dt2={float(l_dt2.detach()):.4f} dt3={float(l_dt3.detach()):.4f} "
                        f"rev={float(l_rev.detach()):.4f} reproj={float(l_reproj.detach()):.4f} "
                        f"rf_rot_l2={rf_rot_l2:.4f} rf_df_l2={rf_df_l2:.4f} "
                        f"lr={lr_cur:.2e} t={time.time()-t0:.1f}s",
                        flush=True,
                    )
                    if global_step >= 50 and ema is not None and ema < best_ema:
                        best_ema = ema
                        model.save_nrub(tpl_ck, args.out_ckpt)
                        mirror_file(Path(args.out_ckpt))
                continue
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                states, poses, coarse_poses, depths64 = [], [], [], []
                for i in range(t_len):
                    st, pt, pc, d64, _ = model.step_persistent_with_coarse(taps[i], taps[i - 1] if i > 0 else None, states[i - 1] if i > 0 else None, use_hr, detach_pose_slots=args.slot_discovery)
                    states.append(st)
                    poses.append(pt)
                    coarse_poses.append(pc)
                    depths64.append(d64)
                p_rev_87, p_rev_87_c = model.pose_head.forward_with_coarse(
                    taps[8], taps[7], states[7]["d16"], depths64[7], use_highres=use_hr
                )
                ms_dt2, ms_dt3 = [], []
                if args.multi_stride_pose:
                    for tt in DT2_TARGETS:
                        ms_dt2.append(model.pose_head.forward_with_coarse(taps[tt - 2], taps[tt], states[tt]["d16"], depths64[tt], use_highres=use_hr, detach_p1_compose=args.pose_two_pass))
                    for tt in DT3_TARGETS:
                        ms_dt3.append(model.pose_head.forward_with_coarse(taps[tt - 3], taps[tt], states[tt]["d16"], depths64[tt], use_highres=use_hr, detach_p1_compose=args.pose_two_pass))

            # Compute geometric & rollout losses in FP32 for numerical stability.
            poses_f = [p.float() for p in poses]
            coarse_poses_f = [p.float() for p in coarse_poses]
            depths64_f = [d.float() for d in depths64]
            d16_f = [st["d16"].float() for st in states]
            p_rev_87_f = p_rev_87.float()
            p_rev_87_cf = p_rev_87_c.float()

            # 1. Multi-triplet self-supervised Monodepth2 + SC-SfMLearner reprojection (0.45x) + optional dt=2.
            l_reproj = torch.zeros((), device=dev)
            for t_mid in (7, 8, 9):
                l_reproj = l_reproj + monodepth2_scsfm_reproj_loss(
                    taps[t_mid - 1][2], taps[t_mid][2], taps[t_mid + 1][2],
                    d16_f[t_mid], d16_f[t_mid - 1], d16_f[t_mid + 1],
                    poses_f[t_mid], poses_f[t_mid + 1],
                )
            l_reproj = l_reproj / 3.0
            if args.multi_stride_pose and len(ms_dt2) == len(DT2_TARGETS):
                # DT2_TARGETS=(3,6,8,9,11): exact (4<-6, 6<-8) and (7<-9, 9<-11) triplets.
                l_rep2 = torch.zeros((), device=dev)
                p_4_6 = ms_dt2[1][0].float()
                p_6_8 = ms_dt2[2][0].float()
                p_7_9 = ms_dt2[3][0].float()
                p_9_11 = ms_dt2[4][0].float()
                l_rep2 = l_rep2 + monodepth2_scsfm_reproj_loss(
                    taps[4][2], taps[6][2], taps[8][2],
                    d16_f[6], d16_f[4], d16_f[8],
                    p_4_6, p_6_8,
                )
                l_rep2 = l_rep2 + monodepth2_scsfm_reproj_loss(
                    taps[7][2], taps[9][2], taps[11][2],
                    d16_f[9], d16_f[7], d16_f[11],
                    p_7_9, p_9_11,
                )
                l_reproj = l_reproj + 0.20 * (l_rep2 / 2.0)
            loss = 0.45 * l_reproj

            # 2. Multi-frame supervised SSI depth + grad + metric-only log_l1 (1.5x).
            gt_d = batch["depth"].to(dev, non_blocking=True)
            gt_dm = batch["depth_mask"].to(dev, non_blocking=True)
            has_d = batch["has_depth"].to(dev, non_blocking=True).float()
            is_metric = batch["is_metric"].to(dev, non_blocking=True).float()
            l_depth_val = 0.0
            if has_d.sum() > 0:
                ld = torch.zeros((), device=dev)
                metric_m_base = is_metric.view(b, 1, 1, 1)
                for td in (4, 6, 8, 10):
                    dm = (gt_d[:, td] > 1e-3).float() * gt_dm[:, td] * has_d.view(b, 1, 1, 1)
                    l_ssi = ssi_depth_loss(depths64_f[td], gt_d[:, td].clamp_min(1e-3), dm)
                    mm = metric_m_base * dm
                    log_l1 = ((depths64_f[td].clamp_min(1e-3).log() - gt_d[:, td].clamp_min(1e-3).log()).abs() * mm).sum() / (mm.sum() + 1e-4)
                    ld = ld + (l_ssi + args.metric_depth_weight * log_l1)
                l_depth = ld / 4.0
                loss = loss + 1.5 * l_depth
                l_depth_val = float(l_depth.detach().cpu())

            # 3. Supervised SE(3) relative pose + reverse p_rev_87 + exact SE(3) cycle loss (2.2x).
            gpm = batch["has_pose"].to(dev, non_blocking=True).float().view(b, 1)
            l_pose_val = 0.0
            if gpm.sum() > 0:
                lp = torch.zeros((), device=dev)
                gpm_s = gpm.sum() + 1e-4
                rel_pose_all = batch["rel_pose"].to(dev, non_blocking=True).float()
                rel_valid_all = batch["rel_pose_valid"].to(dev, non_blocking=True).float()
                gp_rev = batch["rel_pose_rev87"].to(dev, non_blocking=True).float()
                def _pose_err_w(pred_p, gt_p, vm):
                    diff = (pred_p - gt_p).abs()
                    et = (diff[:, 0:3].mean(1, keepdim=True) * vm).sum() / gpm_s
                    er = (diff[:, 3:6].mean(1, keepdim=True) * vm).sum() / gpm_s
                    ef = (diff[:, 6:7].mean(1, keepdim=True) * vm).sum() / gpm_s
                    return et * 2.5 + er * 4.0 + ef
                for i in range(1, t_len):
                    gp_t = rel_pose_all[:, i - 1]
                    vm = rel_valid_all[:, i - 1] * gpm
                    lp = lp + _pose_err_w(poses_f[i], gp_t, vm)
                    if args.pose_two_pass:
                        lp = lp + 0.35 * _pose_err_w(coarse_poses_f[i], gp_t, vm)
                l_rev = _pose_err_w(p_rev_87_f, gp_rev, gpm)
                if args.pose_two_pass:
                    l_rev = l_rev + 0.35 * _pose_err_w(p_rev_87_cf, gp_rev, gpm)
                l_ms = torch.zeros((), device=dev)
                if args.multi_stride_pose:
                    rp2_all = batch["rel_pose_dt2"].to(dev, non_blocking=True).float()
                    rv2_all = batch["rel_pose_dt2_valid"].to(dev, non_blocking=True).float()
                    rp3_all = batch["rel_pose_dt3"].to(dev, non_blocking=True).float()
                    rv3_all = batch["rel_pose_dt3_valid"].to(dev, non_blocking=True).float()
                    ms_sum = torch.zeros((), device=dev)
                    ms_cnt = 0
                    for ti, (pf2, _pc2) in enumerate(ms_dt2):
                        vm2 = rv2_all[:, ti] * gpm
                        ms_sum = ms_sum + _pose_err_w(pf2.float(), rp2_all[:, ti], vm2)
                        ms_cnt += 1
                    for ti, (pf3, _pc3) in enumerate(ms_dt3):
                        vm3 = rv3_all[:, ti] * gpm
                        ms_sum = ms_sum + _pose_err_w(pf3.float(), rp3_all[:, ti], vm3)
                        ms_cnt += 1
                    if ms_cnt > 0:
                        l_ms = args.ms_pose_weight * (ms_sum / float(ms_cnt))
                r_fwd = rodrigues_so3(poses_f[8][:, 3:6])
                r_rev = rodrigues_so3(p_rev_87_f[:, 3:6])
                t_fwd = poses_f[8][:, 0:3]
                t_rev = p_rev_87_f[:, 0:3].unsqueeze(-1)
                eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).expand(b, -1, -1)
                l_cyc = (r_fwd @ r_rev - eye3).abs().mean() + ((r_fwd @ t_rev).squeeze(-1) + t_fwd).abs().mean()
                l_pose = lp / float(t_len - 1) + 0.5 * l_rev + l_ms + 0.35 * l_cyc
                loss = loss + 2.2 * l_pose
                l_pose_val = float(l_pose.detach().cpu())

            # 4. Genuine 4-step autoregressive W=8 rollout (t=8..11) in autocast, losses in FP32.
            # Decouple slot_encoder from rollout loss when --slot-discovery is active (VideoSAUR/SlotFormer style).
            sw_h = [(states[i]["slots"].detach() if args.slot_discovery else states[i]["slots"]).unsqueeze(1) for i in range(WINDOW_FRAMES)]
            xw_h = [(states[i]["xyz"].detach() if args.slot_discovery else states[i]["xyz"]).unsqueeze(1) for i in range(WINDOW_FRAMES)]
            vw_h = [(states[i]["vel"].detach() if args.slot_discovery else states[i]["vel"]).unsqueeze(1) for i in range(WINDOW_FRAMES)]
            pw_h = [(poses[i].detach() if args.slot_discovery else poses[i]).unsqueeze(1) for i in range(WINDOW_FRAMES)]
            fp1, fp2, fp3 = taps[7][2], taps[6][2], taps[5][2]
            l_roll = torch.zeros((), device=dev)
            l_fine_sum = torch.zeros((), device=dev)
            e8_pl = pm8 = vm8 = None
            for sk in range(4):
                tt = 8 + sk
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    ps, px, pp, pm, vm = model.predict_next(
                        torch.cat(sw_h, 1), torch.cat(xw_h, 1), torch.cat(vw_h, 1), torch.cat(pw_h, 1),
                        poses[tt].detach() if args.slot_discovery else poses[tt], states[tt - 1]["d16"].detach(), states[tt]["d16"].detach(), states[tt]["s16"].detach(),
                        states[tt - 1]["slot_app"].detach() if args.slot_discovery else states[tt - 1]["slot_app"], fp1, fp2, fp3,
                        prev_d64=states[tt - 1]["d64"].detach(), s64=states[tt]["s64"].detach(),
                    )
                if args.slot_discovery and model.patch_dynamics._last_fine_l2 is not None:
                    l_fine_sum = l_fine_sum + model.patch_dynamics._last_fine_l2
                pm_f, vm_f, ps_f, px_f, pp_f = pm.float(), vm.float(), ps.float(), px.float(), pp.float()
                mot = (taps[tt][2] - taps[tt - 1][2]).abs().mean(dim=1, keepdim=True).detach()
                fg_w = (mot * 3.5).clamp(0.0, 2.5) + 1.0
                w_m = vm_f * states[tt]["s16"].float() * fg_w
                e_pl = ((pm_f - taps[tt][2]).abs().mean(dim=1, keepdim=True) * w_m).sum(dim=(2, 3)) / (w_m.sum(dim=(2, 3)) + 1e-4)
                # Acceleration-weighted slot & 3D centroid supervision matching Rust trainer.
                rot_tt = rodrigues_so3(poses_f[tt][:, 3:6].detach())
                trans_tt = poses_f[tt][:, 0:3].detach().unsqueeze(1)
                prev_vel_rot = (states[tt - 1]["vel"].float() @ rot_tt).detach()
                accel_mag = (states[tt]["vel"].float() - prev_vel_rot).abs().sum(dim=2, keepdim=True).detach()
                accel_w = accel_mag.clamp(0.0, 1.0) * 4.0 + 1.0
                unocc_t = 1.0 - states[tt]["occ"].float().detach()
                unocc_w = unocc_t * accel_w
                slot_tgt = states[tt]["obs_slots"].float().detach() if args.align_obs_targets else states[tt]["slots"].float().detach()
                safe_gt_x = states[tt]["safe_obs_xyz"].float().detach()
                slot_l = (((ps_f - slot_tgt).abs().mean(dim=2, keepdim=True)
                          + (px_f - safe_gt_x).abs().mean(dim=2, keepdim=True) * 0.65) * unocc_w).mean()
                if args.align_obs_targets:
                    obs_mass_tt = states[tt]["obs_mass"].float().detach()
                    active_mass_tt = obs_mass_tt.sum(dim=1, keepdim=True).clamp(0.20, 1.0)
                    obs_pres_tgt = (obs_mass_tt * (25.0 / active_mass_tt)).clamp(0.0, 1.0)
                    unocc_hard = (states[tt]["occ"].float().detach() < 0.42).float()
                    pres_l = ((pp_f - obs_pres_tgt).abs() * unocc_hard).sum() / (unocc_hard.sum() + 1e-4)
                else:
                    pres_l = (pp_f - states[tt]["pres"].float().detach()).abs().mean()
                sw_k = 1.0 if sk == 0 else 0.65
                l_roll = l_roll + (e_pl.mean() + 0.70 * slot_l + 0.25 * pres_l) * sw_k
                if sk == 0:
                    if args.rebound_weight > 0.0:
                        gt_x = safe_gt_x
                        lin_x = ((states[tt - 1]["xyz"].float() + states[tt - 1]["vel"].float() - trans_tt) @ rot_tt).detach()
                        if args.slot_discovery:
                            rebound_mass_thr = 0.005 if args.null_sink_bias is not None else 0.02
                            contact_mask = (
                                (accel_mag > 0.05).float()
                                * (states[tt]["obs_mass"].float().detach() > rebound_mass_thr).float()
                                * (states[tt]["occ"].float().detach() < 0.4).float()
                                * fg_slot_mask
                            )
                        else:
                            contact_mask = (accel_mag > 0.05).float()
                        d_pred = (px_f - gt_x).abs().mean(dim=2, keepdim=True)
                        d_lin = (lin_x - gt_x).abs().mean(dim=2, keepdim=True)
                        rebound_m = (F.relu(d_pred - d_lin + 0.08) * contact_mask).sum() / contact_mask.sum().clamp_min(1.0)
                        l_roll = l_roll + args.rebound_weight * rebound_m
                    e8_pl, pm8, vm8 = e_pl, pm_f, vm_f
                last_x_cur = (xw_h[-1].squeeze(1).float() - trans_tt) @ rot_tt
                pvel = (px.float() - last_x_cur).to(px.dtype)
                sw_h.pop(0); sw_h.append(ps.unsqueeze(1))
                xw_h.pop(0); xw_h.append(px.unsqueeze(1))
                vw_h.pop(0); vw_h.append(pvel.unsqueeze(1))
                pw_h.pop(0); pw_h.append((poses[tt].detach() if args.slot_discovery else poses[tt]).unsqueeze(1))
                fp3, fp2, fp1 = fp2, fp1, pm
            l_roll = l_roll / 2.95
            loss = loss + 1.40 * l_roll

            # 4b. Pure self-supervised 3D slot-discovery losses (L1-L4 + L_div + L5) over t in (1, 4, 7, 10).
            l_slot_disc_val = 0.0
            sd_dbg = ""
            if args.slot_discovery:
                sd_l1 = torch.zeros((), device=dev)
                sd_l2 = torch.zeros((), device=dev)
                sd_l3 = torch.zeros((), device=dev)
                sd_div = torch.zeros((), device=dev)
                sd_persist = torch.zeros((), device=dev)
                sd_l4 = torch.zeros((), device=dev)
                sd_hp = torch.zeros((), device=dev)
                sd_hu = torch.zeros((), device=dev)
                sd_sink = torch.zeros((), device=dev)
                for t_sd in (1, 4, 7, 10):
                    st_t = states[t_sd]
                    m_t = st_t["obs_masks"].float()  # [B, K, N]
                    sink_t = st_t["obs_sink_mask"]
                    m_full_t = st_t["obs_masks_full"].float()
                    obs_app_t = st_t["obs_app"].float()  # [B, K, C]
                    obs_xyz_t = st_t["obs_xyz"].float()  # [B, K, 3]
                    obs_mass_t = st_t["obs_mass"].float()  # [B, K, 1]
                    w_pool_t = m_t / (m_t.sum(dim=2, keepdim=True) + 1e-5)

                    patches_t = taps[t_sd][2].float().flatten(2).transpose(1, 2).detach()
                    d16_t_det = st_t["d16"].float().detach()
                    focal_t_det = poses_f[t_sd][:, 6:7].detach()
                    f_px = focal_t_det.clamp(0.35, 3.0).view(b, 1, 1) * float(GRID_H)
                    rx = dx_flat_g / f_px
                    ry = dy_flat_g / f_px
                    z_map = d16_t_det.flatten(2).transpose(1, 2).clamp(0.04, 20.0).reciprocal()
                    patch_xyz = torch.cat([rx * z_map, ry * z_map, z_map], dim=2).detach()  # [B, N, 3]

                    # L1: DINOSAUR cosine feature recon + 0.60x bounded normalized 3D-geometry recon.
                    d_log = d16_t_det.flatten(2).transpose(1, 2).clamp_min(1e-3).log()
                    d_log_norm = (d_log - d_log.mean(dim=1, keepdim=True)) / (d_log.std(dim=1, keepdim=True, unbiased=False) + 1e-3)
                    patch_geom = torch.cat([rx, ry, d_log_norm * 0.5], dim=2).detach()
                    obs_geom = w_pool_t @ patch_geom
                    if sink_t is not None:
                        sink_f = sink_t.float()  # [B, 1, N]
                        s_pool = sink_f / (sink_f.sum(dim=2, keepdim=True) + 1e-5)
                        bg_app = s_pool @ patches_t
                        rec_feat = m_t.transpose(1, 2) @ obs_app_t + sink_f.transpose(1, 2) @ bg_app
                        bg_geom = s_pool @ patch_geom
                        rec_geom = m_t.transpose(1, 2) @ obs_geom + sink_f.transpose(1, 2) @ bg_geom
                    else:
                        rec_feat = m_t.transpose(1, 2) @ obs_app_t
                        rec_geom = m_t.transpose(1, 2) @ obs_geom
                    l_feat = (1.0 - F.cosine_similarity(rec_feat, patches_t, dim=-1, eps=1e-6)).mean()
                    if sink_t is not None:
                        fg_patch_w = (1.0 - sink_f).transpose(1, 2).detach()
                        l_geom = (
                            (rec_geom - patch_geom).abs().mean(dim=-1, keepdim=True) * fg_patch_w
                        ).sum() / (fg_patch_w.sum() + 1e-4)
                    else:
                        l_geom = (rec_geom - patch_geom).abs().mean()
                    sd_l1 = sd_l1 + (l_feat + 0.60 * l_geom)

                    # L2: crisp per-patch assignment + balanced active-slot usage entropy (+ NullSink band).
                    if sink_t is not None:
                        sink_f = sink_t.float()
                        m_act = (1.0 - sink_f).clamp_min(1e-5)
                        a_cond = m_t / m_act
                        h_patch_map = -(a_cond * a_cond.clamp_min(1e-6).log()).sum(dim=1) / log_num_slots
                        m_act_w = m_act.squeeze(1).detach()
                        h_patch = (h_patch_map * m_act_w).sum() / (m_act_w.sum() + 1e-4)
                        usage_bg = m_t[:, FG_SLOTS:, :].mean(dim=(0, 2))
                        usage_bg_norm = usage_bg / (usage_bg.sum(dim=0, keepdim=True) + 1e-5)
                        h_usage_bg = -(usage_bg_norm * usage_bg_norm.clamp_min(1e-6).log()).sum(dim=0) / math.log(float(NUM_SLOTS - FG_SLOTS))
                        usage_fg = m_t[:, :FG_SLOTS, :].mean(dim=(0, 2))
                        fg_sum = usage_fg.sum(dim=0)
                        fg_active = (fg_sum.detach() > 1e-3).float()
                        usage_fg_norm = usage_fg / (fg_sum + 1e-5)
                        h_usage_fg = (-(usage_fg_norm * usage_fg_norm.clamp_min(1e-6).log()).sum(dim=0) / math.log(float(FG_SLOTS))) * fg_active
                        h_usage = 0.55 * h_usage_bg + 0.45 * h_usage_fg
                        sink_mass_b = sink_f.mean(dim=(1, 2))
                        l_sink_band = (F.relu(0.20 - sink_mass_b) + F.relu(sink_mass_b - 0.55)).mean()
                        sd_l2 = sd_l2 + (0.70 * h_patch + 0.30 * (1.0 - h_usage) + args.sink_band_weight * l_sink_band)
                        sd_sink = sd_sink + sink_mass_b.mean().detach()
                    else:
                        h_patch = -(m_t * m_t.clamp_min(1e-6).log()).sum(dim=1).mean() / log_num_slots
                        usage = m_t.mean(dim=2)
                        h_usage = -(usage * usage.clamp_min(1e-6).log()).sum(dim=1).mean() / log_num_slots
                        sd_l2 = sd_l2 + (0.70 * h_patch + 0.30 * (1.0 - h_usage))
                    sd_hp = sd_hp + h_patch.detach()
                    sd_hu = sd_hu + h_usage.detach()

                    # L3: soft Dice foreground motion routing (never rewards uniform 6/16).
                    r_c2p = rodrigues_so3(poses_f[t_sd][:, 3:6].detach())
                    t_c2p = poses_f[t_sd][:, 0:3].detach()
                    w_prev, vm_prev, _ = pinhole_warp_3d(
                        taps[t_sd - 1][2].float().detach(), d16_t_det, r_c2p, t_c2p, focal_t_det
                    )
                    mot_c = (taps[t_sd][2].float().detach() - w_prev).abs().mean(dim=1, keepdim=True)
                    mot_flat = mot_c.flatten(2).squeeze(1)
                    vm_flat = vm_prev.flatten(2).squeeze(1).detach()
                    med = mot_flat.median(dim=1, keepdim=True).values
                    std = mot_flat.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
                    z_mot = (mot_flat - med) / std
                    has_motion = (z_mot.max(dim=1).values > 2.5).float()
                    fg_tgt = (torch.sigmoid((z_mot - 1.5) * 2.5) * vm_flat).detach()
                    m_fg = m_t[:, :FG_SLOTS, :].sum(dim=1)
                    inter = (m_fg * fg_tgt * vm_flat).sum(dim=1)
                    denom = ((m_fg + fg_tgt) * vm_flat).sum(dim=1) + 1e-4
                    dice_fg = (1.0 - 2.0 * inter / denom) * has_motion
                    sd_l3 = sd_l3 + dice_fg.sum() / has_motion.sum().clamp_min(1.0)

                    # L_div: direct slot-prototype cosine orthogonality on obs_slots.
                    sn = F.normalize(st_t["obs_slots"].float(), dim=-1, eps=1e-6)
                    gram = sn @ sn.transpose(1, 2)
                    sd_div = sd_div + (gram.pow(2) * off_diag_slot_mask).sum(dim=(1, 2)).mean() / float(NUM_SLOTS * (NUM_SLOTS - 1))

                    # Temporal object-identity persistence (320d cosine appearance continuity when active & unoccluded).
                    both_act = (
                        (torch.minimum(obs_mass_t.detach(), states[t_sd - 1]["obs_mass"].float().detach()) > 0.008).float()
                        * (1.0 - st_t["occ"].float().detach())
                    )
                    app_cos = F.cosine_similarity(
                        obs_app_t, states[t_sd - 1]["obs_app"].float().detach(), dim=-1, eps=1e-6
                    ).unsqueeze(-1)
                    sd_persist = sd_persist + ((1.0 - app_cos) * both_act).sum() / (both_act.sum() + 1e-4)

                    # L4: detached-slot physical 3D cluster radius + unoccluded presence calibration.
                    dist_sq = ((patch_xyz.unsqueeze(1) - obs_xyz_t.detach().unsqueeze(2)) ** 2).sum(dim=-1)
                    r_gt = torch.sqrt((w_pool_t.detach() * dist_sq).sum(dim=2, keepdim=True) + 1e-4).clamp(0.08, 1.5)
                    rad_l4 = F.softplus(model.radius_head(st_t["slots"].detach().float())).clamp(0.05, 5.0)
                    l_rad = (rad_l4 - r_gt).abs().mean()
                    pres_in_det = torch.cat(
                        [
                            st_t["slots"].detach(),
                            st_t["obs_mass"].detach(),
                            st_t["learned_vis"].detach(),
                            st_t["occ"].detach(),
                            st_t["prior_pres"].detach(),
                        ],
                        dim=2,
                    ).float()
                    pres_l4 = torch.sigmoid(model.presence_head(pres_in_det)).clamp(1e-5, 1.0 - 1e-5)
                    if args.align_obs_targets:
                        obs_mass_det = obs_mass_t.detach()
                        active_mass_t = obs_mass_det.sum(dim=1, keepdim=True).clamp(0.20, 1.0)
                        pres_tgt = (obs_mass_det * (25.0 / active_mass_t)).clamp(0.0, 1.0)
                    elif args.null_sink_bias is not None:
                        pres_tgt = torch.sigmoid((obs_mass_t.detach() - 0.006) * 250.0)
                    else:
                        pres_tgt = torch.sigmoid((obs_mass_t.detach() - 0.018) * 120.0)
                    unocc_m = (st_t["occ"].float().detach() < 0.42).float()
                    bce_pres = -(pres_tgt * pres_l4.log() + (1.0 - pres_tgt) * (1.0 - pres_l4).log())
                    l_pres = (bce_pres * unocc_m).sum() / (unocc_m.sum() + 1e-4)
                    sd_l4 = sd_l4 + (l_rad + l_pres)

                sd_l1 = sd_l1 / 4.0
                sd_l2 = sd_l2 / 4.0
                sd_l3 = sd_l3 / 4.0
                sd_div = sd_div / 4.0
                sd_persist = sd_persist / 4.0
                sd_l4 = sd_l4 / 4.0
                l_fine = l_fine_sum / 4.0
                l_slot_disc = 1.00 * sd_l1 + 0.60 * sd_l2 + 0.40 * sd_l3 + 0.50 * sd_div + 0.35 * sd_persist + 0.30 * sd_l4 + 0.12 * l_fine
                loss = loss + l_slot_disc
                l_slot_disc_val = float(l_slot_disc.detach().cpu())
                sd_dbg = (
                    f" slot_disc={l_slot_disc_val:.4f}"
                    f"(l1={float(sd_l1.detach()):.3f},hp={float(sd_hp.detach())/4.0:.3f},"
                    f"hu={float(sd_hu.detach())/4.0:.3f},{(f'sink={float(sd_sink.detach())/4.0:.3f},' if args.null_sink_bias is not None else '')}l3={float(sd_l3.detach()):.3f},"
                    f"div={float(sd_div.detach()):.3f},per={float(sd_persist.detach()):.3f},l4={float(sd_l4.detach()):.3f},fn={float(l_fine.detach()):.3f})"
                )

            # 5. All 4 foreground-isolated object-centric counterfactuals (time, swap, vanish, shift).
            l_cf_val = 0.0
            if args.cf_weight > 0.0 and e8_pl is not None:
                mot8 = (taps[8][2] - taps[7][2]).abs().mean(dim=1, keepdim=True).detach()
                fg = (mot8 > (mot8.mean(dim=(2, 3), keepdim=True) + 0.02)).float()
                bg = 1.0 - fg
                w8 = vm8 * states[8]["s16"].float() * ((mot8 * 3.5).clamp(0.0, 2.5) + 1.0)
                def perr(tgt):
                    return ((pm8 - tgt).abs().mean(dim=1, keepdim=True) * w8).sum(dim=(2, 3)) / (w8.sum(dim=(2, 3)) + 1e-4)
                cf_time = perr(taps[1][2])
                cf_swap = perr(taps[8][2].roll(1, dims=0) * fg + taps[8][2] * bg)
                cf_van = perr(taps[0][2] * fg + taps[8][2] * bg)
                fg_sh = fg.roll(4, dims=3)
                cf_shift = perr(taps[8][2].roll(4, dims=3) * fg_sh + taps[8][2] * (1.0 - fg_sh))
                l_cf = (
                    F.relu(e8_pl - cf_time + 0.35).mean()
                    + F.relu(e8_pl - cf_swap + 0.30).mean()
                    + F.relu(e8_pl - cf_van + 0.25).mean()
                    + F.relu(e8_pl - cf_shift + 0.25).mean()
                ) / 4.0
                loss = loss + args.cf_weight * l_cf
                l_cf_val = float(l_cf.detach().cpu())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_step += 1

            lv = float(loss.detach().cpu())
            if math.isfinite(lv):
                ema = lv if ema is None else 0.9 * ema + 0.1 * lv
            if step == 0 or (step + 1) % 25 == 0:
                print(
                    f"[ep {ep+1}/{args.epochs} step {step+1}/{len(dl)} gs={global_step}] "
                    f"loss={lv:.4f} ema={ema:.4f} depth={l_depth_val:.4f} pose={l_pose_val:.4f} "
                    f"reproj={float(l_reproj.detach().cpu()):.4f} roll={float(l_roll.detach().cpu()):.4f} "
                    f"cf={l_cf_val:.4f}{sd_dbg} lr={lr_cur:.2e} t={time.time()-t0:.1f}s",
                    flush=True,
                )
                if global_step >= 50 and ema is not None and ema < best_ema:
                    best_ema = ema
                    model.save_nrub(tpl_ck, args.out_ckpt)
                    mirror_file(Path(args.out_ckpt))
        if not done:
            model.save_nrub(tpl_ck, args.out_ckpt)
            ep_out = Path(args.out_ckpt).with_name(f"dorsal_3d_ep{ep+1}.bpk")
            model.save_nrub(tpl_ck, ep_out)
            mirror_file(Path(args.out_ckpt))
            mirror_file(ep_out)
            print(f"=== saved {ep_out} (ema={ema:.4f}, {time.time()-t0:.1f}s) ===", flush=True)
    if args.max_steps > 0:
        model.save_nrub(tpl_ck, args.out_ckpt)
        print(f"=== preflight finished at gs={global_step} (ema={ema:.4f}, {time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
