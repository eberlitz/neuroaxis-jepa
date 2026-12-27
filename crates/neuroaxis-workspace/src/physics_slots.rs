//! `M133b` — Object-Persistent `SlotPhysicsWorldModel` v2 (`DINOSAUR`/`SlotFormer`/`PLATO`,
//! `R-338`..`R-340`) with 2-Layer Multi-Head Cross-Attention Patch Decoder (strictly 3D tensors,
//! zero 4D `[B,K,256,C]`), Gated Object-Permanence Recurrent Slot Memory, GPU Sparse Bilinear
//! Camera-Warp Matrix applied at every rollout horizon, and Multi-Horizon Camera-Invariant VoE
//! (`IntPhys 2`, `R-182`).
//!
//! Zero edits to frozen `data/checkpoints/` (`vision_dual_tower_512d.bpk` stays read-only).
//! Stages checkpoints strictly in `data/checkpoints_m133_physics/`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Param;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_grounding::{
    init_fp32_master_adamw, load_module_checkpoint_cast, save_module_checkpoint_fp32,
};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;

pub const PHYSICS_GRID_H: usize = 16;
pub const PHYSICS_GRID_W: usize = 16;
pub const PHYSICS_NUM_PATCHES: usize = PHYSICS_GRID_H * PHYSICS_GRID_W; // 256
pub const PHYSICS_PATCH_DIM: usize = 320;
pub const PHYSICS_NUM_SLOTS: usize = 16;
pub const PHYSICS_FG_SLOTS: usize = 6;
pub const PHYSICS_SLOT_DIM: usize = 256;
pub const PHYSICS_DEC_DIM: usize = 256;
pub const PHYSICS_COORD_DIM: usize = 12;
pub const PHYSICS_WINDOW_FRAMES: usize = 8;
pub const PHYSICS_CLIP_FRAMES: usize = 14;
pub const PHYSICS_ROLLOUT_HORIZON: usize = 4;
pub const PHYSICS_CAM_DIM: usize = 8;
pub const PHYSICS_STAGING_DIR: &str = "data/checkpoints_m133_physics";
pub const PHYSICS_CKPT_NAME: &str = "slot_physics_256_512d.bpk";
pub const PHYSICS_NUM_BLOCKS: usize = 3;
pub const PHYSICS_NUM_HEADS: usize = 8; // 256 / 8 = 32 per head
pub const PHYSICS_HEAD_DIM: usize = PHYSICS_SLOT_DIM / PHYSICS_NUM_HEADS;
pub const PHYSICS_FF_DIM: usize = 512;
pub const PHYSICS_SLOT_ITERS: usize = 3;

const SHARD_MAGIC_V1: &[u8; 4] = b"M133";
const SHARD_MAGIC_V2: &[u8; 4] = b"M33B";
const MAX_CACHED_CAM_PAIRS: usize = PHYSICS_CLIP_FRAMES - 1; // 13

// ---------------------------------------------------------------------------
// 1. Compact `i8` Quantized Feature Shard Storage (Zero Extra Crates)
// ---------------------------------------------------------------------------

/// Compact per-clip quantized `[frames, 256, 320]` feature shard (~1.15 MB for 14 frames).
#[derive(Debug, Clone)]
pub struct PhysicsClipShard {
    pub scale: f32,
    pub frames: usize,
    pub data: Vec<i8>,
}

impl PhysicsClipShard {
    pub fn from_f32(values: &[f32], frames: usize) -> Result<Self, WorkspaceError> {
        let expected = frames * PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        if values.len() != expected {
            return Err(WorkspaceError::InvalidConfig(format!(
                "shard expected {expected} floats, got {}",
                values.len()
            )));
        }
        let max_abs = values
            .iter()
            .copied()
            .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
            .fold(0.0_f32, f32::max);
        let scale = if max_abs > 1e-6 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let data = values
            .iter()
            .map(|&v| {
                let q = if v.is_finite() { v * inv } else { 0.0 };
                q.round().clamp(-127.0, 127.0) as i8
            })
            .collect();
        Ok(Self {
            scale,
            frames,
            data,
        })
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        let s = self.scale;
        self.data.iter().map(|&q| (q as f32) * s).collect()
    }

    pub fn frame_f32_into(&self, frame_idx: usize, out: &mut [f32]) {
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let start = frame_idx * stride;
        let s = self.scale;
        for (dst, &q) in out.iter_mut().zip(self.data[start..start + stride].iter()) {
            *dst = (q as f32) * s;
        }
    }

    pub fn save_file(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        let mut buf = Vec::with_capacity(12 + self.data.len());
        buf.extend_from_slice(SHARD_MAGIC_V2);
        buf.extend_from_slice(&(self.frames as u32).to_le_bytes());
        buf.extend_from_slice(&self.scale.to_le_bytes());
        for &q in &self.data {
            buf.push(q as u8);
        }
        fs::write(path, buf)
            .map_err(|e| WorkspaceError::Store(format!("write {}: {e}", path.display())))
    }

    pub fn check_header(path: &Path) -> Result<usize, WorkspaceError> {
        use std::io::Read;
        let mut f = fs::File::open(path)
            .map_err(|e| WorkspaceError::Store(format!("open {}: {e}", path.display())))?;
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr)
            .map_err(|e| WorkspaceError::Store(format!("read hdr {}: {e}", path.display())))?;
        if &hdr[0..4] != SHARD_MAGIC_V1 && &hdr[0..4] != SHARD_MAGIC_V2 {
            return Err(WorkspaceError::Store(format!(
                "invalid M133/M33B shard header: {}",
                path.display()
            )));
        }
        let frames = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let expected = 12 + (frames * PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM) as u64;
        let actual = f
            .metadata()
            .map_err(|e| WorkspaceError::Store(format!("stat {}: {e}", path.display())))?
            .len();
        if actual != expected {
            return Err(WorkspaceError::Store(format!(
                "corrupt shard {}: expected {expected} bytes, got {actual}",
                path.display()
            )));
        }
        Ok(frames)
    }

    pub fn load_file(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", path.display())))?;
        if bytes.len() < 12 || (&bytes[0..4] != SHARD_MAGIC_V1 && &bytes[0..4] != SHARD_MAGIC_V2) {
            return Err(WorkspaceError::Store(format!(
                "invalid M133/M33B shard header: {}",
                path.display()
            )));
        }
        let frames = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let scale = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let expected = frames * PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        if bytes.len() != 12 + expected {
            return Err(WorkspaceError::Store(format!(
                "corrupt M133/M33B shard {}: expected {} bytes, got {}",
                path.display(),
                12 + expected,
                bytes.len()
            )));
        }
        let data = bytes[12..].iter().map(|&b| b as i8).collect();
        Ok(Self {
            scale,
            frames,
            data,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Sub-Patch Bilinear Camera Registration & GPU Warp Matrix (Pure Rust)
// ---------------------------------------------------------------------------

#[inline]
fn median_in_place(xs: &mut [f32]) -> f32 {
    if xs.is_empty() {
        return f32::INFINITY;
    }
    let mid = xs.len() / 2;
    let (_, med, _) = xs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *med
}

/// Builds a `[256, 256]` sparse bilinear warp matrix `W` such that `W @ patches [256, C]`
/// bilinearly samples `patches` at `(r - dr, c - dc)` scaled around center by `zoom`.
pub fn fill_warp_matrix_16x16(dr: f32, dc: f32, zoom: f32, out: &mut [f32]) {
    let n = PHYSICS_NUM_PATCHES;
    debug_assert_eq!(out.len(), n * n);
    out.fill(0.0);
    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    let cy = (h - 1.0) * 0.5;
    let cx = (w - 1.0) * 0.5;
    let inv_z = if zoom.abs() > 0.1 { 1.0 / zoom } else { 1.0 };

    for r in 0..PHYSICS_GRID_H {
        let sr = ((r as f32 - dr) - cy) * inv_z + cy;
        let sr_c = sr.clamp(0.0, h - 1.0001);
        let r0 = sr_c.floor() as usize;
        let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
        let fy = sr_c - r0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;

        for c in 0..PHYSICS_GRID_W {
            let sc = ((c as f32 - dc) - cx) * inv_z + cx;
            let sc_c = sc.clamp(0.0, w - 1.0001);
            let c0 = sc_c.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc_c - c0 as f32;
            let wx0 = 1.0 - fx;
            let wx1 = fx;

            let row_off = (r * PHYSICS_GRID_W + c) * n;
            out[row_off + r0 * PHYSICS_GRID_W + c0] += wy0 * wx0;
            out[row_off + r0 * PHYSICS_GRID_W + c1] += wy0 * wx1;
            out[row_off + r1 * PHYSICS_GRID_W + c0] += wy1 * wx0;
            out[row_off + r1 * PHYSICS_GRID_W + c1] += wy1 * wx1;
        }
    }
}

/// Bilinearly samples `patches [256, 320]` at `(r - dr, c - dc)` scaled around center by `zoom`.
pub fn warp_patches_bilinear_16x16(
    patches: &[f32],
    dr: f32,
    dc: f32,
    zoom: f32,
    out: &mut [f32],
) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if patches.len() < stride || out.len() < stride {
        return;
    }
    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    let cy = (h - 1.0) * 0.5;
    let cx = (w - 1.0) * 0.5;
    let inv_z = if zoom.abs() > 0.1 { 1.0 / zoom } else { 1.0 };

    for r in 0..PHYSICS_GRID_H {
        let sr = ((r as f32 - dr) - cy) * inv_z + cy;
        let sr_c = sr.clamp(0.0, h - 1.0001);
        let r0 = sr_c.floor() as usize;
        let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
        let fy = sr_c - r0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;

        for c in 0..PHYSICS_GRID_W {
            let sc = ((c as f32 - dc) - cx) * inv_z + cx;
            let sc_c = sc.clamp(0.0, w - 1.0001);
            let c0 = sc_c.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc_c - c0 as f32;
            let wx0 = 1.0 - fx;
            let wx1 = fx;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;

            let o00 = (r0 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o01 = (r0 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let o10 = (r1 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o11 = (r1 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let dst = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;

            for ch in 0..PHYSICS_PATCH_DIM {
                out[dst + ch] = patches[o00 + ch] * w00
                    + patches[o01 + ch] * w01
                    + patches[o10 + ch] * w10
                    + patches[o11 + ch] * w11;
            }
        }
    }
}

/// Fast coarse `[-4..=4]×[-4..=4]` integer grid registration over `[256, 320]` patches
/// with mild shift-magnitude tie-breaker so fast `fps=2`/`fps=3` pans track cleanly.
/// Returns `(best_dr, best_dc, min_median_err, zero_shift_median_err)`.
pub fn estimate_grid_shift_16x16(prev_patches: &[f32], cur_patches: &[f32]) -> (i32, i32, f32, f32) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if prev_patches.len() < stride || cur_patches.len() < stride {
        return (0, 0, 0.0, 0.0);
    }
    let ch_step = 10usize;
    let mut errs = [0.0_f32; PHYSICS_NUM_PATCHES];
    let mut best = (0i32, 0i32, f32::INFINITY);
    let mut zero_med = 0.0_f32;

    for dr in -4i32..=4 {
        for dc in -4i32..=4 {
            let mut n = 0usize;
            for r in 0..PHYSICS_GRID_H as i32 {
                let nr = r + dr;
                if !(0..PHYSICS_GRID_H as i32).contains(&nr) {
                    continue;
                }
                for c in 0..PHYSICS_GRID_W as i32 {
                    let nc = c + dc;
                    if !(0..PHYSICS_GRID_W as i32).contains(&nc) {
                        continue;
                    }
                    let pi = (r as usize * PHYSICS_GRID_W + c as usize) * PHYSICS_PATCH_DIM;
                    let qi = (nr as usize * PHYSICS_GRID_W + nc as usize) * PHYSICS_PATCH_DIM;
                    let mut sum = 0.0_f32;
                    let mut cnt = 0usize;
                    let mut ch = 0usize;
                    while ch < PHYSICS_PATCH_DIM {
                        sum += (prev_patches[pi + ch] - cur_patches[qi + ch]).abs();
                        cnt += 1;
                        ch += ch_step;
                    }
                    errs[n] = sum / cnt.max(1) as f32;
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            let med = median_in_place(&mut errs[..n]);
            if dr == 0 && dc == 0 {
                zero_med = med;
            }
            let pen = 0.0015 * ((dr.abs() + dc.abs()) as f32);
            if med + pen < best.2 {
                best = (dr, dc, med + pen);
            }
        }
    }
    (best.0, best.1, best.2, zero_med)
}

/// Exact analytical cumulative-motion in-viewport overlap mask `[256]` (zero diffusive erosion
/// across multi-step horizons `h in {1, 2, 4, 6}`).
pub fn analytical_valid_mask_16x16(
    cum_dr: f32,
    cum_dc: f32,
    cum_zoom: f32,
    out: &mut [f32; PHYSICS_NUM_PATCHES],
) {
    let cy = 7.5_f32;
    let cx = 7.5_f32;
    let inv_z = if cum_zoom.abs() > 0.1 {
        1.0 / cum_zoom
    } else {
        1.0
    };
    for r in 0..PHYSICS_GRID_H {
        let sr = ((r as f32 - cum_dr) - cy) * inv_z + cy;
        let r_ok = (1..15).contains(&r) && (0.0..=15.0).contains(&sr);
        for c in 0..PHYSICS_GRID_W {
            let sc = ((c as f32 - cum_dc) - cx) * inv_z + cx;
            out[r * PHYSICS_GRID_W + c] =
                if r_ok && (1..15).contains(&c) && (0.0..=15.0).contains(&sc) {
                    1.0
                } else {
                    0.0
                };
        }
    }
}

/// Propagates an in-viewport validity mask `[256]` through a bilinear camera warp `(dr, dc, zoom)`,
/// strictly zeroing any destination cell whose source coordinate falls outside `[0, H-1]×[0, W-1]`.
pub fn warp_valid_mask_16x16(
    valid_in: &[f32; PHYSICS_NUM_PATCHES],
    dr: f32,
    dc: f32,
    zoom: f32,
    valid_out: &mut [f32; PHYSICS_NUM_PATCHES],
) {
    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    let cy = (h - 1.0) * 0.5;
    let cx = (w - 1.0) * 0.5;
    let inv_z = if zoom.abs() > 0.1 { 1.0 / zoom } else { 1.0 };

    for r in 0..PHYSICS_GRID_H {
        let sr = ((r as f32 - dr) - cy) * inv_z + cy;
        for c in 0..PHYSICS_GRID_W {
            let sc = ((c as f32 - dc) - cx) * inv_z + cx;
            let dst = r * PHYSICS_GRID_W + c;
            if sr < 0.0 || sr > h - 1.0001 || sc < 0.0 || sc > w - 1.0001 {
                valid_out[dst] = 0.0;
                continue;
            }
            let r0 = sr.floor() as usize;
            let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
            let fy = sr - r0 as f32;
            let c0 = sc.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc - c0 as f32;
            let v00 = valid_in[r0 * PHYSICS_GRID_W + c0];
            let v01 = valid_in[r0 * PHYSICS_GRID_W + c1];
            let v10 = valid_in[r1 * PHYSICS_GRID_W + c0];
            let v11 = valid_in[r1 * PHYSICS_GRID_W + c1];
            valid_out[dst] = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01)
                + fy * ((1.0 - fx) * v10 + fx * v11);
        }
    }
}

/// Computes pure L1 `(topk_mean, median)` strictly over in-viewport cells (`valid[i] >= 0.85`).
/// Returns `None` if fewer than `24` cells remain inside the overlapping viewport.
pub fn patch_residual_valid_stats(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    valid: &[f32; PHYSICS_NUM_PATCHES],
    top_k: usize,
) -> Option<(f32, f32)> {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if pred_patches.len() < stride || tgt_patches.len() < stride {
        return None;
    }
    let mut errs = [0.0_f32; PHYSICS_NUM_PATCHES];
    let mut n = 0usize;
    for (idx, &v) in valid.iter().enumerate() {
        if v < 0.85 {
            continue;
        }
        let off = idx * PHYSICS_PATCH_DIM;
        let mut sum = 0.0_f32;
        for ch in 0..PHYSICS_PATCH_DIM {
            sum += (pred_patches[off + ch] - tgt_patches[off + ch]).abs();
        }
        errs[n] = sum / PHYSICS_PATCH_DIM as f32;
        n += 1;
    }
    if n < 24 {
        return None;
    }
    let k = top_k.clamp(1, n);
    let mid = n / 2;
    let slice = &mut errs[..n];
    slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = slice[mid];
    let top_start = n - k;
    slice.select_nth_unstable_by(top_start, |a, b| a.total_cmp(b));
    let topk_mean = slice[top_start..].iter().sum::<f32>() / k as f32;
    Some((topk_mean, med))
}

fn eval_bilinear_median_err(
    prev: &[f32],
    cur: &[f32],
    dr: f32,
    dc: f32,
    zoom: f32,
    errs_buf: &mut [f32; PHYSICS_NUM_PATCHES],
) -> f32 {
    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    let cy = (h - 1.0) * 0.5;
    let cx = (w - 1.0) * 0.5;
    let inv_z = 1.0 / zoom;
    let margin = 1usize;
    let ch_step = 16usize; // 20 strided channels
    let mut n = 0usize;

    for r in margin..(PHYSICS_GRID_H - margin) {
        let sr = ((r as f32 - dr) - cy) * inv_z + cy;
        if sr < 0.0 || sr > h - 1.0001 {
            continue;
        }
        let r0 = sr.floor() as usize;
        let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
        let fy = sr - r0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;
        for c in margin..(PHYSICS_GRID_W - margin) {
            let sc = ((c as f32 - dc) - cx) * inv_z + cx;
            if sc < 0.0 || sc > w - 1.0001 {
                continue;
            }
            let c0 = sc.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc - c0 as f32;
            let w00 = wy0 * (1.0 - fx);
            let w01 = wy0 * fx;
            let w10 = wy1 * (1.0 - fx);
            let w11 = wy1 * fx;

            let o00 = (r0 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o01 = (r0 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let o10 = (r1 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o11 = (r1 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let qi = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;

            let mut sum = 0.0_f32;
            let mut cnt = 0usize;
            let mut ch = 0usize;
            while ch < PHYSICS_PATCH_DIM {
                let pv = prev[o00 + ch] * w00
                    + prev[o01 + ch] * w01
                    + prev[o10 + ch] * w10
                    + prev[o11 + ch] * w11;
                sum += (pv - cur[qi + ch]).abs();
                cnt += 1;
                ch += ch_step;
            }
            errs_buf[n] = sum / cnt.max(1) as f32;
            n += 1;
        }
    }
    if n == 0 {
        return f32::INFINITY;
    }
    median_in_place(&mut errs_buf[..n])
}

/// Sub-patch bilinear camera motion estimation with zero heap allocations:
/// Returns `(dr_sub, dc_sub, zoom, min_median_err, zero_shift_median_err)`.
pub fn estimate_subpatch_camera_motion_16x16(
    prev_patches: &[f32],
    cur_patches: &[f32],
) -> (f32, f32, f32, f32, f32) {
    let (cdr, cdc, _c_med, zero_med) = estimate_grid_shift_16x16(prev_patches, cur_patches);
    let mut best = (cdr as f32, cdc as f32, 1.0_f32, f32::INFINITY);
    let mut errs_buf = [0.0_f32; PHYSICS_NUM_PATCHES];

    for &odr in &[-0.5_f32, -0.25, 0.0, 0.25, 0.5] {
        let dr = cdr as f32 + odr;
        for &odc in &[-0.5_f32, -0.25, 0.0, 0.25, 0.5] {
            let dc = cdc as f32 + odc;
            let me =
                eval_bilinear_median_err(prev_patches, cur_patches, dr, dc, 1.0, &mut errs_buf);
            if me < best.3 {
                best = (dr, dc, 1.0, me);
            }
        }
    }
    let (bdr, bdc) = (best.0, best.1);
    for &z in &[0.97_f32, 1.03_f32] {
        let me = eval_bilinear_median_err(prev_patches, cur_patches, bdr, bdc, z, &mut errs_buf);
        if me < best.3 * 0.99 {
            best = (bdr, bdc, z, me);
        }
    }
    if zero_med <= best.3 * 1.02 + 1e-4 {
        best = (0.0, 0.0, 1.0, zero_med);
    }
    (best.0, best.1, best.2, best.3, zero_med)
}

/// Computes `(topk_mean_l1, median_l1)` over the interior overlapping region.
pub fn patch_residual_stats(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    margin: usize,
    top_k: usize,
) -> (f32, f32) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if pred_patches.len() < stride || tgt_patches.len() < stride {
        return (0.0, 0.0);
    }
    let m = margin.min(3);
    let mut errs = [0.0_f32; PHYSICS_NUM_PATCHES];
    let mut n = 0usize;
    for r in m..(PHYSICS_GRID_H - m) {
        for c in m..(PHYSICS_GRID_W - m) {
            let off = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
            let mut sum = 0.0_f32;
            for ch in 0..PHYSICS_PATCH_DIM {
                sum += (pred_patches[off + ch] - tgt_patches[off + ch]).abs();
            }
            errs[n] = sum / PHYSICS_PATCH_DIM as f32;
            n += 1;
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let k = top_k.clamp(1, n);
    let mid = n / 2;
    let slice = &mut errs[..n];
    slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = slice[mid];
    let top_start = n - k;
    slice.select_nth_unstable_by(top_start, |a, b| a.total_cmp(b));
    let topk_mean = slice[top_start..].iter().sum::<f32>() / k as f32;
    (topk_mean, med)
}

/// Computes `(topk_mean, median)` of `0.55 * l1 + 0.45 * (1 - cos)` per interior patch,
/// combining magnitude sensitivity with camera exposure/contrast invariance.
pub fn patch_residual_l1_cos_stats(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    margin: usize,
    top_k: usize,
) -> (f32, f32) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if pred_patches.len() < stride || tgt_patches.len() < stride {
        return (0.0, 0.0);
    }
    let m = margin.min(3);
    let mut errs = [0.0_f32; PHYSICS_NUM_PATCHES];
    let mut n = 0usize;
    for r in m..(PHYSICS_GRID_H - m) {
        for c in m..(PHYSICS_GRID_W - m) {
            let off = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
            let mut l1 = 0.0_f32;
            let mut dot = 0.0_f32;
            let mut np = 0.0_f32;
            let mut nt = 0.0_f32;
            for ch in 0..PHYSICS_PATCH_DIM {
                let a = pred_patches[off + ch];
                let b = tgt_patches[off + ch];
                l1 += (a - b).abs();
                dot += a * b;
                np += a * a;
                nt += b * b;
            }
            let cos_err = 1.0 - dot / ((np.sqrt() * nt.sqrt()) + 1e-6);
            errs[n] = 0.55 * (l1 / PHYSICS_PATCH_DIM as f32) + 0.45 * cos_err;
            n += 1;
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let k = top_k.clamp(1, n);
    let mid = n / 2;
    let slice = &mut errs[..n];
    slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = slice[mid];
    let top_start = n - k;
    slice.select_nth_unstable_by(top_start, |a, b| a.total_cmp(b));
    let topk_mean = slice[top_start..].iter().sum::<f32>() / k as f32;
    (topk_mean, med)
}

/// Computes `(topk_mean_l1, median_l1)` over the overlapping region after shifting `pred` by `(dr, dc)`.
pub fn cam_registered_topk_l1(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    dr: i32,
    dc: i32,
    top_k: usize,
) -> (f32, f32) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if pred_patches.len() < stride || tgt_patches.len() < stride {
        return (0.0, 0.0);
    }
    let mut errs = [0.0_f32; PHYSICS_NUM_PATCHES];
    let mut n = 0usize;
    for r in 0..PHYSICS_GRID_H as i32 {
        let nr = r + dr;
        if !(0..PHYSICS_GRID_H as i32).contains(&nr) {
            continue;
        }
        for c in 0..PHYSICS_GRID_W as i32 {
            let nc = c + dc;
            if !(0..PHYSICS_GRID_W as i32).contains(&nc) {
                continue;
            }
            let pi = (r as usize * PHYSICS_GRID_W + c as usize) * PHYSICS_PATCH_DIM;
            let qi = (nr as usize * PHYSICS_GRID_W + nc as usize) * PHYSICS_PATCH_DIM;
            let mut sum = 0.0_f32;
            for ch in 0..PHYSICS_PATCH_DIM {
                sum += (pred_patches[pi + ch] - tgt_patches[qi + ch]).abs();
            }
            errs[n] = sum / PHYSICS_PATCH_DIM as f32;
            n += 1;
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let k = top_k.clamp(1, n);
    let mid = n / 2;
    let slice = &mut errs[..n];
    slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = slice[mid];
    let top_start = n - k;
    slice.select_nth_unstable_by(top_start, |a, b| a.total_cmp(b));
    let topk_mean = slice[top_start..].iter().sum::<f32>() / k as f32;
    (topk_mean, med)
}

fn build_coord_grid_12() -> Vec<f32> {
    let mut out = Vec::with_capacity(PHYSICS_NUM_PATCHES * PHYSICS_COORD_DIM);
    let hm = (PHYSICS_GRID_H - 1).max(1) as f32;
    let wm = (PHYSICS_GRID_W - 1).max(1) as f32;
    let pi = std::f32::consts::PI;
    for r in 0..PHYSICS_GRID_H {
        let y = r as f32 / hm;
        for c in 0..PHYSICS_GRID_W {
            let x = c as f32 / wm;
            out.push(y);
            out.push(x);
            out.push(1.0 - y);
            out.push(1.0 - x);
            out.push((pi * y).sin());
            out.push((pi * y).cos());
            out.push((pi * x).sin());
            out.push((pi * x).cos());
            out.push((2.0 * pi * y).sin());
            out.push((2.0 * pi * y).cos());
            out.push((2.0 * pi * x).sin());
            out.push((2.0 * pi * x).cos());
        }
    }
    out
}

fn build_xy_coords_2() -> Vec<f32> {
    let mut out = Vec::with_capacity(PHYSICS_NUM_PATCHES * 2);
    let hm = (PHYSICS_GRID_H - 1).max(1) as f32;
    let wm = (PHYSICS_GRID_W - 1).max(1) as f32;
    for r in 0..PHYSICS_GRID_H {
        let y = r as f32 / hm;
        for c in 0..PHYSICS_GRID_W {
            let x = c as f32 / wm;
            out.push(y);
            out.push(x);
        }
    }
    out
}

fn build_neighbor_adj_256() -> Vec<f32> {
    let n = PHYSICS_NUM_PATCHES;
    let mut adj = vec![0.0_f32; n * n];
    for r in 0..PHYSICS_GRID_H {
        for c in 0..PHYSICS_GRID_W {
            let i = r * PHYSICS_GRID_W + c;
            if r > 0 {
                adj[i * n + (r - 1) * PHYSICS_GRID_W + c] = 0.25;
            }
            if r + 1 < PHYSICS_GRID_H {
                adj[i * n + (r + 1) * PHYSICS_GRID_W + c] = 0.25;
            }
            if c > 0 {
                adj[i * n + r * PHYSICS_GRID_W + (c - 1)] = 0.25;
            }
            if c + 1 < PHYSICS_GRID_W {
                adj[i * n + r * PHYSICS_GRID_W + (c + 1)] = 0.25;
            }
        }
    }
    adj
}

fn cam_vec8(
    dr: f32,
    dc: f32,
    zoom: f32,
    min_err: f32,
    zero_err: f32,
    prev_dr: f32,
    prev_dc: f32,
) -> [f32; PHYSICS_CAM_DIM] {
    let speed = (dr * dr + dc * dc).sqrt() / 2.83;
    [
        dr / 2.0,
        dc / 2.0,
        (zoom - 1.0) * 10.0,
        speed,
        min_err.min(2.0),
        zero_err.min(2.0),
        ((dr - prev_dr) / 2.0).clamp(-2.0, 2.0),
        ((dc - prev_dc) / 2.0).clamp(-2.0, 2.0),
    ]
}

// ---------------------------------------------------------------------------
// 3. Cached Static GPU Grids (Zero Per-Step Uploads)
// ---------------------------------------------------------------------------

/// Constant coordinate, identity, causal mask, 4-neighbor adjacency, and separable `5×5`
/// advection shift matrices cached once per device.
#[derive(Debug)]
pub struct PhysicsStaticGrids {
    pub c12: Tensor<3>,             // [1, 256, 12]
    pub xy_grid: Tensor<3>,         // [1, 256, 2]
    pub eye_k: Tensor<3>,           // [1, K, K]
    pub causal_mask: Tensor<4>,     // [1, 1, W, W]
    pub tp_eye: Tensor<2>,          // [W, W]
    pub adj_nbr: Tensor<3>,         // [1, 256, 256]
    pub shift_c: [Tensor<3>; 5],    // border-clamped column shifts [-2, -1, 0, 1, 2]
    pub shift_r: [Tensor<3>; 5],    // border-clamped row shifts [-2, -1, 0, 1, 2]
    pub adv_center_bias: Tensor<3>, // [1, 1, 5] = [0, 0, 3.5, 0, 0]
}

fn build_shift_matrix_1d(dc: i32, dr: i32) -> Vec<f32> {
    let n = PHYSICS_NUM_PATCHES;
    let mut m = vec![0.0_f32; n * n];
    for r in 0..PHYSICS_GRID_H as i32 {
        let sr = (r - dr).clamp(0, PHYSICS_GRID_H as i32 - 1) as usize;
        for c in 0..PHYSICS_GRID_W as i32 {
            let sc = (c - dc).clamp(0, PHYSICS_GRID_W as i32 - 1) as usize;
            let row = r as usize * PHYSICS_GRID_W + c as usize;
            let col = sr * PHYSICS_GRID_W + sc;
            m[row * n + col] = 1.0;
        }
    }
    m
}

impl PhysicsStaticGrids {
    pub fn new(device: &Device) -> Self {
        let mut eye_k = vec![0.0_f32; PHYSICS_NUM_SLOTS * PHYSICS_NUM_SLOTS];
        for i in 0..PHYSICS_NUM_SLOTS {
            eye_k[i * PHYSICS_NUM_SLOTS + i] = 1.0;
        }
        let w = PHYSICS_WINDOW_FRAMES;
        let mut causal = vec![0.0_f32; w * w];
        for i in 0..w {
            for j in (i + 1)..w {
                causal[i * w + j] = -1e4;
            }
        }
        let mut tp = vec![0.0_f32; w * w];
        for i in 0..w {
            tp[i * w + i] = 1.0;
        }
        let mk_c = |dc: i32| {
            Tensor::<3>::from_data(
                TensorData::new(
                    build_shift_matrix_1d(dc, 0),
                    [1, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                ),
                device,
            )
        };
        let mk_r = |dr: i32| {
            Tensor::<3>::from_data(
                TensorData::new(
                    build_shift_matrix_1d(0, dr),
                    [1, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                ),
                device,
            )
        };
        Self {
            c12: Tensor::<3>::from_data(
                TensorData::new(build_coord_grid_12(), [1, PHYSICS_NUM_PATCHES, PHYSICS_COORD_DIM]),
                device,
            ),
            xy_grid: Tensor::<3>::from_data(
                TensorData::new(build_xy_coords_2(), [1, PHYSICS_NUM_PATCHES, 2]),
                device,
            ),
            eye_k: Tensor::<3>::from_data(
                TensorData::new(eye_k, [1, PHYSICS_NUM_SLOTS, PHYSICS_NUM_SLOTS]),
                device,
            ),
            causal_mask: Tensor::<4>::from_data(TensorData::new(causal, [1, 1, w, w]), device),
            tp_eye: Tensor::<2>::from_data(TensorData::new(tp, [w, w]), device),
            adj_nbr: Tensor::<3>::from_data(
                TensorData::new(
                    build_neighbor_adj_256(),
                    [1, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                ),
                device,
            ),
            shift_c: [mk_c(-2), mk_c(-1), mk_c(0), mk_c(1), mk_c(2)],
            shift_r: [mk_r(-2), mk_r(-1), mk_r(0), mk_r(1), mk_r(2)],
            adv_center_bias: Tensor::<3>::from_data(
                TensorData::new(vec![0.0_f32, 0.0, 3.5, 0.0, 0.0], [1, 1, 5]),
                device,
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. `DinosaurSlotEncoder` (`R-340`) & Persistent `SlotPhysicsWorldModel` v2
// ---------------------------------------------------------------------------

/// Recurrent object-permanence state carried across frames (survives multi-second occlusions).
#[derive(Debug, Clone)]
pub struct PersistentSlotState {
    pub slots: Tensor<3>,     // [B, K, D]
    pub slot_app: Tensor<3>,  // [B, K, 320] domain-invariant pooled scene token dictionary
    pub obs_slots: Tensor<3>, // [B, K, D] unsmoothed perceptual slots for sharp DINO recon
    pub obs_xy: Tensor<3>,    // [B, K, 2]
    pub xy: Tensor<3>,        // [B, K, 2]
    pub vel_xy: Tensor<3>,    // [B, K, 2]
    pub presence: Tensor<3>,  // [B, K, 1]
    pub vis_gate: Tensor<3>,  // [B, K, 1]
    pub obs_mass: Tensor<3>,  // [B, K, 1]
    pub obs_masks: Tensor<3>, // [B, K, 256]
}

#[derive(Module, Debug)]
pub struct DecoderCrossAttnLayer {
    norm_q: LayerNorm,
    norm_kv: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    norm_nbr: LayerNorm,
    nbr_mix: Linear,
    norm_ff: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl DecoderCrossAttnLayer {
    pub fn new(device: &Device) -> Self {
        Self {
            norm_q: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            norm_kv: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            q_proj: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            k_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_DEC_DIM).init(device),
            v_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_DEC_DIM).init(device),
            out_proj: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            norm_nbr: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            nbr_mix: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            norm_ff: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            ff1: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_FF_DIM).init(device),
            ff2: LinearConfig::new(PHYSICS_FF_DIM, PHYSICS_DEC_DIM).init(device),
        }
    }

    /// Cross-attends 256 spatial patch queries against `K=12` slot tokens (tiny `[B, H, 256, K]`
    /// attention matrix, zero 4D `[B, K, 256, C]` tensors). Returns `(updated_h, mean_masks [B, K, 256])`.
    fn forward(
        &self,
        h: Tensor<3>,
        slot_tokens: Tensor<3>,
        adj_nbr: &Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [b, n, d] = h.dims();
        let [_bs, k, _ds] = slot_tokens.dims();
        let nh = PHYSICS_NUM_HEADS;
        let hd = PHYSICS_HEAD_DIM;

        let qn = self.norm_q.forward(h.clone());
        let kvn = self.norm_kv.forward(slot_tokens);
        let q = self
            .q_proj
            .forward(qn)
            .reshape([b, n, nh, hd])
            .swap_dims(1, 2); // [B, nh, 256, hd]
        let kk = self
            .k_proj
            .forward(kvn.clone())
            .reshape([b, k, nh, hd])
            .swap_dims(1, 2); // [B, nh, K, hd]
        let v = self
            .v_proj
            .forward(kvn)
            .reshape([b, k, nh, hd])
            .swap_dims(1, 2); // [B, nh, K, hd]

        let scale = (hd as f32).sqrt().recip();
        let logits = q.matmul(kk.swap_dims(2, 3)) * scale; // [B, nh, 256, K]
        let attn = activation::softmax(logits, 3); // sums to 1 across K slots
        let mean_masks = attn
            .clone()
            .mean_dim(1)
            .reshape([b, n, k])
            .swap_dims(1, 2); // [B, K, 256]

        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let h = h + self.out_proj.forward(ctx);

        // 4-neighbor spatial mixing via fixed [1, 256, 256] adjacency matrix (zero 4D cat).
        let nbr = adj_nbr
            .clone()
            .repeat_dim(0, b)
            .matmul(self.norm_nbr.forward(h.clone()));
        let h = h + self.nbr_mix.forward(nbr);

        let hf = self.norm_ff.forward(h.clone());
        let h = h + self.ff2.forward(activation::gelu(self.ff1.forward(hf)));
        (h, mean_masks)
    }
}

#[derive(Module, Debug)]
pub struct DinosaurSlotEncoder {
    in_proj1: Linear,
    in_norm1: LayerNorm,
    in_proj2: Linear,
    in_norm2: LayerNorm,
    slot_init: Linear,
    carry_proj: Linear,
    slot_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    upd_gate: Linear,
    upd_fc1: Linear,
    upd_fc2: Linear,
    // 2-layer multi-head cross-attention DINOSAUR patch decoder (zero 4D [B,K,256,C] tensors).
    pos_queries: Param<Tensor<3>>, // [1, 256, 256]
    dec_pos_proj: Linear,          // 12 -> 256
    dec_slot_xy: Linear,           // 2 -> 256
    dec_layer1: DecoderCrossAttnLayer,
    dec_layer2: DecoderCrossAttnLayer,
    dec_out_norm: LayerNorm,
    dec_out1: Linear, // 256 -> 384
    dec_out2: Linear, // 384 -> 320
}

impl DinosaurSlotEncoder {
    pub fn new(device: &Device) -> Self {
        let pos_q_data = TensorData::new(
            {
                let mut v = Vec::with_capacity(PHYSICS_NUM_PATCHES * PHYSICS_DEC_DIM);
                let mut s = 0x517c_c1b7_2722_0a95u64;
                for _ in 0..(PHYSICS_NUM_PATCHES * PHYSICS_DEC_DIM) {
                    s = s.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = s;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    z ^= z >> 31;
                    let x = ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 0.05;
                    v.push(x);
                }
                v
            },
            [1, PHYSICS_NUM_PATCHES, PHYSICS_DEC_DIM],
        );
        Self {
            in_proj1: LinearConfig::new(PHYSICS_PATCH_DIM + PHYSICS_COORD_DIM, PHYSICS_SLOT_DIM)
                .init(device),
            in_norm1: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            in_proj2: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            in_norm2: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_init: LinearConfig::new(PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM).init(device),
            carry_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            slot_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            q_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            k_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            v_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            upd_gate: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_SLOT_DIM).init(device),
            upd_fc1: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_SLOT_DIM).init(device),
            upd_fc2: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            pos_queries: Param::from_data(pos_q_data, device),
            dec_pos_proj: LinearConfig::new(PHYSICS_COORD_DIM, PHYSICS_DEC_DIM).init(device),
            dec_slot_xy: LinearConfig::new(2, PHYSICS_SLOT_DIM).init(device),
            dec_layer1: DecoderCrossAttnLayer::new(device),
            dec_layer2: DecoderCrossAttnLayer::new(device),
            dec_out_norm: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            dec_out1: LinearConfig::new(PHYSICS_DEC_DIM, 384).init(device),
            dec_out2: LinearConfig::new(384, PHYSICS_PATCH_DIM).init(device),
        }
    }

    /// Encodes `[N, 256, 320]` patches into `(k, v)` slot attention keys/values `[N, 256, D]`.
    /// Works identically for single frames `[B, 256, 320]` or batched windows `[B*W, 256, 320]`.
    pub fn encode_frame_kv(
        &self,
        patches: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>) {
        let [n, _n_cells, _] = patches.dims();
        let c12_t = grids.c12.clone().repeat_dim(0, n);
        let x_in = Tensor::cat(vec![patches, c12_t], 2);
        let h1 = self
            .in_norm1
            .forward(activation::gelu(self.in_proj1.forward(x_in)));
        let feats = self
            .in_norm2
            .forward(h1.clone() + activation::gelu(self.in_proj2.forward(h1)));
        let k = self.k_proj.forward(feats.clone());
        let v = self.v_proj.forward(feats);
        (k, v)
    }

    /// Runs `3`-iteration competitive Slot Attention from precomputed `(k, v)`.
    pub fn bind_slots_from_kv(
        &self,
        k: Tensor<3>,
        v: Tensor<3>,
        prev_slots: Option<Tensor<3>>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, n_cells, _] = k.dims();
        let dev = k.device();

        let mut slots = if let Some(ps) = prev_slots {
            self.slot_norm
                .forward(ps.clone() + self.carry_proj.forward(ps) * 0.25)
        } else {
            let eye_t = grids.eye_k.clone().repeat_dim(0, b);
            self.slot_norm.forward(self.slot_init.forward(eye_t))
        };

        let scale = (PHYSICS_SLOT_DIM as f32).sqrt().recip();
        let kt = k.swap_dims(1, 2); // [B, D, 256]
        let mut last_masks = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, n_cells], &dev);

        for _ in 0..PHYSICS_SLOT_ITERS {
            let s_norm = self.slot_norm.forward(slots.clone());
            let q = self.q_proj.forward(s_norm); // [B, K, D]
            let logits = q.matmul(kt.clone()) * scale; // [B, K, 256]
            let attn = activation::softmax(logits, 1); // competitive across slots (dim 1)
            last_masks = attn.clone();
            let denom = attn.clone().sum_dim(2) + 1e-5; // [B, K, 1]
            let updates = attn.matmul(v.clone()) / denom; // [B, K, D]
            let cat = Tensor::cat(vec![slots.clone(), updates], 2);
            let gate = activation::sigmoid(self.upd_gate.forward(cat.clone()));
            let cand = self
                .upd_fc2
                .forward(activation::gelu(self.upd_fc1.forward(cat)));
            slots = self.slot_norm.forward(slots + gate * cand);
        }

        let xy_grid = grids.xy_grid.clone().repeat_dim(0, b);
        let mass = last_masks.clone().sum_dim(2) + 1e-5;
        let xy = last_masks.clone().matmul(xy_grid) / mass;
        (slots, xy, last_masks)
    }

    /// Runs `3`-iteration competitive Slot Attention over `[B, 256, 320]` patches.
    pub fn bind_frame_slots(
        &self,
        patches: Tensor<3>,
        prev_slots: Option<Tensor<3>>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let (k, v) = self.encode_frame_kv(patches, grids);
        self.bind_slots_from_kv(k, v, prev_slots, grids)
    }

    /// 2-layer multi-head cross-attention `DINOSAUR` patch decoder (strictly 3D tensors).
    /// Returns `(recon_patches [B, 256, 320], masks [B, K, 256])`.
    pub fn decode_patches_with_masks(
        &self,
        slots: Tensor<3>,
        xy: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>) {
        let [b, _k, _d] = slots.dims();
        let slot_tokens = self.slot_norm.forward(slots) + self.dec_slot_xy.forward(xy);
        let q0 = self.pos_queries.val().repeat_dim(0, b)
            + self.dec_pos_proj.forward(grids.c12.clone().repeat_dim(0, b));
        let (h1, _m1) = self.dec_layer1.forward(q0, slot_tokens.clone(), &grids.adj_nbr);
        let (h2, m2) = self.dec_layer2.forward(h1, slot_tokens, &grids.adj_nbr);
        let h_out = activation::gelu(self.dec_out1.forward(self.dec_out_norm.forward(h2)));
        let recon = self.dec_out2.forward(h_out);
        (recon, m2)
    }

    pub fn decode_patches(
        &self,
        slots: Tensor<3>,
        xy: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> Tensor<3> {
        self.decode_patches_with_masks(slots, xy, grids).0
    }
}

#[derive(Module, Debug)]
pub struct SlotPhysicsBlock {
    norm_s: LayerNorm,
    qkv_s: Linear,
    out_s: Linear,
    norm_t: LayerNorm,
    qkv_t: Linear,
    out_t: Linear,
    norm_f: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl SlotPhysicsBlock {
    pub fn new(device: &Device) -> Self {
        Self {
            norm_s: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            qkv_s: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM * 3).init(device),
            out_s: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            norm_t: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            qkv_t: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM * 3).init(device),
            out_t: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            norm_f: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            ff1: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_FF_DIM).init(device),
            ff2: LinearConfig::new(PHYSICS_FF_DIM, PHYSICS_SLOT_DIM).init(device),
        }
    }

    fn mha_3d(
        x: Tensor<3>,
        qkv_lin: &Linear,
        out_lin: &Linear,
        causal_mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let [n, seq, d] = x.dims();
        let qkv = qkv_lin.forward(x);
        let q = qkv
            .clone()
            .slice([0..n, 0..seq, 0..d])
            .reshape([n, seq, PHYSICS_NUM_HEADS, PHYSICS_HEAD_DIM])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..n, 0..seq, d..2 * d])
            .reshape([n, seq, PHYSICS_NUM_HEADS, PHYSICS_HEAD_DIM])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..n, 0..seq, 2 * d..3 * d])
            .reshape([n, seq, PHYSICS_NUM_HEADS, PHYSICS_HEAD_DIM])
            .swap_dims(1, 2);
        let scale = (PHYSICS_HEAD_DIM as f32).sqrt().recip();
        let mut att = q.matmul(k.swap_dims(2, 3)) * scale;
        if let Some(mask_t) = causal_mask {
            att = att + mask_t.clone();
        }
        let p = activation::softmax(att, 3);
        let ctx = p.matmul(v).swap_dims(1, 2).reshape([n, seq, d]);
        out_lin.forward(ctx)
    }

    pub fn forward(&self, x: Tensor<4>, grids: &PhysicsStaticGrids) -> Tensor<4> {
        let [b, t, k, d] = x.dims();
        let xs = x.clone().reshape([b * t, k, d]);
        let hs = Self::mha_3d(self.norm_s.forward(xs), &self.qkv_s, &self.out_s, None)
            .reshape([b, t, k, d]);
        let x = x + hs;

        let xt = x.clone().swap_dims(1, 2).reshape([b * k, t, d]);
        let mask_opt = (t == PHYSICS_WINDOW_FRAMES).then_some(&grids.causal_mask);
        let ht = Self::mha_3d(
            self.norm_t.forward(xt),
            &self.qkv_t,
            &self.out_t,
            mask_opt,
        )
        .reshape([b, k, t, d])
        .swap_dims(1, 2);
        let x = x + ht;

        let xf = self.norm_f.forward(x.clone());
        x + self.ff2.forward(activation::gelu(self.ff1.forward(xf)))
    }
}

/// Slot-conditioned separable `5×5` advection + domain-invariant convex `slot_app` dictionary
/// readout + tiny bounded `±0.08` fine residual (prevents OOD CLEVRER feature hallucinations on
/// unseen 3D textures). Strictly 3D tensors, zero 4D `[B, K, 256, C]`.
#[derive(Module, Debug)]
pub struct SpatialPatchDynamicsPredictor {
    in_proj: Linear,
    in_norm: LayerNorm,
    slot_cond_proj: Linear,
    layer1: DecoderCrossAttnLayer,
    layer2: DecoderCrossAttnLayer,
    out_norm: LayerNorm,
    adv_x_head: Linear,
    adv_y_head: Linear,
    fine_head: Linear,
    gate_head: Linear,
}

impl SpatialPatchDynamicsPredictor {
    pub fn new(device: &Device) -> Self {
        Self {
            in_proj: LinearConfig::new(PHYSICS_PATCH_DIM * 3 + PHYSICS_COORD_DIM, PHYSICS_DEC_DIM)
                .init(device),
            in_norm: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            slot_cond_proj: LinearConfig::new(PHYSICS_SLOT_DIM + 3, PHYSICS_SLOT_DIM).init(device),
            layer1: DecoderCrossAttnLayer::new(device),
            layer2: DecoderCrossAttnLayer::new(device),
            out_norm: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            adv_x_head: LinearConfig::new(PHYSICS_DEC_DIM, 5).init(device),
            adv_y_head: LinearConfig::new(PHYSICS_DEC_DIM, 5).init(device),
            fine_head: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_PATCH_DIM).init(device),
            gate_head: LinearConfig::new(PHYSICS_DEC_DIM, 1).init(device),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        f0: Tensor<3>,
        f1: Tensor<3>,
        f2: Tensor<3>,
        next_slots: Tensor<3>,
        next_xy: Tensor<3>,
        next_pres: Tensor<3>,
        slot_app: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> Tensor<3> {
        let [b, _n, _c] = f0.dims();
        let d1 = f0.clone() - f1.clone();
        let d2 = f1 - f2;
        let c12_b = grids.c12.clone().repeat_dim(0, b);
        let x = Tensor::cat(vec![f0.clone(), d1, d2, c12_b], 2);
        let h0 = self
            .in_norm
            .forward(activation::gelu(self.in_proj.forward(x)));
        let slot_tok = self
            .slot_cond_proj
            .forward(Tensor::cat(vec![next_slots, next_xy, next_pres], 2));
        let (h1, _) = self.layer1.forward(h0, slot_tok.clone(), &grids.adj_nbr);
        let (h2, attn_masks) = self.layer2.forward(h1, slot_tok, &grids.adj_nbr);
        let ho = self.out_norm.forward(h2);

        // Separable 5×5 soft advection initialized near identity via `adv_center_bias`.
        let ax = activation::softmax(
            self.adv_x_head.forward(ho.clone()) + grids.adv_center_bias.clone(),
            2,
        ); // [B, 256, 5]
        let mut f_h = grids.shift_c[0].clone().repeat_dim(0, b).matmul(f0.clone())
            * ax.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, 0..1]);
        for (k, sc) in grids.shift_c.iter().enumerate().skip(1) {
            let shifted = sc.clone().repeat_dim(0, b).matmul(f0.clone());
            let w_k = ax.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, k..(k + 1)]);
            f_h = f_h + shifted * w_k;
        }

        let ay = activation::softmax(
            self.adv_y_head.forward(ho.clone()) + grids.adv_center_bias.clone(),
            2,
        ); // [B, 256, 5]
        let mut f_adv = grids.shift_r[0].clone().repeat_dim(0, b).matmul(f_h.clone())
            * ay.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, 0..1]);
        for (k, sr) in grids.shift_r.iter().enumerate().skip(1) {
            let shifted = sr.clone().repeat_dim(0, b).matmul(f_h.clone());
            let w_k = ay.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, k..(k + 1)]);
            f_adv = f_adv + shifted * w_k;
        }

        // Convex blend of the video's own persistent slot tokens + tiny bounded ±0.08 fine residual.
        let slot_readout = attn_masks.swap_dims(1, 2).matmul(slot_app); // [B, 256, 320]
        let fine = activation::tanh(self.fine_head.forward(ho.clone())) * 0.08;
        let fg_gate = activation::sigmoid(self.gate_head.forward(ho).add_scalar(-2.0));
        let inv_fg = fg_gate.clone().neg() + 1.0;
        f_adv * inv_fg + (slot_readout + fine) * fg_gate
    }
}

#[derive(Module, Debug)]
pub struct SlotPhysicsWorldModel {
    pub encoder: DinosaurSlotEncoder,
    cam_proj: Linear,
    next_cam_proj: Linear,
    xy_vel_proj: Linear,
    temporal_pos: Linear,
    blocks: Vec<SlotPhysicsBlock>,
    final_norm: LayerNorm,
    slot_delta_head: Linear,
    xy_delta_head: Linear,
    pres_pred_head: Linear,
    vis_gate_head: Linear,
    presence_head: Linear,
    pub patch_dynamics: SpatialPatchDynamicsPredictor,
}

impl SlotPhysicsWorldModel {
    pub fn new(device: &Device) -> Self {
        let blocks = (0..PHYSICS_NUM_BLOCKS)
            .map(|_| SlotPhysicsBlock::new(device))
            .collect();
        Self {
            encoder: DinosaurSlotEncoder::new(device),
            cam_proj: LinearConfig::new(PHYSICS_CAM_DIM, PHYSICS_SLOT_DIM).init(device),
            next_cam_proj: LinearConfig::new(PHYSICS_CAM_DIM, PHYSICS_SLOT_DIM).init(device),
            xy_vel_proj: LinearConfig::new(4, PHYSICS_SLOT_DIM).init(device),
            temporal_pos: LinearConfig::new(PHYSICS_WINDOW_FRAMES, PHYSICS_SLOT_DIM).init(device),
            blocks,
            final_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            xy_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, 2).init(device),
            pres_pred_head: LinearConfig::new(PHYSICS_SLOT_DIM, 1).init(device),
            vis_gate_head: LinearConfig::new(PHYSICS_SLOT_DIM * 2 + 6, 1).init(device),
            presence_head: LinearConfig::new(PHYSICS_SLOT_DIM + 3, 1).init(device),
            patch_dynamics: SpatialPatchDynamicsPredictor::new(device),
        }
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Camera-compensated inertial object-file update (`M133b` v6+):
    /// `cam_delta_xy` uses `[y, x] = [-dr / 15.0, -dc / 15.0]` so static background shifts
    /// `cur ≈ prev shifted by +dr, +dc` yield `coasted_xy = pr.xy + pr.vel_xy - cam_delta_xy`.
    fn finish_persistent_step(
        &self,
        obs_slots: Tensor<3>,
        obs_xy: Tensor<3>,
        obs_masks: Tensor<3>,
        patches_t: &Tensor<3>,
        prior: Option<&PersistentSlotState>,
        cam_delta_xy: Option<&Tensor<3>>,
    ) -> PersistentSlotState {
        let [b, k, _] = obs_slots.dims();
        let dev = obs_slots.device();
        let obs_mass = obs_masks.clone().mean_dim(2); // [B, K, 1]
        let w_pool = obs_masks.clone() / (obs_masks.clone().sum_dim(2) + 1e-5); // [B, K, 256]
        let obs_app = w_pool.matmul(patches_t.clone()); // [B, K, 320]

        let obs_slots_keep = obs_slots.clone();
        let obs_xy_keep = obs_xy.clone();
        let (slots, slot_app, xy, vel_xy, vis_gate, prior_presence) = if let Some(pr) = prior {
            let cam_d = cam_delta_xy
                .cloned()
                .unwrap_or_else(|| Tensor::<3>::zeros([b, 1, 2], &dev))
                .repeat_dim(1, k);
            let coasted_xy: Tensor<3> =
                (pr.xy.clone() + pr.vel_xy.clone() - cam_d.clone()).clamp(0.0, 1.0);
            let slot_l1 = (obs_slots.clone() - pr.slots.clone()).abs().mean_dim(2);
            let dot = (obs_slots.clone() * pr.slots.clone()).sum_dim(2);
            let n1 = (obs_slots.clone() * obs_slots.clone())
                .sum_dim(2)
                .add_scalar(1e-6)
                .sqrt();
            let n2 = (pr.slots.clone() * pr.slots.clone())
                .sum_dim(2)
                .add_scalar(1e-6)
                .sqrt();
            let slot_cos = dot / (n1 * n2);
            let xy_diff = obs_xy.clone() - coasted_xy.clone();
            let xy_dist = (xy_diff.clone() * xy_diff)
                .sum_dim(2)
                .add_scalar(1e-6)
                .sqrt();
            let mass_drop =
                activation::relu(pr.presence.clone() * 0.022 - obs_mass.clone()) * 40.0;

            let gate_in = Tensor::cat(
                vec![
                    obs_slots.clone(),
                    pr.slots.clone(),
                    obs_mass.clone(),
                    pr.presence.clone(),
                    mass_drop,
                    slot_l1,
                    slot_cos,
                    xy_dist,
                ],
                2,
            );
            // Partition K=16 into PHYSICS_FG_SLOTS (0..6) foreground object files with
            // lossless occlusion coasting + 10 always-open background context slots (6..16).
            let learned_vis = activation::sigmoid(self.vis_gate_head.forward(gate_in));
            let obs_vis_cap = activation::sigmoid((obs_mass.clone() - 0.007) * 240.0);
            let one_m_pres = pr.presence.clone().neg() + 1.0;
            let one_m_cap = obs_vis_cap.clone().neg() + 1.0;
            let vis_fg_all =
                (learned_vis.clone() * (obs_vis_cap + one_m_pres * one_m_cap)).clamp(0.0, 1.0);
            let vis_bg_all = (learned_vis * 0.5 + 0.5).clamp(0.5, 1.0);
            let vis = Tensor::cat(
                vec![
                    vis_fg_all.slice([0..b, 0..PHYSICS_FG_SLOTS, 0..1]),
                    vis_bg_all.slice([0..b, PHYSICS_FG_SLOTS..k, 0..1]),
                ],
                1,
            );
            let inv_vis = vis.clone().neg() + 1.0;

            let blended_slots = obs_slots * vis.clone() + pr.slots.clone() * inv_vis.clone();
            let blended_app = obs_app * vis.clone() + pr.slot_app.clone() * inv_vis.clone();
            let blended_xy: Tensor<3> = obs_xy.clone() * vis.clone() + coasted_xy * inv_vis.clone();

            // World-frame velocity when visible; retain 0.95x inertial velocity while occluded.
            let obs_world_vel = (obs_xy - pr.xy.clone()) + cam_d;
            let vis_vel = pr.vel_xy.clone() * 0.35 + obs_world_vel * 0.65;
            let coasted_vel = pr.vel_xy.clone() * 0.95;
            let vel = vis_vel * vis.clone() + coasted_vel * inv_vis;
            (blended_slots, blended_app, blended_xy, vel, vis, pr.presence.clone())
        } else {
            let vel = Tensor::<3>::zeros([b, k, 2], &dev);
            let vis = Tensor::<3>::ones([b, k, 1], &dev);
            let pr_pres = activation::sigmoid((obs_mass.clone() - 0.015) * 150.0);
            (obs_slots, obs_app, obs_xy, vel, vis, pr_pres)
        };

        let pres_in = Tensor::cat(vec![slots.clone(), obs_mass.clone(), vis_gate.clone(), prior_presence], 2);
        let presence = activation::sigmoid(self.presence_head.forward(pres_in));
        PersistentSlotState {
            slots,
            slot_app,
            obs_slots: obs_slots_keep,
            obs_xy: obs_xy_keep,
            xy,
            vel_xy,
            presence,
            vis_gate,
            obs_mass,
            obs_masks,
        }
    }

    pub fn step_persistent_slots_from_kv(
        &self,
        k: Tensor<3>,
        v: Tensor<3>,
        patches_t: &Tensor<3>,
        prior: Option<&PersistentSlotState>,
        cam_delta_xy: Option<&Tensor<3>>,
        grids: &PhysicsStaticGrids,
    ) -> PersistentSlotState {
        let prior_slots = prior.map(|p| p.slots.clone());
        let (obs_slots, obs_xy, obs_masks) =
            self.encoder.bind_slots_from_kv(k, v, prior_slots, grids);
        self.finish_persistent_step(obs_slots, obs_xy, obs_masks, patches_t, prior, cam_delta_xy)
    }

    pub fn step_persistent_slots(
        &self,
        patches_t: Tensor<3>,
        prior: Option<&PersistentSlotState>,
        cam_delta_xy: Option<&Tensor<3>>,
        grids: &PhysicsStaticGrids,
    ) -> PersistentSlotState {
        let prior_slots = prior.map(|p| p.slots.clone());
        let (obs_slots, obs_xy, obs_masks) =
            self.encoder
                .bind_frame_slots(patches_t.clone(), prior_slots, grids);
        self.finish_persistent_step(obs_slots, obs_xy, obs_masks, &patches_t, prior, cam_delta_xy)
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_next_step_advect(
        &self,
        slot_win: Tensor<4>,
        xy_win: Tensor<4>,
        vel_win: Tensor<4>,
        cam_win: Tensor<3>,
        next_cam: Tensor<2>,
        slot_app: Tensor<3>,
        cur_patches: Tensor<3>,
        prev1_patches: Tensor<3>,
        prev2_patches: Tensor<3>,
        w_warp: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, w, k, d] = slot_win.dims();
        let cam_emb = self
            .cam_proj
            .forward(cam_win)
            .reshape([b, w, 1, d])
            .repeat_dim(2, k);
        let next_cam_emb = self
            .next_cam_proj
            .forward(next_cam)
            .reshape([b, 1, 1, d])
            .repeat_dim(1, w)
            .repeat_dim(2, k);
        let xy_vel = Tensor::cat(vec![xy_win.clone(), vel_win], 3);
        let xy_emb = self.xy_vel_proj.forward(xy_vel) * 0.25;

        let tp_emb = self
            .temporal_pos
            .forward(grids.tp_eye.clone())
            .reshape([1, w, 1, d])
            .repeat_dim(0, b)
            .repeat_dim(2, k);

        let mut h = slot_win.clone() + cam_emb + next_cam_emb * 0.35 + xy_emb + tp_emb;
        for blk in &self.blocks {
            h = blk.forward(h, grids);
        }
        let h_last = self
            .final_norm
            .forward(h.slice([0..b, (w - 1)..w, 0..k, 0..d]).reshape([b, k, d]));
        let last_slot = slot_win
            .slice([0..b, (w - 1)..w, 0..k, 0..d])
            .reshape([b, k, d]);
        let last_xy = xy_win
            .slice([0..b, (w - 1)..w, 0..k, 0..2])
            .reshape([b, k, 2]);
        let next_slots = self
            .encoder
            .slot_norm
            .forward(last_slot + self.slot_delta_head.forward(h_last.clone()) * 0.5);
        let next_xy = last_xy + self.xy_delta_head.forward(h_last.clone()) * 0.25;
        let next_pres = activation::sigmoid(self.pres_pred_head.forward(h_last));

        // Warp the 3-frame patch history into target frame `t+1` coordinates.
        let f0 = w_warp.clone().matmul(cur_patches);
        let f1 = w_warp.clone().matmul(prev1_patches);
        let f2 = w_warp.matmul(prev2_patches);
        let next_patches = self.patch_dynamics.forward(
            f0.clone(),
            f1.clone(),
            f2,
            next_slots.clone(),
            next_xy.clone(),
            next_pres.clone(),
            slot_app,
            grids,
        );
        (next_slots, next_xy, next_pres, next_patches, f0, f1)
    }

    /// Runs an open-loop autoregressive rollout of length `horizon` using camera-stabilized
    /// 3-frame history and domain-invariant convex `slot_app` dictionary readout.
    /// Returns `Vec<(next_slots, next_xy, next_pres, next_patches)>`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_multi_step(
        &self,
        mut slot_win: Tensor<4>,
        mut xy_win: Tensor<4>,
        mut vel_win: Tensor<4>,
        mut cam_win: Tensor<3>,
        future_cams: &[Tensor<2>],
        future_warps: &[Tensor<3>],
        slot_app: Tensor<3>,
        mut cur_patches: Tensor<3>,
        mut prev1_patches: Tensor<3>,
        mut prev2_patches: Tensor<3>,
        horizon: usize,
        grids: &PhysicsStaticGrids,
    ) -> Vec<(Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>)> {
        let [b, w, k, d] = slot_win.dims();
        let steps = horizon.min(future_cams.len()).min(future_warps.len());
        let mut out = Vec::with_capacity(steps);
        for hi in 0..steps {
            let next_cam = &future_cams[hi];
            let w_warp = &future_warps[hi];
            let (ns, nx, npr, np, f0, f1) = self.predict_next_step_advect(
                slot_win.clone(),
                xy_win.clone(),
                vel_win.clone(),
                cam_win.clone(),
                next_cam.clone(),
                slot_app.clone(),
                cur_patches,
                prev1_patches,
                prev2_patches,
                w_warp.clone(),
                grids,
            );
            let prev_xy = xy_win
                .clone()
                .slice([0..b, (w - 1)..w, 0..k, 0..2])
                .reshape([b, k, 2]);
            // Keep vel_win in the same camera-compensated world frame as finish_persistent_step.
            let next_cam_d = next_cam
                .clone()
                .slice([0..b, 0..2])
                .reshape([b, 1, 2])
                .repeat_dim(1, k)
                * (-2.0 / 15.0);
            let nv = (nx.clone() - prev_xy) + next_cam_d;
            slot_win = Tensor::cat(
                vec![
                    slot_win.slice([0..b, 1..w, 0..k, 0..d]),
                    ns.clone().reshape([b, 1, k, d]),
                ],
                1,
            );
            xy_win = Tensor::cat(
                vec![
                    xy_win.slice([0..b, 1..w, 0..k, 0..2]),
                    nx.clone().reshape([b, 1, k, 2]),
                ],
                1,
            );
            vel_win = Tensor::cat(
                vec![
                    vel_win.slice([0..b, 1..w, 0..k, 0..2]),
                    nv.reshape([b, 1, k, 2]),
                ],
                1,
            );
            cam_win = Tensor::cat(
                vec![
                    cam_win.slice([0..b, 1..w, 0..PHYSICS_CAM_DIM]),
                    next_cam.clone().reshape([b, 1, PHYSICS_CAM_DIM]),
                ],
                1,
            );
            prev2_patches = f1;
            prev1_patches = f0;
            cur_patches = np.clone();
            out.push((ns, nx, npr, np));
        }
        out
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)?;
        let meta_path = path.with_extension("meta.json");
        let meta = serde_json::json!({
            "milestone": "M133b",
            "version": 6,
            "grid": [PHYSICS_GRID_H, PHYSICS_GRID_W],
            "patch_dim": PHYSICS_PATCH_DIM,
            "num_slots": PHYSICS_NUM_SLOTS,
            "slot_dim": PHYSICS_SLOT_DIM,
            "dec_dim": PHYSICS_DEC_DIM,
            "coord_dim": PHYSICS_COORD_DIM,
            "cam_dim": PHYSICS_CAM_DIM,
            "window_frames": PHYSICS_WINDOW_FRAMES,
            "clip_frames": PHYSICS_CLIP_FRAMES,
            "rollout_horizon": PHYSICS_ROLLOUT_HORIZON,
            "blocks": PHYSICS_NUM_BLOCKS,
            "heads": PHYSICS_NUM_HEADS,
            "params": self.param_count(),
            "refs": ["R-182", "R-338", "R-339", "R-340"],
        });
        if let Ok(body) = serde_json::to_string_pretty(&meta) {
            let _ = fs::write(meta_path, body);
        }
        Ok(())
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

// ---------------------------------------------------------------------------
// 5. Multi-Horizon Camera-Invariant Persistent-Slot VoE Inference (9 Arms)
// ---------------------------------------------------------------------------

pub const M133_ARM_NAMES: [&str; 9] = [
    "slot_pred_voe_max",
    "slot_pred_voe_smooth3",
    "slot_xy_voe_max",
    "patch_cam_inv_voe_max",
    "patch_cam_inv_voe_smooth3",
    "m133_hybrid_voe",
    "ctrl_copy_last_256",
    "ctrl_cam_reg_copy_last_256",
    "ctrl_inertia_256",
];

fn smooth2_max(xs: &[f32]) -> f32 {
    if xs.len() < 2 {
        return xs.iter().copied().fold(0.0_f32, f32::max);
    }
    xs.windows(2)
        .map(|w| (w[0] + w[1]) * 0.5)
        .fold(0.0_f32, f32::max)
}

fn peak_smooth2(xs: &[f32]) -> f32 {
    0.55 * slice_max(xs) + 0.45 * smooth2_max(xs)
}

fn normalize_temporal_floor(xs: &[f32], floor: f32) -> Vec<f32> {
    let med = vec_median(xs);
    let denom = med * 1.15 + floor;
    xs.iter().map(|&v| (v - med).max(0.0) / denom).collect()
}

#[inline]
fn l1_patch320(a: &[f32], b: &[f32], idx: usize) -> f32 {
    let off = idx * PHYSICS_PATCH_DIM;
    let mut s = 0.0_f32;
    for ch in 0..PHYSICS_PATCH_DIM {
        s += (a[off + ch] - b[off + ch]).abs();
    }
    s / PHYSICS_PATCH_DIM as f32
}

fn band_median_err(
    pred: &[f32],
    tgt: &[f32],
    valid: &[f32; PHYSICS_NUM_PATCHES],
    rows: std::ops::Range<usize>,
    shift: (f32, f32),
    errs_buf: &mut [f32; PHYSICS_NUM_PATCHES],
) -> Option<f32> {
    let (r_start, r_end) = (rows.start, rows.end);
    let (dr, dc) = shift;
    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    let mut n = 0usize;
    for r in r_start..r_end {
        let sr = r as f32 - dr;
        if sr < 0.0 || sr > h - 1.0001 {
            continue;
        }
        let r0 = sr.floor() as usize;
        let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
        let fy = sr - r0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;
        for c in 1..(PHYSICS_GRID_W - 1) {
            if valid[r * PHYSICS_GRID_W + c] < 0.85 {
                continue;
            }
            let sc = c as f32 - dc;
            if sc < 0.0 || sc > w - 1.0001 {
                continue;
            }
            let c0 = sc.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc - c0 as f32;
            let w00 = wy0 * (1.0 - fx);
            let w01 = wy0 * fx;
            let w10 = wy1 * (1.0 - fx);
            let w11 = wy1 * fx;
            let o00 = (r0 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o01 = (r0 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let o10 = (r1 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o11 = (r1 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let qi = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
            let mut sum = 0.0_f32;
            let mut cnt = 0usize;
            let mut ch = 0usize;
            while ch < PHYSICS_PATCH_DIM {
                let pv = pred[o00 + ch] * w00
                    + pred[o01 + ch] * w01
                    + pred[o10 + ch] * w10
                    + pred[o11 + ch] * w11;
                sum += (pv - tgt[qi + ch]).abs();
                cnt += 1;
                ch += 16;
            }
            errs_buf[n] = sum / cnt.max(1) as f32;
            n += 1;
        }
    }
    if n < 20 {
        None
    } else {
        Some(median_in_place(&mut errs_buf[..n]))
    }
}

/// Fits a robust two-band (upper sky/wall vs lower 3D ground plane) residual shift to cancel
/// perspective depth parallax under moving cameras. Median error over `>= 49` patches stays
/// immune to localized foreground VoE anomalies.
fn align_pred_ground_parallax_16x16(
    pred: &[f32],
    tgt: &[f32],
    valid: &[f32; PHYSICS_NUM_PATCHES],
    out: &mut [f32],
) {
    let mut errs_buf = [0.0_f32; PHYSICS_NUM_PATCHES];
    let top_shifts = [-0.75_f32, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75];
    let bot_shifts = [-1.0_f32, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];

    let mut best_top = (0.0_f32, 0.0_f32);
    if let Some(base_top) = band_median_err(pred, tgt, valid, 1..8, (0.0, 0.0), &mut errs_buf) {
        let mut best_err = base_top;
        for &dr in &top_shifts {
            for &dc in &top_shifts {
                if dr == 0.0 && dc == 0.0 {
                    continue;
                }
                if let Some(err) = band_median_err(pred, tgt, valid, 1..8, (dr, dc), &mut errs_buf)
                {
                    let score = err + 0.0015 * (dr.abs() + dc.abs());
                    if score < best_err * 0.99 {
                        best_err = score;
                        best_top = (dr, dc);
                    }
                }
            }
        }
    }

    let mut best_bot = (0.0_f32, 0.0_f32);
    if let Some(base_bot) = band_median_err(pred, tgt, valid, 8..15, (0.0, 0.0), &mut errs_buf) {
        let mut best_err = base_bot;
        for &dr in &bot_shifts {
            for &dc in &bot_shifts {
                if dr == 0.0 && dc == 0.0 {
                    continue;
                }
                if let Some(err) =
                    band_median_err(pred, tgt, valid, 8..15, (dr, dc), &mut errs_buf)
                {
                    let score = err + 0.0015 * (dr.abs() + dc.abs());
                    if score < best_err * 0.99 {
                        best_err = score;
                        best_bot = (dr, dc);
                    }
                }
            }
        }
    }

    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if best_top == (0.0, 0.0) && best_bot == (0.0, 0.0) {
        out[..stride].copy_from_slice(&pred[..stride]);
        return;
    }

    let h = PHYSICS_GRID_H as f32;
    let w = PHYSICS_GRID_W as f32;
    for r in 0..PHYSICS_GRID_H {
        let alpha = r as f32 / (PHYSICS_GRID_H - 1).max(1) as f32;
        let dr_r = best_top.0 * (1.0 - alpha) + best_bot.0 * alpha;
        let dc_r = best_top.1 * (1.0 - alpha) + best_bot.1 * alpha;
        let sr = (r as f32 - dr_r).clamp(0.0, h - 1.0001);
        let r0 = sr.floor() as usize;
        let r1 = (r0 + 1).min(PHYSICS_GRID_H - 1);
        let fy = sr - r0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;
        for c in 0..PHYSICS_GRID_W {
            let sc = (c as f32 - dc_r).clamp(0.0, w - 1.0001);
            let c0 = sc.floor() as usize;
            let c1 = (c0 + 1).min(PHYSICS_GRID_W - 1);
            let fx = sc - c0 as f32;
            let w00 = wy0 * (1.0 - fx);
            let w01 = wy0 * fx;
            let w10 = wy1 * (1.0 - fx);
            let w11 = wy1 * fx;
            let o00 = (r0 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o01 = (r0 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let o10 = (r1 * PHYSICS_GRID_W + c0) * PHYSICS_PATCH_DIM;
            let o11 = (r1 * PHYSICS_GRID_W + c1) * PHYSICS_PATCH_DIM;
            let dst = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
            for ch in 0..PHYSICS_PATCH_DIM {
                out[dst + ch] = pred[o00 + ch] * w00
                    + pred[o01 + ch] * w01
                    + pred[o10 + ch] * w10
                    + pred[o11 + ch] * w11;
            }
        }
    }
}

fn smooth3_max(xs: &[f32]) -> f32 {
    if xs.len() < 3 {
        return xs.iter().copied().fold(0.0_f32, f32::max);
    }
    xs.windows(3)
        .map(|w| (w[0] + w[1] + w[2]) / 3.0)
        .fold(0.0_f32, f32::max)
}

fn slice_max(xs: &[f32]) -> f32 {
    xs.iter().copied().fold(0.0_f32, f32::max)
}

fn vec_median(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 1.0;
    }
    let mut v = xs.to_vec();
    median_in_place(&mut v).max(1e-5)
}

fn tensor_to_f32_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, WorkspaceError> {
    t.try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
}

/// Computes all 9 `M133b` multi-horizon camera-invariant VoE arms for a batch of `B` videos
/// with **bidirectional time-reversal causal consistency** (`0.5 * fwd + 0.5 * bwd` on the 6
/// physics arms; the 3 zero-model controls remain unmodified baselines).
///
/// Each item in `videos` is `(patches_cpu, num_frames)` with `num_frames >= PHYSICS_WINDOW_FRAMES + 2`.
pub fn compute_m133_batch_video_voe_with_gpu(
    model: &SlotPhysicsWorldModel,
    videos: &[(&[f32], usize)],
    top_k: usize,
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<Vec<[f32; 9]>, WorkspaceError> {
    if videos.is_empty() {
        return Ok(Vec::new());
    }
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let w = PHYSICS_WINDOW_FRAMES;
    let k = PHYSICS_NUM_SLOTS;
    let d = PHYSICS_SLOT_DIM;
    let n2 = PHYSICS_NUM_PATCHES * PHYSICS_NUM_PATCHES;
    let b = videos.len();
    let mut t_max = 0usize;
    for &(pv, nf) in videos {
        if nf < w + 2 || pv.len() < nf * stride {
            return Err(WorkspaceError::InvalidConfig(format!(
                "video too short for M133b VoE: frames={nf}"
            )));
        }
        t_max = t_max.max(nf);
    }

    type VideoCamShifts = (Vec<[f32; PHYSICS_CAM_DIM]>, Vec<(f32, f32, f32)>);
    type VideoErrTriple = (Vec<f32>, Vec<f32>, Vec<f32>);

    // Parallel CPU camera motion estimation for forward sequences.
    let fwd_cams_shifts: Vec<VideoCamShifts> = std::thread::scope(|sc| {
            let handles: Vec<_> = videos
                .iter()
                .map(|&(patches_all, nf)| {
                    sc.spawn(move || {
                        let mut cam_all = Vec::with_capacity(nf);
                        let mut shift_all = Vec::with_capacity(nf);
                        let mut prev_dr = 0.0_f32;
                        let mut prev_dc = 0.0_f32;
                        for t in 0..nf {
                            if t == 0 {
                                cam_all.push([0.0; PHYSICS_CAM_DIM]);
                                shift_all.push((0.0, 0.0, 1.0));
                            } else {
                                let p_off = (t - 1) * stride;
                                let off = t * stride;
                                let (dr, dc, zoom, me, ze) = estimate_subpatch_camera_motion_16x16(
                                    &patches_all[p_off..p_off + stride],
                                    &patches_all[off..off + stride],
                                );
                                cam_all.push(cam_vec8(dr, dc, zoom, me, ze, prev_dr, prev_dc));
                                shift_all.push((dr, dc, zoom));
                                prev_dr = dr;
                                prev_dc = dc;
                            }
                        }
                        (cam_all, shift_all)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| (Vec::new(), Vec::new())))
                .collect()
        });

    // Helper: run batched persistent-slot tracking + sliding-window multi-horizon rollout for
    // either forward (`reversed == false`) or time-reversed (`reversed == true`) sequences.
    // Returns per-video `(slot_errs, xy_errs, patch_inv_errs)` timelines.
    let run_direction = |reversed: bool| -> Result<Vec<VideoErrTriple>, WorkspaceError> {
        // Pack padded sequences [T_max, B, 256, 320] and per-step camera displacement.
        let mut flat_seq = vec![0.0_f32; t_max * b * stride];
        let mut dir_cams: Vec<Vec<[f32; PHYSICS_CAM_DIM]>> = Vec::with_capacity(b);
        let mut dir_shifts: Vec<Vec<(f32, f32, f32)>> = Vec::with_capacity(b);
        let mut cam_delta_flat = vec![0.0_f32; t_max * b * 2];

        for (bi, &(patches_all, nf)) in videos.iter().enumerate() {
            let (ref fc, ref fs) = fwd_cams_shifts[bi];
            let mut c_seq = Vec::with_capacity(nf);
            let mut s_seq = Vec::with_capacity(nf);
            let mut prev_dr = 0.0_f32;
            let mut prev_dc = 0.0_f32;
            for t in 0..t_max {
                let src_t = if t < nf {
                    if reversed { nf - 1 - t } else { t }
                } else if reversed {
                    0
                } else {
                    nf - 1
                };
                let dst = (t * b + bi) * stride;
                let src = src_t * stride;
                flat_seq[dst..dst + stride].copy_from_slice(&patches_all[src..src + stride]);

                if t < nf {
                    if t == 0 {
                        c_seq.push([0.0; PHYSICS_CAM_DIM]);
                        s_seq.push((0.0, 0.0, 1.0));
                    } else if !reversed {
                        c_seq.push(fc[t]);
                        s_seq.push(fs[t]);
                        let (dr, dc, _) = fs[t];
                        let off = (t * b + bi) * 2;
                        cam_delta_flat[off] = -dr / 15.0;
                        cam_delta_flat[off + 1] = -dc / 15.0;
                    } else {
                        // Exact reversed transition: old frame (nf - t) -> (nf - 1 - t).
                        let fwd_idx = nf - t;
                        let (fdr, fdc, fz) = fs[fwd_idx];
                        let dr = -fdr;
                        let dc = -fdc;
                        let zoom = if fz.abs() > 0.1 { 1.0 / fz } else { 1.0 };
                        c_seq.push(cam_vec8(dr, dc, zoom, fc[fwd_idx][4], fc[fwd_idx][5], prev_dr, prev_dc));
                        s_seq.push((dr, dc, zoom));
                        prev_dr = dr;
                        prev_dc = dc;
                        let off = (t * b + bi) * 2;
                        cam_delta_flat[off] = -dr / 15.0;
                        cam_delta_flat[off + 1] = -dc / 15.0;
                    }
                }
            }
            dir_cams.push(c_seq);
            dir_shifts.push(s_seq);
        }

        let seq_gpu = Tensor::<3>::from_data(
            TensorData::new(
                flat_seq,
                [t_max * b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
            ),
            device,
        );
        let (all_k, all_v) = model.encoder.encode_frame_kv(seq_gpu.clone(), grids);

        let mut slots_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut app_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut xy_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut vel_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut pres_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut obs_mass_seq: Vec<Tensor<4>> = Vec::with_capacity(t_max);
        let mut prior_state: Option<PersistentSlotState> = None;

        for t in 0..t_max {
            let kt = all_k.clone().slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..d]);
            let vt = all_v.clone().slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..d]);
            let pt_t = seq_gpu
                .clone()
                .slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
            let cd_opt = if t > 0 {
                let cd_slice = cam_delta_flat[t * b * 2..(t + 1) * b * 2].to_vec();
                Some(Tensor::<3>::from_data(TensorData::new(cd_slice, [b, 1, 2]), device))
            } else {
                None
            };
            let st = model.step_persistent_slots_from_kv(
                kt,
                vt,
                &pt_t,
                prior_state.as_ref(),
                cd_opt.as_ref(),
                grids,
            );
            slots_seq.push(st.slots.clone().reshape([1, b, k, d]));
            app_seq.push(st.slot_app.clone().reshape([1, b, k, PHYSICS_PATCH_DIM]));
            xy_seq.push(st.xy.clone().reshape([1, b, k, 2]));
            vel_seq.push(st.vel_xy.clone().reshape([1, b, k, 2]));
            pres_seq.push(st.presence.clone().reshape([1, b, k, 1]));
            obs_mass_seq.push(st.obs_mass.clone().reshape([1, b, k, 1]));
            prior_state = Some(st);
        }

        // [T_max, B, K, ...] -> bulk read to CPU once (eliminates 45,000 tiny GPU slices/cats!).
        let slots_cpu = tensor_to_f32_vec(Tensor::cat(slots_seq, 0))?;
        let app_cpu = tensor_to_f32_vec(Tensor::cat(app_seq, 0))?;
        let xy_cpu = tensor_to_f32_vec(Tensor::cat(xy_seq, 0))?;
        let vel_cpu = tensor_to_f32_vec(Tensor::cat(vel_seq, 0))?;
        let pres_cpu = tensor_to_f32_vec(Tensor::cat(pres_seq, 0))?;
        let mass_cpu = tensor_to_f32_vec(Tensor::cat(obs_mass_seq, 0))?;

        // Gather all valid sliding windows `(bi, wi)` across the B videos.
        let mut win_refs: Vec<(usize, usize)> = Vec::new();
        let mut vid_win_ranges: Vec<(usize, usize)> = Vec::with_capacity(b);
        for &(_, nf) in videos {
            let start = win_refs.len();
            let nw = nf - w;
            let bi = vid_win_ranges.len();
            for wi in 0..nw {
                win_refs.push((bi, wi));
            }
            vid_win_ranges.push((start, nw));
        }
        let tot_win = win_refs.len();
        let mut pred_slots_1 = vec![0.0_f32; tot_win * k * d];
        let mut pred_xy_1 = vec![0.0_f32; tot_win * k * 2];
        let mut pred_patches_1 = vec![0.0_f32; tot_win * stride];
        let mut pred_slots_2 = vec![0.0_f32; tot_win * k * d];
        let mut pred_patches_2 = vec![0.0_f32; tot_win * stride];
        let mut pred_patches_4 = vec![0.0_f32; tot_win * stride];

        let chunk_sz = 192usize;
        let mut warp_tmp = vec![0.0_f32; stride];
        let mut warp_tmp2 = vec![0.0_f32; stride];
        for c0 in (0..tot_win).step_by(chunk_sz) {
            let c1 = (c0 + chunk_sz).min(tot_win);
            let nb = c1 - c0;

            let mut sw_buf = Vec::with_capacity(nb * w * k * d);
            let mut xw_buf = Vec::with_capacity(nb * w * k * 2);
            let mut vw_buf = Vec::with_capacity(nb * w * k * 2);
            let mut app_buf = Vec::with_capacity(nb * k * PHYSICS_PATCH_DIM);
            let mut cur_buf = Vec::with_capacity(nb * stride);
            let mut prev1_buf = Vec::with_capacity(nb * stride);
            let mut prev2_buf = Vec::with_capacity(nb * stride);
            let mut cam_win_flat = Vec::with_capacity(nb * w * PHYSICS_CAM_DIM);

            for &(bi, wi) in &win_refs[c0..c1] {
                let (patches_all, nf) = videos[bi];
                let last_t = wi + w - 1;
                let p1_t = last_t.saturating_sub(1);
                let p2_t = last_t.saturating_sub(2);
                for j in 0..w {
                    let tj = wi + j;
                    let s_off = (tj * b + bi) * k * d;
                    let x_off = (tj * b + bi) * k * 2;
                    sw_buf.extend_from_slice(&slots_cpu[s_off..s_off + k * d]);
                    xw_buf.extend_from_slice(&xy_cpu[x_off..x_off + k * 2]);
                    vw_buf.extend_from_slice(&vel_cpu[x_off..x_off + k * 2]);
                    cam_win_flat.extend_from_slice(&dir_cams[bi][tj]);
                }
                let a_off = (last_t * b + bi) * k * PHYSICS_PATCH_DIM;
                app_buf.extend_from_slice(&app_cpu[a_off..a_off + k * PHYSICS_PATCH_DIM]);
                let src_last = if reversed { nf - 1 - last_t } else { last_t };
                let src_p1 = if reversed { nf - 1 - p1_t } else { p1_t };
                let src_p2 = if reversed { nf - 1 - p2_t } else { p2_t };
                cur_buf.extend_from_slice(&patches_all[src_last * stride..(src_last + 1) * stride]);

                let (dr1, dc1, z1) = dir_shifts[bi][last_t];
                let (dr2, dc2, z2) = dir_shifts[bi][p1_t];
                warp_patches_bilinear_16x16(
                    &patches_all[src_p1 * stride..(src_p1 + 1) * stride],
                    dr1,
                    dc1,
                    z1,
                    &mut warp_tmp,
                );
                prev1_buf.extend_from_slice(&warp_tmp);
                warp_patches_bilinear_16x16(
                    &patches_all[src_p2 * stride..(src_p2 + 1) * stride],
                    dr2,
                    dc2,
                    z2,
                    &mut warp_tmp,
                );
                warp_patches_bilinear_16x16(&warp_tmp, dr1, dc1, z1, &mut warp_tmp2);
                prev2_buf.extend_from_slice(&warp_tmp2);
            }

            let sw_t = Tensor::<4>::from_data(TensorData::new(sw_buf, [nb, w, k, d]), device);
            let xw_t = Tensor::<4>::from_data(TensorData::new(xw_buf, [nb, w, k, 2]), device);
            let vw_t = Tensor::<4>::from_data(TensorData::new(vw_buf, [nb, w, k, 2]), device);
            let app_t = Tensor::<3>::from_data(
                TensorData::new(app_buf, [nb, k, PHYSICS_PATCH_DIM]),
                device,
            );
            let cur_t = Tensor::<3>::from_data(
                TensorData::new(cur_buf, [nb, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
                device,
            );
            let prev1_t = Tensor::<3>::from_data(
                TensorData::new(prev1_buf, [nb, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
                device,
            );
            let prev2_t = Tensor::<3>::from_data(
                TensorData::new(prev2_buf, [nb, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
                device,
            );
            let cw_t = Tensor::<3>::from_data(
                TensorData::new(cam_win_flat, [nb, w, PHYSICS_CAM_DIM]),
                device,
            );

            let mut future_cams = Vec::with_capacity(4);
            let mut future_warps = Vec::with_capacity(4);
            let mut w_buf = vec![0.0_f32; nb * n2];
            for h_step in 0..4usize {
                let mut nc_buf = Vec::with_capacity(nb * PHYSICS_CAM_DIM);
                for (li, &(bi, wi)) in win_refs[c0..c1].iter().enumerate() {
                    let nf = videos[bi].1;
                    let t_idx = (wi + w + h_step).min(nf - 1);
                    nc_buf.extend_from_slice(&dir_cams[bi][t_idx]);
                    let (dr, dc, zoom) = dir_shifts[bi][t_idx];
                    fill_warp_matrix_16x16(dr, dc, zoom, &mut w_buf[li * n2..(li + 1) * n2]);
                }
                future_cams.push(Tensor::<2>::from_data(
                    TensorData::new(nc_buf, [nb, PHYSICS_CAM_DIM]),
                    device,
                ));
                future_warps.push(Tensor::<3>::from_data(
                    TensorData::new(
                        w_buf.clone(),
                        [nb, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                    ),
                    device,
                ));
            }

            let rollouts = model.rollout_multi_step(
                sw_t,
                xw_t,
                vw_t,
                cw_t,
                &future_cams,
                &future_warps,
                app_t,
                cur_t,
                prev1_t,
                prev2_t,
                4,
                grids,
            );
            if let Some((ps1_t, px1_t, _pr1_t, pp1_t)) = rollouts.first() {
                pred_slots_1[c0 * k * d..c1 * k * d]
                    .copy_from_slice(&tensor_to_f32_vec(ps1_t.clone())?);
                pred_xy_1[c0 * k * 2..c1 * k * 2]
                    .copy_from_slice(&tensor_to_f32_vec(px1_t.clone())?);
                pred_patches_1[c0 * stride..c1 * stride]
                    .copy_from_slice(&tensor_to_f32_vec(pp1_t.clone())?);
            }
            if let Some((ps2_t, _px2_t, _, pp2_t)) = rollouts.get(1) {
                pred_slots_2[c0 * k * d..c1 * k * d]
                    .copy_from_slice(&tensor_to_f32_vec(ps2_t.clone())?);
                pred_patches_2[c0 * stride..c1 * stride]
                    .copy_from_slice(&tensor_to_f32_vec(pp2_t.clone())?);
            }
            if let Some((_ps4_t, _px4_t, _, pp4_t)) = rollouts.get(3) {
                pred_patches_4[c0 * stride..c1 * stride]
                    .copy_from_slice(&tensor_to_f32_vec(pp4_t.clone())?);
            }
        }

        // Parallel per-video CPU scoring over pure-L1 h in {1, 2, 4} (v9b parallax) +
        // foreground-only object-file slot VoE (`0..PHYSICS_FG_SLOTS`).
        let slots_ref = &slots_cpu;
        let xy_ref = &xy_cpu;
        let pres_ref = &pres_cpu;
        let mass_ref = &mass_cpu;
        let ps1_ref = &pred_slots_1;
        let px1_ref = &pred_xy_1;
        let pp1_ref = &pred_patches_1;
        let ps2_ref = &pred_slots_2;
        let pp2_ref = &pred_patches_2;
        let pp4_ref = &pred_patches_4;
        let vid_ranges_ref = &vid_win_ranges;
        let shifts_ref = &dir_shifts;

        let per_video: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
            let handles: Vec<_> = videos
                .iter()
                .enumerate()
                .map(|(bi, &(patches_all, nf))| {
                    sc.spawn(move || {
                        let score_masked = |errs_256: &[f32; PHYSICS_NUM_PATCHES],
                                            valid: &[f32; PHYSICS_NUM_PATCHES]|
                         -> Option<(f32, f32)> {
                            let mut buf = [0.0_f32; PHYSICS_NUM_PATCHES];
                            let mut n = 0usize;
                            for (idx, &v) in valid.iter().enumerate() {
                                if v >= 0.85 {
                                    buf[n] = errs_256[idx];
                                    n += 1;
                                }
                            }
                            if n < 24 {
                                return None;
                            }
                            let kk = top_k.clamp(1, n);
                            let mid = n / 2;
                            let sl = &mut buf[..n];
                            sl.select_nth_unstable_by(mid, |a, bb| a.total_cmp(bb));
                            let med = sl[mid];
                            let ts = n - kk;
                            sl.select_nth_unstable_by(ts, |a, bb| a.total_cmp(bb));
                            let topk_mean = sl[ts..].iter().sum::<f32>() / kk as f32;
                            Some((topk_mean, med))
                        };

                        let bg_floor = 0.06_f32;
                        let (w_start, nw) = vid_ranges_ref[bi];
                        let frame_slice = |t_dir: usize| -> &[f32] {
                            let src_t = if reversed { nf - 1 - t_dir } else { t_dir };
                            &patches_all[src_t * stride..(src_t + 1) * stride]
                        };

                        let mut raw_e1 = vec![[0.0_f32; PHYSICS_NUM_PATCHES]; nw];
                        let mut valid_mask = [0.0_f32; PHYSICS_NUM_PATCHES];
                        let mut aligned_buf = vec![0.0_f32; stride];
                        for (wi, row) in raw_e1.iter_mut().enumerate() {
                            let gw = w_start + wi;
                            let pp1_raw = &pp1_ref[gw * stride..(gw + 1) * stride];
                            let tgt_p = frame_slice(wi + w);
                            let (dr1, dc1, z1) = shifts_ref[bi][wi + w];
                            let pp1_use = if dr1.hypot(dc1) >= 0.08 {
                                analytical_valid_mask_16x16(dr1, dc1, z1, &mut valid_mask);
                                align_pred_ground_parallax_16x16(
                                    pp1_raw,
                                    tgt_p,
                                    &valid_mask,
                                    &mut aligned_buf,
                                );
                                &aligned_buf[..]
                            } else {
                                pp1_raw
                            };
                            for (idx, cell) in row.iter_mut().enumerate() {
                                *cell = l1_patch320(pp1_use, tgt_p, idx);
                            }
                        }
                        let mut spatial_med = [0.0_f32; PHYSICS_NUM_PATCHES];
                        let mut col_buf = Vec::with_capacity(nw);
                        for (idx, sm) in spatial_med.iter_mut().enumerate() {
                            col_buf.clear();
                            for row in &raw_e1 {
                                col_buf.push(row[idx]);
                            }
                            *sm = median_in_place(&mut col_buf);
                        }

                        let mut slot_errs = Vec::with_capacity(nw);
                        let mut xy_errs = Vec::with_capacity(nw);
                        let mut patch_inv_errs = Vec::with_capacity(nw);
                        let mut e_buf = [0.0_f32; PHYSICS_NUM_PATCHES];
                        let mut s_per = [0.0_f32; PHYSICS_FG_SLOTS];
                        let mut dxs = Vec::with_capacity(k);
                        let mut dys = Vec::with_capacity(k);

                        for (wi, raw_e1_w) in raw_e1.iter().enumerate().take(nw) {
                            let gw = w_start + wi;
                            let tgt_t = wi + w;
                            let last_t = tgt_t - 1;
                            let s_off_tgt = (tgt_t * b + bi) * k * d;
                            let x_off_tgt = (tgt_t * b + bi) * k * 2;
                            let p_off_last = (last_t * b + bi) * k;
                            let tgt_s = &slots_ref[s_off_tgt..s_off_tgt + k * d];
                            let tgt_x = &xy_ref[x_off_tgt..x_off_tgt + k * 2];
                            let tgt_p = frame_slice(tgt_t);
                            let ps1 = &ps1_ref[gw * k * d..(gw + 1) * k * d];
                            let px1 = &px1_ref[gw * k * 2..(gw + 1) * k * 2];
                            let pres = &pres_ref[p_off_last..p_off_last + k];
                            let omass = &mass_ref[p_off_last..p_off_last + k];
                            let (dr1, dc1, zoom1) = shifts_ref[bi][tgt_t];
                            let step1_spd = dr1.hypot(dc1);

                            dxs.clear();
                            dys.clear();
                            for si in 0..k {
                                dys.push(tgt_x[si * 2] - px1[si * 2]);
                                dxs.push(tgt_x[si * 2 + 1] - px1[si * 2 + 1]);
                            }
                            let med_dy = vec_median(&dys);
                            let med_dx = vec_median(&dxs);

                            // Score foreground object slots (0..PHYSICS_FG_SLOTS) exclusively.
                            let mut max_jump = 0.0_f32;
                            for si in 0..PHYSICS_FG_SLOTS {
                                let quiet_damp = if omass[si] < 0.004 && pres[si] < 0.35 {
                                    0.15
                                } else {
                                    1.0
                                };
                                let exp_y = px1[si * 2];
                                let exp_x = px1[si * 2 + 1];
                                let border_damp = if step1_spd >= 0.12
                                    && (exp_y < 0.06
                                        || exp_y > 0.94
                                        || exp_x < 0.06
                                        || exp_x > 0.94)
                                {
                                    0.30
                                } else {
                                    1.0
                                };
                                let p_w = pres[si].clamp(0.15, 1.0) * quiet_damp * border_damp;

                                let jump =
                                    ((dys[si] - med_dy).powi(2) + (dxs[si] - med_dx).powi(2))
                                        .sqrt()
                                        * p_w;
                                if jump > max_jump {
                                    max_jump = jump;
                                }

                                let mut best_match = f32::INFINITY;
                                for sj in 0..PHYSICS_FG_SLOTS {
                                    let mut sum1 = 0.0_f32;
                                    let mut dot1 = 0.0_f32;
                                    let mut na1 = 0.0_f32;
                                    let mut nb1 = 0.0_f32;
                                    for c in 0..d {
                                        let a = ps1[si * d + c];
                                        let bv = tgt_s[sj * d + c];
                                        sum1 += (a - bv).abs();
                                        dot1 += a * bv;
                                        na1 += a * a;
                                        nb1 += bv * bv;
                                    }
                                    let cos_err1 = 1.0 - dot1 / ((na1.sqrt() * nb1.sqrt()) + 1e-6);
                                    let dist =
                                        (tgt_x[sj * 2] - exp_y).hypot(tgt_x[sj * 2 + 1] - exp_x);
                                    let cost = (sum1 / d as f32) + 0.45 * cos_err1 + 0.10 * dist;
                                    if cost < best_match {
                                        best_match = cost;
                                    }
                                }
                                if tgt_t + 1 < nf {
                                    let ps2 = &ps2_ref[gw * k * d..(gw + 1) * k * d];
                                    let s2_off = ((tgt_t + 1) * b + bi) * k * d;
                                    let ts2 = &slots_ref[s2_off..s2_off + k * d];
                                    let mut best2 = f32::INFINITY;
                                    for sj2 in 0..PHYSICS_FG_SLOTS {
                                        let mut sum2 = 0.0_f32;
                                        let mut dot2 = 0.0_f32;
                                        let mut na2 = 0.0_f32;
                                        let mut nb2 = 0.0_f32;
                                        for c in 0..d {
                                            let a = ps2[si * d + c];
                                            let bv = ts2[sj2 * d + c];
                                            sum2 += (a - bv).abs();
                                            dot2 += a * bv;
                                            na2 += a * a;
                                            nb2 += bv * bv;
                                        }
                                        let cos_err2 =
                                            1.0 - dot2 / ((na2.sqrt() * nb2.sqrt()) + 1e-6);
                                        let cost2 = (sum2 / d as f32) + 0.45 * cos_err2;
                                        if cost2 < best2 {
                                            best2 = cost2;
                                        }
                                    }
                                    best_match += 0.55 * best2;
                                }
                                s_per[si] = best_match * p_w;
                            }
                            s_per.sort_by(|a, bb| bb.total_cmp(a));
                            slot_errs.push((s_per[0] + s_per[1]) * 0.5);
                            xy_errs.push(max_jump);

                            let mut cum_dr = dr1;
                            let mut cum_dc = dc1;
                            let mut cum_zoom = zoom1;
                            let mut cum_spd = dr1.hypot(dc1);
                            analytical_valid_mask_16x16(cum_dr, cum_dc, cum_zoom, &mut valid_mask);
                            let med_sub = if cum_spd < 0.35 { 0.45 } else { 0.25 };
                            for (idx, dst) in e_buf.iter_mut().enumerate() {
                                *dst = (raw_e1_w[idx] - med_sub * spatial_med[idx]).max(0.0);
                            }
                            let (p1_top, p1_med) =
                                score_masked(&e_buf, &valid_mask).unwrap_or_else(|| {
                                    let pp1 = &pp1_ref[gw * stride..(gw + 1) * stride];
                                    patch_residual_stats(pp1, tgt_p, 1, top_k)
                                });
                            let mut multi_err = (p1_top - p1_med).max(0.0)
                                / (p1_med + bg_floor + 0.035 * cum_spd);
                            let mut w_sum = 1.0_f32;

                            if tgt_t + 1 < nf {
                                let (dr2, dc2, z2) = shifts_ref[bi][tgt_t + 1];
                                cum_dr += dr2;
                                cum_dc += dc2;
                                cum_zoom *= z2;
                                cum_spd += dr2.hypot(dc2);
                                analytical_valid_mask_16x16(
                                    cum_dr,
                                    cum_dc,
                                    cum_zoom,
                                    &mut valid_mask,
                                );
                                let pp2_raw = &pp2_ref[gw * stride..(gw + 1) * stride];
                                let tp2 = frame_slice(tgt_t + 1);
                                let pp2 = if cum_spd >= 0.08 {
                                    align_pred_ground_parallax_16x16(
                                        pp2_raw,
                                        tp2,
                                        &valid_mask,
                                        &mut aligned_buf,
                                    );
                                    &aligned_buf[..]
                                } else {
                                    pp2_raw
                                };
                                for (idx, dst) in e_buf.iter_mut().enumerate() {
                                    *dst = l1_patch320(pp2, tp2, idx);
                                }
                                if let Some((p2_top, p2_med)) = score_masked(&e_buf, &valid_mask) {
                                    multi_err += 0.65 * (p2_top - p2_med).max(0.0)
                                        / (p2_med + bg_floor + 0.035 * cum_spd);
                                    w_sum += 0.65;
                                }
                            }
                            if tgt_t + 3 < nf {
                                for st in 2..=3 {
                                    let (drs, dcs, zs) = shifts_ref[bi][tgt_t + st];
                                    cum_dr += drs;
                                    cum_dc += dcs;
                                    cum_zoom *= zs;
                                    cum_spd += drs.hypot(dcs);
                                }
                                analytical_valid_mask_16x16(
                                    cum_dr,
                                    cum_dc,
                                    cum_zoom,
                                    &mut valid_mask,
                                );
                                let pp4_raw = &pp4_ref[gw * stride..(gw + 1) * stride];
                                let tp4 = frame_slice(tgt_t + 3);
                                let pp4 = if cum_spd >= 0.08 {
                                    align_pred_ground_parallax_16x16(
                                        pp4_raw,
                                        tp4,
                                        &valid_mask,
                                        &mut aligned_buf,
                                    );
                                    &aligned_buf[..]
                                } else {
                                    pp4_raw
                                };
                                for (idx, dst) in e_buf.iter_mut().enumerate() {
                                    *dst = l1_patch320(pp4, tp4, idx);
                                }
                                if let Some((p4_top, p4_med)) = score_masked(&e_buf, &valid_mask) {
                                    multi_err += 0.45 * (p4_top - p4_med).max(0.0)
                                        / (p4_med + bg_floor + 0.035 * cum_spd);
                                    w_sum += 0.45;
                                }
                            }
                            patch_inv_errs.push(multi_err / w_sum);
                        }
                        (slot_errs, xy_errs, patch_inv_errs)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| (Vec::new(), Vec::new(), Vec::new())))
                .collect()
        });
        Ok(per_video)
    };

    let fwd_results = run_direction(false)?;
    let bwd_results = run_direction(true)?;

    let mut out = Vec::with_capacity(b);
    let mut inertia_buf = vec![0.0_f32; stride];
    let mut warp_buf = vec![0.0_f32; stride];
    let bg_floor = 0.06_f32;

    for (bi, &(patches_all, nf)) in videos.iter().enumerate() {
        let nw = nf - w;
        let (_, ref fs) = fwd_cams_shifts[bi];
        let (ref fwd_s, ref fwd_x, ref fwd_p) = fwd_results[bi];
        let (ref bwd_s, ref bwd_x, ref bwd_p) = bwd_results[bi];

        let fwd_pn = normalize_temporal_floor(fwd_p, 0.06);
        let fwd_sn = normalize_temporal_floor(fwd_s, 0.012);
        let bwd_pn = normalize_temporal_floor(bwd_p, 0.06);
        let bwd_sn = normalize_temporal_floor(bwd_s, 0.012);

        let mean_cam_spd = fs
            .iter()
            .skip(1)
            .map(|&(dr, dc, _)| dr.hypot(dc))
            .sum::<f32>()
            / (nf.saturating_sub(1).max(1) as f32);
        let cam_alpha = ((mean_cam_spd - 0.04) / 0.16).clamp(0.0, 1.0);
        let w_slot = 0.30 + 0.35 * cam_alpha;
        let w_patch = 1.0 - w_slot;

        let fwd_comb: Vec<f32> = (0..nw)
            .map(|i| w_patch * fwd_pn[i] + w_slot * fwd_sn[i])
            .collect();
        let bwd_comb: Vec<f32> = (0..nw)
            .map(|i| w_patch * bwd_pn[i] + w_slot * bwd_sn[i])
            .collect();

        let pool_fn: fn(&[f32]) -> f32 = if nf >= 26 { smooth3_max } else { peak_smooth2 };
        let s_max = 0.5 * slice_max(fwd_s) + 0.5 * slice_max(bwd_s);
        let s_sm3 = 0.5 * pool_fn(fwd_s) + 0.5 * pool_fn(bwd_s);
        let x_max = 0.5 * slice_max(fwd_x) + 0.5 * slice_max(bwd_x);
        let p_max = 0.5 * slice_max(fwd_p) + 0.5 * slice_max(bwd_p);
        let p_sm3 = 0.5 * pool_fn(fwd_p) + 0.5 * pool_fn(bwd_p);
        let hybrid = 0.5 * pool_fn(&fwd_comb) + 0.5 * pool_fn(&bwd_comb);

        // Honest zero-model baselines (strictly unmodified, forward-only).
        let mut ctrl_copy_errs = Vec::with_capacity(nw);
        let mut ctrl_cam_copy_errs = Vec::with_capacity(nw);
        let mut ctrl_inertia_errs = Vec::with_capacity(nw);
        for wi in 0..nw {
            let tgt_t = wi + w;
            let last_t = tgt_t - 1;
            let prev_t = tgt_t - 2;
            let tgt_p = &patches_all[tgt_t * stride..(tgt_t + 1) * stride];
            let last_p = &patches_all[last_t * stride..(last_t + 1) * stride];
            let prev_p = &patches_all[prev_t * stride..(prev_t + 1) * stride];
            let (c_top, _) = cam_registered_topk_l1(last_p, tgt_p, 0, 0, top_k);
            ctrl_copy_errs.push(c_top);

            let (dr, dc, zoom) = fs[tgt_t];
            warp_patches_bilinear_16x16(last_p, dr, dc, zoom, &mut warp_buf);
            let (cc_top, cc_med) = patch_residual_stats(&warp_buf, tgt_p, 1, top_k);
            ctrl_cam_copy_errs.push((cc_top - cc_med).max(0.0) / (cc_med + bg_floor));

            for i in 0..stride {
                inertia_buf[i] = 2.0 * last_p[i] - prev_p[i];
            }
            let (in_top, _) = cam_registered_topk_l1(&inertia_buf, tgt_p, 0, 0, top_k);
            ctrl_inertia_errs.push(in_top);
        }
        let _ = peak_smooth2;

        out.push([
            s_max,
            s_sm3,
            x_max,
            p_max,
            p_sm3,
            hybrid,
            slice_max(&ctrl_copy_errs),
            slice_max(&ctrl_cam_copy_errs),
            slice_max(&ctrl_inertia_errs),
        ]);
    }
    Ok(out)
}

/// Computes all 9 `M133b` multi-horizon camera-invariant VoE arms for a single video via the
/// batched bidirectional causal-consistency scorer (`B=1`).
pub fn compute_m133_video_voe_with_gpu(
    model: &SlotPhysicsWorldModel,
    patches_all: &[f32],
    _patches_gpu: &Tensor<3>,
    num_frames: usize,
    top_k: usize,
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<[f32; 9], WorkspaceError> {
    let mut res = compute_m133_batch_video_voe_with_gpu(
        model,
        &[(patches_all, num_frames)],
        top_k,
        device,
        grids,
    )?;
    res.pop()
        .ok_or_else(|| WorkspaceError::InvalidConfig("empty VoE batch result".to_string()))
}

/// Convenience wrapper uploading `patches_all` once to GPU before calling `compute_m133_video_voe_with_gpu`.
pub fn compute_m133_video_voe(
    model: &SlotPhysicsWorldModel,
    patches_all: &[f32],
    num_frames: usize,
    top_k: usize,
    device: &Device,
) -> Result<[f32; 9], WorkspaceError> {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let patches_gpu = Tensor::<3>::from_data(
        TensorData::new(
            patches_all[..num_frames * stride].to_vec(),
            [num_frames, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
        ),
        device,
    );
    let grids = PhysicsStaticGrids::new(device);
    compute_m133_video_voe_with_gpu(
        model,
        patches_all,
        &patches_gpu,
        num_frames,
        top_k,
        device,
        &grids,
    )
}

// ---------------------------------------------------------------------------
// 6. Self-Supervised Multi-Step Persistent Physics Training Loop
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub resume_ckpt: Option<PathBuf>,
}

impl Default for PhysicsTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 16,
            batch_size: 8,
            lr: 5e-4,
            seed: 133,
            out_dir: PathBuf::from(PHYSICS_STAGING_DIR),
            resume_ckpt: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_slot_recon_cos: f32,
    pub val_patch_pred_l1: f32,
    pub val_copy_last_l1: f32,
    pub val_warped_copy_l1: f32,
    pub val_active_slots: f32,
    pub val_cf_acc: f32,
    pub elapsed_secs: f32,
}

fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn make_occluder_token(seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0xCAFE_BABE_1337_0001;
    (0..PHYSICS_PATCH_DIM)
        .map(|_| {
            let u = (next_u64(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * 0.45
        })
        .collect()
}

type CamMotion5 = (f32, f32, f32, f32, f32);
type CamMotionArray = [CamMotion5; MAX_CACHED_CAM_PAIRS];
type CamPrecomputeSlot = std::sync::Mutex<Option<Result<CamMotionArray, WorkspaceError>>>;

/// Precomputes consecutive sub-patch camera motions `(dr, dc, zoom, min_e, zero_e)` across all
/// shards in parallel once before training (eliminating ~33,000 redundant sweeps/epoch).
fn precompute_shard_cam_motions(paths: &[PathBuf]) -> Result<Vec<CamMotionArray>, WorkspaceError> {
    let n = paths.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get().clamp(1, 16))
        .unwrap_or(4)
        .min(n);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut out = vec![[(0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32); MAX_CACHED_CAM_PAIRS]; n];
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;

    let slots: Vec<CamPrecomputeSlot> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|sc| {
        for _ in 0..n_threads {
            let idx_ref = &next_idx;
            let slots_ref = &slots;
            sc.spawn(move || {
                let mut prev = vec![0.0_f32; stride];
                let mut cur = vec![0.0_f32; stride];
                loop {
                    let i = idx_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let res = (|| -> Result<[CamMotion5; MAX_CACHED_CAM_PAIRS], WorkspaceError> {
                        let sh = PhysicsClipShard::load_file(&paths[i])?;
                        let mut arr =
                            [(0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32); MAX_CACHED_CAM_PAIRS];
                        let pairs = sh.frames.saturating_sub(1).min(MAX_CACHED_CAM_PAIRS);
                        sh.frame_f32_into(0, &mut prev);
                        for (p, item) in arr.iter_mut().take(pairs).enumerate() {
                            sh.frame_f32_into(p + 1, &mut cur);
                            *item = estimate_subpatch_camera_motion_16x16(&prev, &cur);
                            std::mem::swap(&mut prev, &mut cur);
                        }
                        Ok(arr)
                    })();
                    if let Ok(mut guard) = slots_ref[i].lock() {
                        *guard = Some(res);
                    }
                }
            });
        }
    });

    for (i, slot) in slots.into_iter().enumerate() {
        let res = slot
            .into_inner()
            .map_err(|_| WorkspaceError::Store("cam precompute mutex poisoned".to_string()))?
            .ok_or_else(|| WorkspaceError::Store("missing cam precompute entry".to_string()))??;
        out[i] = res;
    }
    Ok(out)
}

/// CPU-prepared batch payload (sent across `sync_channel(1)` from prefetch thread).
struct BatchCpuData {
    b: usize,
    apply_occ: bool,
    occ_len: usize,
    frames_in_flat: Vec<f32>,      // [W, B, 256, 320]
    frames_tgt_flat: Vec<f32>,     // [H_train, B, 256, 320]
    clean_dino_flat: Vec<f32>,     // [B, 256, 320] unoccluded t=w-1 for clean l_dino when apply_occ
    cam_flat: Vec<f32>,            // [B, W + H_train, 8]
    cam_delta_flat: Vec<f32>,      // [W, B, 2] camera displacement [-dr/15, -dc/15]
    warps_flat: Vec<Vec<f32>>,     // H_train matrices of [B, 256, 256]
    hist_warps_flat: [Vec<f32>; 2], // [W_{w-2->w-1}, W_{w-3->w-2}]
}

fn prepare_batch_cpu(
    paths: &[PathBuf],
    cam_cache: &[[CamMotion5; MAX_CACHED_CAM_PAIRS]],
    indices: &[usize],
    apply_occ: bool,
    t0_max: usize,
    h_train: usize,
    rng: &mut u64,
) -> Result<BatchCpuData, WorkspaceError> {
    let b = indices.len();
    let w = PHYSICS_WINDOW_FRAMES;
    let total_t = w + h_train;
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let n2 = PHYSICS_NUM_PATCHES * PHYSICS_NUM_PATCHES;

    let mut frames_in_flat = vec![0.0_f32; w * b * stride];
    let mut frames_tgt_flat = vec![0.0_f32; h_train * b * stride];
    let mut clean_dino_flat = if apply_occ {
        vec![0.0_f32; b * stride]
    } else {
        Vec::new()
    };
    let mut cam_flat = vec![0.0_f32; b * total_t * PHYSICS_CAM_DIM];
    let mut cam_delta_flat = vec![0.0_f32; w * b * 2];
    let mut warps_flat = vec![vec![0.0_f32; b * n2]; h_train];
    let mut hist_warps_flat = [vec![0.0_f32; b * n2], vec![0.0_f32; b * n2]];
    let mut tmp = vec![0.0_f32; stride];

    // Varied occlusion duration (3..=5 frames covering up to w-5..w) and interior 2..=3 col
    // world-stationary 3D pillar that persists into frames_tgt[0..h_train]!
    let occ_len = if apply_occ {
        3 + (next_u64(rng) as usize % 3)
    } else {
        0
    };
    let occ_width = 2 + (next_u64(rng) as usize % 2);
    let occ_col_f = (4 + (next_u64(rng) as usize % 8)) as f32;
    let occ_tok_base = make_occluder_token(next_u64(rng));

    for (bi, &idx) in indices.iter().enumerate() {
        let sh = PhysicsClipShard::load_file(&paths[idx])?;
        let max_off = sh.frames.saturating_sub(total_t).min(t0_max);
        let t0 = if max_off > 0 {
            (next_u64(rng) as usize) % (max_off + 1)
        } else {
            0
        };
        // 20% time-reversed clips during training so bidirectional VoE is sharp in both directions.
        let rev_time = !apply_occ && t0_max > 0 && next_u64(rng).is_multiple_of(5);
        let motions = &cam_cache[idx];
        let mut prev_dr = 0.0_f32;
        let mut prev_dc = 0.0_f32;
        let mut dc_hist = vec![0.0_f32; total_t];
        let mut cum_dc = 0.0_f32;
        let mut occ_tok = vec![0.0_f32; PHYSICS_PATCH_DIM];

        for (t, dc_slot) in dc_hist.iter_mut().enumerate().take(total_t) {
            let src_t = if rev_time {
                t0 + total_t - 1 - t
            } else {
                t0 + t
            };
            sh.frame_f32_into(src_t, &mut tmp);
            if t == 0 && apply_occ {
                // Blend frame-0 border tokens with random pillar signature so norm matches encoder.
                for ch in 0..PHYSICS_PATCH_DIM {
                    let mut border_sum = 0.0_f32;
                    for c in 0..PHYSICS_GRID_W {
                        border_sum += tmp[c * PHYSICS_PATCH_DIM + ch];
                    }
                    occ_tok[ch] = (border_sum / PHYSICS_GRID_W as f32) * 0.6 + occ_tok_base[ch] * 0.4;
                }
            }
            let boff = bi * stride;
            if t < w {
                let dst = (t * b + bi) * stride;
                frames_in_flat[dst..dst + stride].copy_from_slice(&tmp);
                if apply_occ && t == w - 1 {
                    clean_dino_flat[boff..boff + stride].copy_from_slice(&tmp);
                }
            } else {
                let hi = t - w;
                let dst = (hi * b + bi) * stride;
                frames_tgt_flat[dst..dst + stride].copy_from_slice(&tmp);
            }

            if t > 0 {
                let (dr, dc, zoom, me, ze) = if rev_time {
                    let m_idx = (t0 + total_t - t - 1).min(MAX_CACHED_CAM_PAIRS - 1);
                    let (fdr, fdc, fz, fme, fze) = motions[m_idx];
                    let iz = if fz.abs() > 0.1 { 1.0 / fz } else { 1.0 };
                    (-fdr, -fdc, iz, fme, fze)
                } else {
                    let m_idx = (t0 + t - 1).min(MAX_CACHED_CAM_PAIRS - 1);
                    motions[m_idx]
                };
                cum_dc += dc;
                *dc_slot = cum_dc;
                let c8 = cam_vec8(dr, dc, zoom, me, ze, prev_dr, prev_dc);
                let coff = (bi * total_t + t) * PHYSICS_CAM_DIM;
                cam_flat[coff..coff + PHYSICS_CAM_DIM].copy_from_slice(&c8);
                if t < w {
                    let cd_off = (t * b + bi) * 2;
                    cam_delta_flat[cd_off] = -dr / 15.0;
                    cam_delta_flat[cd_off + 1] = -dc / 15.0;
                }
                prev_dr = dr;
                prev_dc = dc;

                if t == w - 1 {
                    fill_warp_matrix_16x16(
                        dr,
                        dc,
                        zoom,
                        &mut hist_warps_flat[0][bi * n2..(bi + 1) * n2],
                    );
                } else if t == w - 2 {
                    fill_warp_matrix_16x16(
                        dr,
                        dc,
                        zoom,
                        &mut hist_warps_flat[1][bi * n2..(bi + 1) * n2],
                    );
                } else if t >= w {
                    let hi = t - w;
                    fill_warp_matrix_16x16(dr, dc, zoom, &mut warps_flat[hi][bi * n2..(bi + 1) * n2]);
                }
            }
        }

        // Apply world-stationary 3D occluder pillar across BOTH frames_in[w-occ_len..w] AND
        // frames_tgt[0..h_train] so objects emerge lawfully behind a persistent obstacle!
        if apply_occ {
            let anchor_dc = dc_hist[w - occ_len];
            for (t, &dc_cur) in dc_hist.iter().enumerate().take(total_t).skip(w - occ_len) {
                let col_pos = (occ_col_f + (dc_cur - anchor_dc)).round() as i32;
                for r in 0..PHYSICS_GRID_H {
                    for cw_i in 0..occ_width as i32 {
                        let c = col_pos + cw_i;
                        if !(0..PHYSICS_GRID_W as i32).contains(&c) {
                            continue;
                        }
                        if t < w {
                            let poff = (t * b + bi) * stride
                                + (r * PHYSICS_GRID_W + c as usize) * PHYSICS_PATCH_DIM;
                            frames_in_flat[poff..poff + PHYSICS_PATCH_DIM]
                                .copy_from_slice(&occ_tok);
                        } else {
                            let hi = t - w;
                            let poff = (hi * b + bi) * stride
                                + (r * PHYSICS_GRID_W + c as usize) * PHYSICS_PATCH_DIM;
                            frames_tgt_flat[poff..poff + PHYSICS_PATCH_DIM]
                                .copy_from_slice(&occ_tok);
                        }
                    }
                }
            }
        }
    }

    Ok(BatchCpuData {
        b,
        apply_occ,
        occ_len,
        frames_in_flat,
        frames_tgt_flat,
        clean_dino_flat,
        cam_flat,
        cam_delta_flat,
        warps_flat,
        hist_warps_flat,
    })
}

/// Optional raw diagnostic summary for a single held-out val clip.
#[derive(Debug, Clone)]
pub struct ValSampleDiag {
    pub clip_idx: usize,
    pub recon_cos: f32,
    pub pred_l1: f32,
    pub copy_l1: f32,
    pub warp_l1: f32,
    pub active_slots: usize,
    pub cf_rev_margin: f32,
    pub cf_tele_margin: f32,
    pub cf_swap_margin: f32,
}

struct ValMetricsSummary {
    recon_cos: f32,
    pred_l1: f32,
    copy_l1: f32,
    warped_copy_l1: f32,
    active_slots: f32,
    cf_acc: f32,
    samples: Vec<ValSampleDiag>,
}

fn eval_val_metrics_from_paths(
    model: &SlotPhysicsWorldModel,
    val_paths: &[PathBuf],
    val_cam_cache: &[[CamMotion5; MAX_CACHED_CAM_PAIRS]],
    device: &Device,
    grids: &PhysicsStaticGrids,
    capture_samples: usize,
) -> Result<ValMetricsSummary, WorkspaceError> {
    if val_paths.is_empty() {
        return Ok(ValMetricsSummary {
            recon_cos: 0.0,
            pred_l1: 0.0,
            copy_l1: 0.0,
            warped_copy_l1: 0.0,
            active_slots: 0.0,
            cf_acc: 0.0,
            samples: Vec::new(),
        });
    }
    let mut rng = 999u64;
    let mut cos_sum = 0.0_f32;
    let mut pred_l1_sum = 0.0_f32;
    let mut copy_l1_sum = 0.0_f32;
    let mut warped_copy_l1_sum = 0.0_f32;
    let mut active_sum = 0.0_f32;
    let mut cf_ok = 0usize;
    let mut cf_tot = 0usize;
    let mut n_clips = 0usize;
    let mut samples = Vec::new();

    let w = PHYSICS_WINDOW_FRAMES;
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let n2 = PHYSICS_NUM_PATCHES * PHYSICS_NUM_PATCHES;

    for chunk_start in (0..val_paths.len()).step_by(8) {
        let end = (chunk_start + 8).min(val_paths.len());
        let idxs: Vec<usize> = (chunk_start..end).collect();
        let cpu = prepare_batch_cpu(val_paths, val_cam_cache, &idxs, false, 0, 1, &mut rng)?;
        let b = cpu.b;

        let frames_in_all = Tensor::<3>::from_data(
            TensorData::new(
                cpu.frames_in_flat,
                [w * b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
            ),
            device,
        );
        let (all_k, all_v) = model.encoder.encode_frame_kv(frames_in_all.clone(), grids);
        let tgt = Tensor::<3>::from_data(
            TensorData::new(
                cpu.frames_tgt_flat,
                [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
            ),
            device,
        );
        let cam_t = Tensor::<3>::from_data(
            TensorData::new(cpu.cam_flat, [b, w + 1, PHYSICS_CAM_DIM]),
            device,
        );
        let w_warp = Tensor::<3>::from_data(
            TensorData::new(
                cpu.warps_flat[0].clone(),
                [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
            ),
            device,
        );

        let mut prior_st: Option<PersistentSlotState> = None;
        let mut slot_seq = Vec::with_capacity(w);
        let mut xy_seq = Vec::with_capacity(w);
        let mut vel_seq = Vec::with_capacity(w);
        let mut mask_last =
            Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, PHYSICS_NUM_PATCHES], device);
        let mut recon_cos_per: Vec<f32> = Vec::new();
        let mut recon_cos_batch = 0.0_f32;

        for t in 0..w {
            let kt = all_k
                .clone()
                .slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_SLOT_DIM]);
            let vt = all_v
                .clone()
                .slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_SLOT_DIM]);
            let pt_t = frames_in_all
                .clone()
                .slice([t * b..(t + 1) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
            let cd_opt = if t > 0 {
                let cd_slice = cpu.cam_delta_flat[t * b * 2..(t + 1) * b * 2].to_vec();
                Some(Tensor::<3>::from_data(TensorData::new(cd_slice, [b, 1, 2]), device))
            } else {
                None
            };
            let st = model.step_persistent_slots_from_kv(
                kt,
                vt,
                &pt_t,
                prior_st.as_ref(),
                cd_opt.as_ref(),
                grids,
            );
            if t == w - 1 {
                let rec = model
                    .encoder
                    .decode_patches(st.obs_slots.clone(), st.obs_xy.clone(), grids);
                let dot = (rec.clone() * pt_t.clone()).sum_dim(2);
                let nr = (rec.clone() * rec.clone())
                    .sum_dim(2)
                    .add_scalar(1e-6)
                    .sqrt();
                let nt = (pt_t.clone() * pt_t)
                    .sum_dim(2)
                    .add_scalar(1e-6)
                    .sqrt();
                let cos_patch = dot / (nr * nt);
                recon_cos_per = tensor_to_f32_vec(cos_patch.mean_dim(1).reshape([b]))?;
                recon_cos_batch = recon_cos_per.iter().sum::<f32>() / b.max(1) as f32;
                mask_last = st.obs_masks.clone();
            }
            slot_seq.push(st.slots.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
            xy_seq.push(st.xy.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
            vel_seq.push(st.vel_xy.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
            prior_st = Some(st);
        }

        let sw = Tensor::cat(slot_seq, 1);
        let xw = Tensor::cat(xy_seq, 1);
        let vw = Tensor::cat(vel_seq, 1);
        let cw = cam_t.clone().slice([0..b, 0..w, 0..PHYSICS_CAM_DIM]);
        let nc = cam_t
            .slice([0..b, w..(w + 1), 0..PHYSICS_CAM_DIM])
            .reshape([b, PHYSICS_CAM_DIM]);
        let slot_app_last = prior_st
            .as_ref()
            .map(|p| p.slot_app.clone())
            .unwrap_or_else(|| Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, PHYSICS_PATCH_DIM], device));
        let last = frames_in_all
            .clone()
            .slice([(w - 1) * b..w * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
        let prev1_raw = frames_in_all
            .clone()
            .slice([(w - 2) * b..(w - 1) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
        let prev2_raw = frames_in_all
            .clone()
            .slice([(w - 3) * b..(w - 2) * b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
        let early = frames_in_all
            .slice([0..b, 0..PHYSICS_NUM_PATCHES, 0..PHYSICS_PATCH_DIM]);
        let wm1 = Tensor::<3>::from_data(
            TensorData::new(
                cpu.hist_warps_flat[0].clone(),
                [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
            ),
            device,
        );
        let wm2 = Tensor::<3>::from_data(
            TensorData::new(
                cpu.hist_warps_flat[1].clone(),
                [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
            ),
            device,
        );
        let prev1_al = wm1.clone().matmul(prev1_raw);
        let prev2_al = wm1.matmul(wm2.matmul(prev2_raw));
        let warped_last = w_warp.clone().matmul(last.clone());

        let (_ps, _px, _npr, pp, _, _) = model.predict_next_step_advect(
            sw,
            xw,
            vw,
            cw,
            nc,
            slot_app_last,
            last.clone(),
            prev1_al,
            prev2_al,
            w_warp,
            grids,
        );

        let pred_l1 = (pp.clone() - tgt.clone()).abs().mean().into_scalar::<f32>();
        let copy_l1 = (last.clone() - tgt.clone()).abs().mean().into_scalar::<f32>();
        let warped_l1 = (warped_last.clone() - tgt.clone()).abs().mean().into_scalar::<f32>();

        let pp_v = tensor_to_f32_vec(pp)?;
        let tg_v = tensor_to_f32_vec(tgt)?;
        let er_v = tensor_to_f32_vec(early)?;
        let last_v = if samples.len() < capture_samples {
            tensor_to_f32_vec(last)?
        } else {
            Vec::new()
        };
        let warp_v = if samples.len() < capture_samples {
            tensor_to_f32_vec(warped_last)?
        } else {
            Vec::new()
        };
        let mass_v = tensor_to_f32_vec(mask_last.mean_dim(2))?;
        let _ = n2;

        let l1_sample = |a: &[f32], bb: &[f32]| -> f32 {
            let mut s = 0.0_f32;
            let mut cnt = 0usize;
            for c in (0..stride).step_by(8) {
                s += (a[c] - bb[c]).abs();
                cnt += 1;
            }
            s / cnt.max(1) as f32
        };
        let mut active_cnt = 0usize;
        for i in 0..b {
            let pp_i = &pp_v[i * stride..(i + 1) * stride];
            let tg_i = &tg_v[i * stride..(i + 1) * stride];
            let er_i = &er_v[i * stride..(i + 1) * stride];
            let e_pos = l1_sample(pp_i, tg_i);

            let rev_margin = l1_sample(pp_i, er_i) - e_pos;
            if rev_margin > 0.0 {
                cf_ok += 1;
            }
            cf_tot += 1;

            let mut tele = vec![0.0_f32; stride];
            warp_patches_bilinear_16x16(tg_i, 3.0, 3.0, 1.0, &mut tele);
            let tele_margin = l1_sample(pp_i, &tele) - e_pos;
            if tele_margin > 0.0 {
                cf_ok += 1;
            }
            cf_tot += 1;

            let j = (i + 1) % b;
            let swap_margin = if j != i {
                let sw_i = &tg_v[j * stride..(j + 1) * stride];
                let m = l1_sample(pp_i, sw_i) - e_pos;
                if m > 0.0 {
                    cf_ok += 1;
                }
                cf_tot += 1;
                m
            } else {
                0.0
            };

            let thresh = 0.025_f32;
            let act_i = (0..PHYSICS_NUM_SLOTS)
                .filter(|&k| mass_v[i * PHYSICS_NUM_SLOTS + k] >= thresh)
                .count();
            active_cnt += act_i;

            if samples.len() < capture_samples {
                let last_i = &last_v[i * stride..(i + 1) * stride];
                let warp_i = &warp_v[i * stride..(i + 1) * stride];
                samples.push(ValSampleDiag {
                    clip_idx: chunk_start + i,
                    recon_cos: recon_cos_per.get(i).copied().unwrap_or(0.0),
                    pred_l1: e_pos,
                    copy_l1: l1_sample(last_i, tg_i),
                    warp_l1: l1_sample(warp_i, tg_i),
                    active_slots: act_i,
                    cf_rev_margin: rev_margin,
                    cf_tele_margin: tele_margin,
                    cf_swap_margin: swap_margin,
                });
            }
        }

        cos_sum += recon_cos_batch * b as f32;
        pred_l1_sum += pred_l1 * b as f32;
        copy_l1_sum += copy_l1 * b as f32;
        warped_copy_l1_sum += warped_l1 * b as f32;
        active_sum += active_cnt as f32;
        n_clips += b;
    }

    let nf = n_clips.max(1) as f32;
    Ok(ValMetricsSummary {
        recon_cos: cos_sum / nf,
        pred_l1: pred_l1_sum / nf,
        copy_l1: copy_l1_sum / nf,
        warped_copy_l1: warped_copy_l1_sum / nf,
        active_slots: active_sum / nf,
        cf_acc: cf_ok as f32 / cf_tot.max(1) as f32,
        samples,
    })
}

/// Memory-safe, high-throughput training loop streaming `bs`-sized shard minibatches with:
/// - Parallel precomputed shard camera motions (zero per-epoch registration overhead)
/// - `sync_channel(1)` CPU prefetch thread
/// - Cached `PhysicsStaticGrids` on both train & infer devices
/// - Batched `[B*W, 256, 320]` KV encoder projection
/// - `model.valid()` non-autodiff target slot computation
/// - GPU-only focal weighting (zero per-step GPU fence stalls)
/// - GPU sparse bilinear warp matrix applied at **every** horizon step
/// - Supervised `presence_head` BCE loss + warmed-up 3-frame `l_dino` reusing `rec_last`
pub fn train_slot_physics_world_model_from_paths<F>(
    train_paths: &[PathBuf],
    val_paths: &[PathBuf],
    cfg: &PhysicsTrainConfig,
    device: &Device,
    mut on_epoch: F,
) -> Result<(SlotPhysicsWorldModel, Vec<PhysicsEpochReport>, Vec<ValSampleDiag>), WorkspaceError>
where
    F: FnMut(&PhysicsEpochReport),
{
    if train_paths.len() < 2 {
        return Err(WorkspaceError::InvalidConfig(
            "need at least 2 training shards".to_string(),
        ));
    }
    let tp0 = Instant::now();
    let train_cam_cache = precompute_shard_cam_motions(train_paths)?;
    let val_cam_cache = precompute_shard_cam_motions(val_paths)?;
    eprintln!(
        "[m133b] Precomputed camera motions for {} train + {} val shards in {:.1}s",
        train_paths.len(),
        val_paths.len(),
        tp0.elapsed().as_secs_f32()
    );

    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let train_grids = PhysicsStaticGrids::new(&train_dev);
    let infer_grids = PhysicsStaticGrids::new(&infer_dev);

    let mut best_score = f32::NEG_INFINITY;
    let best_ckpt_path = cfg.out_dir.join(PHYSICS_CKPT_NAME);
    let resumed = if let Some(ref ckpt) = cfg.resume_ckpt {
        ckpt.is_file()
    } else {
        false
    };
    let mut model = if let Some(ckpt) = cfg.resume_ckpt.as_ref().filter(|p| p.is_file()) {
        let loaded = SlotPhysicsWorldModel::new(&infer_dev).load_checkpoint(ckpt)?;
        let vm0 = eval_val_metrics_from_paths(
            &loaded,
            val_paths,
            &val_cam_cache,
            &infer_dev,
            &infer_grids,
            0,
        )?;
        best_score = (vm0.warped_copy_l1 - vm0.pred_l1) * 20.0 + vm0.recon_cos * 1.5 + vm0.cf_acc * 0.5;
        eprintln!(
            "[m133b] Resumed from {} (init val_cos={:.4} val_pred_l1={:.4} warp_l1={:.4} active={:.2} cf_acc={:.1}%)",
            ckpt.display(),
            vm0.recon_cos,
            vm0.pred_l1,
            vm0.warped_copy_l1,
            vm0.active_slots,
            vm0.cf_acc * 100.0
        );
        loaded.to_device(&train_dev).train()
    } else {
        SlotPhysicsWorldModel::new(&train_dev).train()
    };
    let mut opt = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut rng = cfg.seed.max(1);
    let bs = cfg.batch_size.clamp(1, train_paths.len());
    let mut reports = Vec::with_capacity(cfg.epochs);
    let w = PHYSICS_WINDOW_FRAMES;
    let h_train = 3usize;
    let h_weights: [f32; 3] = [1.0, 0.70, 0.50];
    let n2 = PHYSICS_NUM_PATCHES * PHYSICS_NUM_PATCHES;

    for ep in 0..cfg.epochs {
        let t0 = Instant::now();
        let prog = ep as f32 / (cfg.epochs.saturating_sub(1)).max(1) as f32;
        let cos_lr = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let lr = cfg.lr * (0.1 + 0.9 * cos_lr as f64);
        let dino_weight = if ep < 4 { 3.5_f32 } else { 2.5_f32 };

        let mut order: Vec<usize> = (0..train_paths.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        // Schedule batch plans deterministically on main thread (35% occluded, 65% clean w/ 20% time-reversed).
        let batch_plans: Vec<(Vec<usize>, bool, u64)> = order
            .chunks(bs)
            .map(|chunk| {
                let occ = (next_u64(&mut rng) % 20) < 7;
                let seed = next_u64(&mut rng);
                (chunk.to_vec(), occ, seed)
            })
            .collect();

        let (tx, rx) = mpsc::sync_channel::<Result<BatchCpuData, WorkspaceError>>(1);
        let (next_model, loss_sum, steps) =
            std::thread::scope(|sc| -> Result<(SlotPhysicsWorldModel, f32, usize), WorkspaceError> {
                let mut loss_sum = 0.0_f32;
                let mut steps = 0usize;
                let t_paths = train_paths;
                let t_cams = &train_cam_cache;
                sc.spawn(move || {
                    for (idxs, occ, mut b_rng) in batch_plans {
                        let res = prepare_batch_cpu(t_paths, t_cams, &idxs, occ, 2, h_train, &mut b_rng);
                        if tx.send(res).is_err() {
                            break;
                        }
                    }
                });

                for item in rx {
                let cpu = item?;
                let b = cpu.b;
                let apply_occ = cpu.apply_occ;
                let occ_len = cpu.occ_len;
                let cam_delta_cpu = cpu.cam_delta_flat;

                let frames_in_all = Tensor::<3>::from_data(
                    TensorData::new(
                        cpu.frames_in_flat,
                        [w * b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
                    ),
                    &train_dev,
                );
                let frames_tgt_all = Tensor::<3>::from_data(
                    TensorData::new(
                        cpu.frames_tgt_flat,
                        [h_train * b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
                    ),
                    &train_dev,
                );
                let clean_dino_last = if apply_occ {
                    Some(Tensor::<3>::from_data(
                        TensorData::new(
                            cpu.clean_dino_flat,
                            [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
                        ),
                        &train_dev,
                    ))
                } else {
                    None
                };
                let cam_t = Tensor::<3>::from_data(
                    TensorData::new(cpu.cam_flat, [b, w + h_train, PHYSICS_CAM_DIM]),
                    &train_dev,
                );
                let future_warps: Vec<Tensor<3>> = cpu
                    .warps_flat
                    .into_iter()
                    .map(|wf| {
                        Tensor::<3>::from_data(
                            TensorData::new(wf, [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES]),
                            &train_dev,
                        )
                    })
                    .collect();

                // Batched [B*W, 256, 320] KV encoder projection.
                let (all_k, all_v) = model
                    .encoder
                    .encode_frame_kv(frames_in_all.clone(), &train_grids);

                let mut prior_st: Option<PersistentSlotState> = None;
                let mut slots_w = Vec::with_capacity(w);
                let mut xys_w = Vec::with_capacity(w);
                let mut vels_w = Vec::with_capacity(w);
                let mut l_dino = Tensor::<1>::zeros([1], &train_dev);
                let mut l_pres = Tensor::<1>::zeros([1], &train_dev);
                let mut dino_cnt = 0.0_f32;
                let mut pres_cnt = 0.0_f32;
                let mut active_before_occ: Option<Tensor<3>> = None;

                for t in 0..w {
                    let kt = all_k.clone().slice([
                        t * b..(t + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_SLOT_DIM,
                    ]);
                    let vt = all_v.clone().slice([
                        t * b..(t + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_SLOT_DIM,
                    ]);
                    let pt_t = frames_in_all.clone().slice([
                        t * b..(t + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_PATCH_DIM,
                    ]);
                    let cd_opt = if t > 0 {
                        let cd_slice = cam_delta_cpu[t * b * 2..(t + 1) * b * 2].to_vec();
                        Some(Tensor::<3>::from_data(TensorData::new(cd_slice, [b, 1, 2]), &train_dev))
                    } else {
                        None
                    };
                    let st = model.step_persistent_slots_from_kv(
                        kt,
                        vt,
                        &pt_t,
                        prior_st.as_ref(),
                        cd_opt.as_ref(),
                        &train_grids,
                    );

                    // Supervise presence_head with BCE against observed mass > 0.015
                    // (carrying active=1.0 target through occluder frames w-occ_len..w).
                    let obs_mass = st.obs_mass.clone().detach(); // [B, K, 1]
                    let is_active = activation::relu((obs_mass - 0.015) * 100.0).clamp(0.0, 1.0);
                    let target_pres = if apply_occ && t >= w - occ_len {
                        active_before_occ
                            .clone()
                            .unwrap_or_else(|| is_active.clone())
                    } else {
                        if apply_occ && t + occ_len + 1 == w {
                            active_before_occ = Some(is_active.clone());
                        }
                        is_active
                    };
                    let p_cl = st.presence.clone().clamp(1e-4, 1.0 - 1e-4);
                    let one_m_t = target_pres.clone().neg() + 1.0;
                    let one_m_p = p_cl.clone().neg() + 1.0;
                    let bce =
                        (target_pres * p_cl.log() + one_m_t * one_m_p.log()).neg().mean();
                    l_pres = l_pres + bce.reshape([1]);
                    pres_cnt += 1.0;

                    if matches!(t, 0 | 4) || t == w - 1 {
                        let skip_occ = apply_occ && (t >= w - occ_len && t < w - 1);
                        if !skip_occ {
                            let target_rec = if t == w - 1 {
                                clean_dino_last.clone().unwrap_or_else(|| {
                                    frames_in_all.clone().slice([
                                        t * b..(t + 1) * b,
                                        0..PHYSICS_NUM_PATCHES,
                                        0..PHYSICS_PATCH_DIM,
                                    ])
                                })
                            } else {
                                frames_in_all.clone().slice([
                                    t * b..(t + 1) * b,
                                    0..PHYSICS_NUM_PATCHES,
                                    0..PHYSICS_PATCH_DIM,
                                ])
                            };
                            let recon_loss = |rec: Tensor<3>, tgt: &Tensor<3>| -> Tensor<1> {
                                let l1 = (rec.clone() - tgt.clone()).abs().mean();
                                let dot = (rec.clone() * tgt.clone()).sum_dim(2);
                                let nr = (rec.clone() * rec)
                                    .sum_dim(2)
                                    .add_scalar(1e-6)
                                    .sqrt();
                                let nt = (tgt.clone() * tgt.clone())
                                    .sum_dim(2)
                                    .add_scalar(1e-6)
                                    .sqrt();
                                let l_cos = (dot / (nr * nt)).mean().neg() + 1.0;
                                (l1 + l_cos * 3.2).reshape([1])
                            };
                            let l_rec = if t == w - 1 && apply_occ {
                                let rec_st = model.encoder.decode_patches(
                                    st.slots.clone(),
                                    st.xy.clone(),
                                    &train_grids,
                                );
                                recon_loss(rec_st, &target_rec)
                            } else {
                                let rec_obs = model.encoder.decode_patches(
                                    st.obs_slots.clone(),
                                    st.obs_xy.clone(),
                                    &train_grids,
                                );
                                let rec_st = model.encoder.decode_patches(
                                    st.slots.clone(),
                                    st.xy.clone(),
                                    &train_grids,
                                );
                                recon_loss(rec_obs, &target_rec) * 0.70
                                    + recon_loss(rec_st, &target_rec) * 0.30
                            };

                            // Foreground object slots (0..PHYSICS_FG_SLOTS): zero floor_pen so 2-5 patch
                            // objects bind cleanly; compactness cap prevents swallowing background.
                            let fg_mass_bk = st
                                .obs_masks
                                .clone()
                                .slice([0..b, 0..PHYSICS_FG_SLOTS, 0..PHYSICS_NUM_PATCHES])
                                .mean_dim(2);
                            let fg_cap_d = activation::relu(fg_mass_bk - 0.065);
                            let fg_cap_pen = (fg_cap_d.clone() * fg_cap_d).mean() * 22.0;

                            // Background context slots (6..16): stay active & balanced across scene.
                            let bg_masks = st.obs_masks.clone().slice([
                                0..b,
                                PHYSICS_FG_SLOTS..PHYSICS_NUM_SLOTS,
                                0..PHYSICS_NUM_PATCHES,
                            ]);
                            let bg_mass_k = bg_masks.clone().mean_dim(2).mean_dim(0);
                            let floor_d = activation::relu(
                                Tensor::full(
                                    [1, PHYSICS_NUM_SLOTS - PHYSICS_FG_SLOTS, 1],
                                    0.030,
                                    &train_dev,
                                ) - bg_mass_k,
                            );
                            let floor_pen = (floor_d.clone() * floor_d).mean() * 32.0;
                            let bg_mass_bk = bg_masks.mean_dim(2);
                            let cap_d = activation::relu(bg_mass_bk - 0.26);
                            let cap_pen = (cap_d.clone() * cap_d).mean() * 4.0;

                            l_dino =
                                l_dino + l_rec + (fg_cap_pen + floor_pen + cap_pen).reshape([1]);
                            dino_cnt += 1.0;
                        }
                    }
                    slots_w.push(
                        st.slots
                            .clone()
                            .reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]),
                    );
                    xys_w.push(st.xy.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
                    vels_w.push(st.vel_xy.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
                    // Keep autograd tape connected across occlusion windows (w-4..w).
                    if t + 4 < w {
                        prior_st = Some(PersistentSlotState {
                            slots: st.slots.detach(),
                            slot_app: st.slot_app.detach(),
                            obs_slots: st.obs_slots.detach(),
                            obs_xy: st.obs_xy.detach(),
                            xy: st.xy.detach(),
                            vel_xy: st.vel_xy.detach(),
                            presence: st.presence.detach(),
                            vis_gate: st.vis_gate.detach(),
                            obs_mass: st.obs_mass.detach(),
                            obs_masks: st.obs_masks.detach(),
                        });
                    } else {
                        prior_st = Some(st);
                    }
                }
                let l_dino = l_dino * (dino_weight / dino_cnt.max(1.0));
                let l_pres = l_pres * (0.25 / pres_cnt.max(1.0));

                // Target future slots computed under non-autodiff `model.valid()` (no tape overhead).
                let valid_m = model.clone().valid().to_device(&infer_dev);
                let mut tgt_prior = prior_st.as_ref().map(|p| PersistentSlotState {
                    slots: p.slots.clone().inner(),
                    slot_app: p.slot_app.clone().inner(),
                    obs_slots: p.obs_slots.clone().inner(),
                    obs_xy: p.obs_xy.clone().inner(),
                    xy: p.xy.clone().inner(),
                    vel_xy: p.vel_xy.clone().inner(),
                    presence: p.presence.clone().inner(),
                    vis_gate: p.vis_gate.clone().inner(),
                    obs_mass: p.obs_mass.clone().inner(),
                    obs_masks: p.obs_masks.clone().inner(),
                });
                let tgt_all_inner = frames_tgt_all.clone().inner();
                let (tgt_k, tgt_v) = valid_m.encoder.encode_frame_kv(tgt_all_inner.clone(), &infer_grids);
                let mut tgt_slots = Vec::with_capacity(h_train);
                let mut tgt_xys = Vec::with_capacity(h_train);
                let mut tgt_active = Vec::with_capacity(h_train);
                for hi in 0..h_train {
                    let kt = tgt_k.clone().slice([
                        hi * b..(hi + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_SLOT_DIM,
                    ]);
                    let vt = tgt_v.clone().slice([
                        hi * b..(hi + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_SLOT_DIM,
                    ]);
                    let tgt_pt = tgt_all_inner.clone().slice([
                        hi * b..(hi + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_PATCH_DIM,
                    ]);
                    let cd_tgt = cam_t
                        .clone()
                        .inner()
                        .slice([0..b, (w + hi)..(w + hi + 1), 0..2])
                        * (-2.0 / 15.0);
                    let ts = valid_m.step_persistent_slots_from_kv(
                        kt,
                        vt,
                        &tgt_pt,
                        tgt_prior.as_ref(),
                        Some(&cd_tgt),
                        &infer_grids,
                    );
                    let t_mass = ts.obs_masks.clone().mean_dim(2);
                    let t_act = activation::relu((t_mass - 0.015) * 100.0).clamp(0.0, 1.0);
                    tgt_slots.push(Tensor::from_inner(ts.slots.clone()));
                    tgt_xys.push(Tensor::from_inner(ts.xy.clone()));
                    tgt_active.push(Tensor::from_inner(t_act));
                    tgt_prior = Some(ts);
                }

                let sw = Tensor::cat(slots_w, 1);
                let xw = Tensor::cat(xys_w, 1);
                let vw = Tensor::cat(vels_w, 1);
                let cw = cam_t.clone().slice([0..b, 0..w, 0..PHYSICS_CAM_DIM]);
                let mut future_cams = Vec::with_capacity(h_train);
                for hi in 0..h_train {
                    future_cams.push(
                        cam_t
                            .clone()
                            .slice([0..b, (w + hi)..(w + hi + 1), 0..PHYSICS_CAM_DIM])
                            .reshape([b, PHYSICS_CAM_DIM]),
                    );
                }
                let cur_last = frames_in_all.clone().slice([
                    (w - 1) * b..w * b,
                    0..PHYSICS_NUM_PATCHES,
                    0..PHYSICS_PATCH_DIM,
                ]);
                let prev1_raw = frames_in_all.clone().slice([
                    (w - 2) * b..(w - 1) * b,
                    0..PHYSICS_NUM_PATCHES,
                    0..PHYSICS_PATCH_DIM,
                ]);
                let prev2_raw = frames_in_all.slice([
                    (w - 3) * b..(w - 2) * b,
                    0..PHYSICS_NUM_PATCHES,
                    0..PHYSICS_PATCH_DIM,
                ]);
                let wm1 = Tensor::<3>::from_data(
                    TensorData::new(
                        cpu.hist_warps_flat[0].clone(),
                        [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                    ),
                    &train_dev,
                );
                let wm2 = Tensor::<3>::from_data(
                    TensorData::new(
                        cpu.hist_warps_flat[1].clone(),
                        [b, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                    ),
                    &train_dev,
                );
                let prev1_al = wm1.clone().matmul(prev1_raw);
                let prev2_al = wm1.matmul(wm2.matmul(prev2_raw));
                let prev1_al_cf = prev1_al.clone().detach();
                // Self-supervised figure-ground motion mask loss on unoccluded clips: teaches
                // slots 0..PHYSICS_FG_SLOTS to concentrate attention mass on moving foreground objects.
                let l_fg_seg = if !apply_occ {
                    if let Some(ref st_last) = prior_st {
                        let mot_p = (cur_last.clone() - prev1_al.clone())
                            .abs()
                            .mean_dim(2)
                            .detach();
                        let mot_m = mot_p.clone().mean_dim(1);
                        let fg_tgt = activation::sigmoid((mot_p - mot_m * 1.6 - 0.025) * 35.0)
                            .reshape([b, 1, PHYSICS_NUM_PATCHES]);
                        let fg_att = st_last
                            .obs_masks
                            .clone()
                            .slice([0..b, 0..PHYSICS_FG_SLOTS, 0..PHYSICS_NUM_PATCHES])
                            .sum_dim(1)
                            .clamp(1e-4, 1.0 - 1e-4);
                        let one_m_t = fg_tgt.clone().neg() + 1.0;
                        let one_m_p = fg_att.clone().neg() + 1.0;
                        (fg_tgt * fg_att.log() * 3.0 + one_m_t * one_m_p.log())
                            .neg()
                            .mean()
                            .reshape([1])
                            * 0.45
                    } else {
                        Tensor::<1>::zeros([1], &train_dev)
                    }
                } else {
                    Tensor::<1>::zeros([1], &train_dev)
                };
                let slot_app_last = prior_st
                    .as_ref()
                    .map(|p| p.slot_app.clone())
                    .unwrap_or_else(|| {
                        Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, PHYSICS_PATCH_DIM], &train_dev)
                    });
                let rollouts = model.rollout_multi_step(
                    sw,
                    xw,
                    vw,
                    cw,
                    &future_cams,
                    &future_warps,
                    slot_app_last,
                    cur_last.clone(),
                    prev1_al,
                    prev2_al,
                    h_train,
                    &train_grids,
                );

                let mut l_roll = Tensor::<1>::zeros([1], &train_dev);
                let mut l_cf = Tensor::<1>::zeros([1], &train_dev);
                let mut prev_ref = cur_last;
                for (hi, (ps, px, npr, pp)) in rollouts.into_iter().enumerate() {
                    let wt = h_weights[hi];
                    let tgt_p = frames_tgt_all.clone().slice([
                        hi * b..(hi + 1) * b,
                        0..PHYSICS_NUM_PATCHES,
                        0..PHYSICS_PATCH_DIM,
                    ]);
                    let warped_ref = future_warps[hi].clone().matmul(prev_ref);
                    prev_ref = tgt_p.clone();

                    // GPU-only normalized focal weighting (zero GPU fence stalls!).
                    let diff_gt = (tgt_p.clone() - warped_ref.clone()).abs().mean_dim(2).detach();
                    let diff_mean = diff_gt.clone().mean_dim(1).add_scalar(1e-4);
                    let w_focal = (diff_gt.clone() / diff_mean).clamp(0.0, 3.0) * 2.0 + 1.0;
                    let err_p = (pp.clone() - tgt_p.clone()).abs();
                    let l_patch = (err_p.clone() * w_focal.clone()).mean();

                    // Contrastive counterfactual VoE hinge/margin loss at h=1 against synthetic
                    // vanish, teleport, appearance-mutation, and wall-passthrough negatives.
                    if hi == 0 {
                        let margin = 0.055_f32;
                        let fg_w = (diff_gt * 8.0).clamp(0.0, 1.0); // [B, 256, 1]
                        let inv_fg = fg_w.clone().neg() + 1.0;
                        let clip_act = activation::relu((fg_w.clone().mean_dim(1) - 0.025) * 20.0)
                            .clamp(0.0, 1.0);
                        let err_pos = (err_p * w_focal.clone()).mean_dim(2).mean_dim(1); // [B, 1, 1]

                        // 1. Vanish (permanence): moving fg vanishes into camera-warped bg.
                        let neg_vanish =
                            (warped_ref.clone() * fg_w.clone() + tgt_p.clone() * inv_fg.clone())
                                .detach();
                        let e_van = ((pp.clone() - neg_vanish).abs() * w_focal.clone())
                            .mean_dim(2)
                            .mean_dim(1);
                        let h_van =
                            (activation::relu(err_pos.clone() - e_van + margin) * clip_act.clone())
                                .mean();

                        // 2. Teleport (continuity): discontinuous 4-patch jump of tgt_p.
                        let sh_c2 = train_grids.shift_c[4].clone().repeat_dim(0, b);
                        let sh_r2 = train_grids.shift_r[0].clone().repeat_dim(0, b);
                        let neg_tele = sh_r2
                            .matmul(sh_c2.clone().matmul(sh_c2.matmul(tgt_p.clone())))
                            .detach();
                        let e_tele = ((pp.clone() - neg_tele).abs() * w_focal.clone())
                            .mean_dim(2)
                            .mean_dim(1);
                        let h_tele =
                            (activation::relu(err_pos.clone() - e_tele + margin) * clip_act.clone())
                                .mean();

                        // 3. Appearance Mutation (immutability): swap fg patches across batch.
                        let h_mut = if b >= 2 {
                            let tgt_perm = Tensor::cat(
                                vec![
                                    tgt_p.clone().slice([
                                        1..b,
                                        0..PHYSICS_NUM_PATCHES,
                                        0..PHYSICS_PATCH_DIM,
                                    ]),
                                    tgt_p.clone().slice([
                                        0..1,
                                        0..PHYSICS_NUM_PATCHES,
                                        0..PHYSICS_PATCH_DIM,
                                    ]),
                                ],
                                0,
                            );
                            let neg_mut =
                                (tgt_perm * fg_w + tgt_p.clone() * inv_fg).detach();
                            let e_mut = ((pp.clone() - neg_mut).abs() * w_focal.clone())
                                .mean_dim(2)
                                .mean_dim(1);
                            (activation::relu(err_pos.clone() - e_mut + margin) * clip_act)
                                .mean()
                        } else {
                            Tensor::<1>::zeros([1], &train_dev)
                        };

                        // 4. Wall Pass-Through / Linear Ghosting (solidity): linear extrapolation
                        // violates non-linear solid collision/bounce acceleration.
                        let lin_extrap = (warped_ref.clone() * 2.0
                            - future_warps[0].clone().matmul(prev1_al_cf.clone()))
                        .detach();
                        let accel = (tgt_p.clone() - lin_extrap.clone())
                            .abs()
                            .mean_dim(2)
                            .mean_dim(1)
                            .detach();
                        let accel_gate = activation::relu((accel - 0.055) * 18.0).clamp(0.0, 1.0);
                        let e_ghost = ((pp.clone() - lin_extrap).abs() * w_focal)
                            .mean_dim(2)
                            .mean_dim(1);
                        let h_ghost =
                            (activation::relu(err_pos - e_ghost + margin) * accel_gate).mean();

                        l_cf = (h_van + h_tele + h_mut + h_ghost).reshape([1]) * 0.40;
                    }

                    let dot = (pp.clone() * tgt_p.clone()).sum_dim(2);
                    let nr = (pp.clone() * pp.clone())
                        .sum_dim(2)
                        .add_scalar(1e-6)
                        .sqrt();
                    let nt = (tgt_p.clone() * tgt_p)
                        .sum_dim(2)
                        .add_scalar(1e-6)
                        .sqrt();
                    let l_pcos = (dot / (nr * nt)).mean().neg() + 1.0;

                    let s_dot = (ps.clone() * tgt_slots[hi].clone()).sum_dim(2);
                    let sn1 = (ps.clone() * ps.clone()).sum_dim(2).add_scalar(1e-6).sqrt();
                    let sn2 = (tgt_slots[hi].clone() * tgt_slots[hi].clone())
                        .sum_dim(2)
                        .add_scalar(1e-6)
                        .sqrt();
                    let l_scos_fg = (s_dot.clone() / (sn1.clone() * sn2.clone()))
                        .slice([0..b, 0..PHYSICS_FG_SLOTS, 0..1])
                        .mean()
                        .neg()
                        + 1.0;
                    let l_scos_bg = (s_dot / (sn1 * sn2))
                        .slice([0..b, PHYSICS_FG_SLOTS..PHYSICS_NUM_SLOTS, 0..1])
                        .mean()
                        .neg()
                        + 1.0;
                    let s_abs = (ps - tgt_slots[hi].clone()).abs();
                    let x_abs = (px - tgt_xys[hi].clone()).abs();
                    let l_slot_fg = s_abs
                        .clone()
                        .slice([0..b, 0..PHYSICS_FG_SLOTS, 0..PHYSICS_SLOT_DIM])
                        .mean()
                        + l_scos_fg * 0.25
                        + x_abs
                            .clone()
                            .slice([0..b, 0..PHYSICS_FG_SLOTS, 0..2])
                            .mean()
                            * 0.5;
                    let l_slot_bg = s_abs
                        .slice([0..b, PHYSICS_FG_SLOTS..PHYSICS_NUM_SLOTS, 0..PHYSICS_SLOT_DIM])
                        .mean()
                        + l_scos_bg * 0.25
                        + x_abs
                            .slice([0..b, PHYSICS_FG_SLOTS..PHYSICS_NUM_SLOTS, 0..2])
                            .mean()
                            * 0.5;
                    // Focus predictor capacity 2x higher on foreground object-file trajectories.
                    let l_slot = l_slot_fg * (2.0 / 3.0) + l_slot_bg * (1.0 / 3.0);

                    let pr_cl = npr.clamp(1e-4, 1.0 - 1e-4);
                    let ta = tgt_active[hi].clone();
                    let one_m_ta = ta.clone().neg() + 1.0;
                    let one_m_pr = pr_cl.clone().neg() + 1.0;
                    let l_pres_pred =
                        (ta * pr_cl.log() + one_m_ta * one_m_pr.log()).neg().mean();

                    l_roll = l_roll
                        + ((l_patch + l_pcos * 0.40 + l_slot * 1.0 + l_pres_pred * 0.20) * wt)
                            .reshape([1]);
                }

                let loss = l_dino
                    + l_pres
                    + l_fg_seg
                    + l_roll * (if apply_occ { 1.35 } else { 1.0 })
                    + l_cf;
                let l_val = loss.clone().into_scalar::<f32>();
                if l_val.is_finite() {
                    let grads = loss.backward();
                    let grads = GradientsParams::from_grads(grads, &model);
                    model = opt.step(lr, model, grads);
                    loss_sum += l_val;
                    steps += 1;
                }
                let _ = n2;
            }
                Ok((model, loss_sum, steps))
            })?;
        model = next_model;

        let valid_model = model.clone().valid().to_device(&infer_dev);
        let vm = eval_val_metrics_from_paths(
            &valid_model,
            val_paths,
            &val_cam_cache,
            &infer_dev,
            &infer_grids,
            0,
        )?;
        let (val_cos, val_pred, val_copy, val_warped, val_active, val_cf) = (
            vm.recon_cos,
            vm.pred_l1,
            vm.copy_l1,
            vm.warped_copy_l1,
            vm.active_slots,
            vm.cf_acc,
        );
        if !val_cos.is_finite() || !val_pred.is_finite() {
            return Err(WorkspaceError::InvalidConfig(format!(
                "NaN/Inf detected in validation at epoch {}: val_cos={val_cos} val_pred={val_pred}",
                ep + 1
            )));
        }
        let score = (val_warped - val_pred) * 20.0 + val_cos * 1.5 + val_cf * 0.5;
        let min_save_ep = if resumed { 1 } else { cfg.epochs.min(4) };
        if (ep + 1 >= min_save_ep && score > best_score) || best_score == f32::NEG_INFINITY {
            best_score = score;
            valid_model.save_checkpoint(&best_ckpt_path)?;
        }

        let rep = PhysicsEpochReport {
            epoch: ep + 1,
            train_loss: loss_sum / steps.max(1) as f32,
            val_slot_recon_cos: val_cos,
            val_patch_pred_l1: val_pred,
            val_copy_last_l1: val_copy,
            val_warped_copy_l1: val_warped,
            val_active_slots: val_active,
            val_cf_acc: val_cf,
            elapsed_secs: t0.elapsed().as_secs_f32(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    let final_model = SlotPhysicsWorldModel::new(&infer_dev)
        .load_checkpoint(&best_ckpt_path)
        .unwrap_or_else(|_| model.valid().to_device(&infer_dev));
    let sample_diags = eval_val_metrics_from_paths(
        &final_model,
        val_paths,
        &val_cam_cache,
        &infer_dev,
        &infer_grids,
        5,
    )?
    .samples;
    Ok((final_model, reports, sample_diags))
}

// ---------------------------------------------------------------------------
// 7. Unit Tests (`M133b`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m133b_slot_physics_forward_backward_finite_and_bpk_roundtrip() {
        let dev = Device::flex();
        let train_dev = dev.clone().autodiff();
        let grids = PhysicsStaticGrids::new(&train_dev);
        let model = SlotPhysicsWorldModel::new(&train_dev);
        let b = 2usize;
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let p_data: Vec<f32> = (0..b * stride)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let pt = Tensor::<3>::from_data(
            TensorData::new(p_data, [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            &train_dev,
        );
        let st1 = model.step_persistent_slots(pt.clone(), None, None, &grids);
        assert_eq!(st1.slots.dims(), [b, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]);
        assert_eq!(st1.xy.dims(), [b, PHYSICS_NUM_SLOTS, 2]);
        let st2 = model.step_persistent_slots(pt.clone(), Some(&st1), None, &grids);
        assert_eq!(st2.vis_gate.dims(), [b, PHYSICS_NUM_SLOTS, 1]);
        assert_eq!(st2.presence.dims(), [b, PHYSICS_NUM_SLOTS, 1]);

        let (rec, masks) = model
            .encoder
            .decode_patches_with_masks(st2.slots.clone(), st2.xy.clone(), &grids);
        let mask_sum = masks.sum_dim(1).mean().into_scalar::<f32>();
        assert!(
            (mask_sum - 1.0).abs() < 1e-3,
            "decoder alpha masks must sum to 1, got {mask_sum}"
        );
        let loss_dec = (rec - pt.clone()).abs().mean();
        // Exercise rollout_multi_step (h=2) forward + backward finiteness.
        let sw = Tensor::cat(
            vec![st2.slots.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]); PHYSICS_WINDOW_FRAMES],
            1,
        );
        let xw = Tensor::cat(
            vec![st2.xy.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 2]); PHYSICS_WINDOW_FRAMES],
            1,
        );
        let vw = Tensor::<4>::zeros([b, PHYSICS_WINDOW_FRAMES, PHYSICS_NUM_SLOTS, 2], &train_dev);
        let cw = Tensor::<3>::zeros([b, PHYSICS_WINDOW_FRAMES, PHYSICS_CAM_DIM], &train_dev);
        let fc = vec![Tensor::<2>::zeros([b, PHYSICS_CAM_DIM], &train_dev); 2];
        let mut eye_n = vec![0.0_f32; PHYSICS_NUM_PATCHES * PHYSICS_NUM_PATCHES];
        for i in 0..PHYSICS_NUM_PATCHES {
            eye_n[i * PHYSICS_NUM_PATCHES + i] = 1.0;
        }
        let eye_t = Tensor::<3>::from_data(
            TensorData::new(eye_n, [1, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES]),
            &train_dev,
        )
        .repeat_dim(0, b);
        let fw = vec![eye_t.clone(), eye_t];
        let roll = model.rollout_multi_step(
            sw,
            xw,
            vw,
            cw,
            &fc,
            &fw,
            st2.slot_app.clone(),
            pt.clone(),
            pt.clone(),
            pt.clone(),
            2,
            &grids,
        );
        assert_eq!(roll.len(), 2);
        let loss = loss_dec + (roll[0].3.clone() - pt.clone()).abs().mean() + (roll[1].3.clone() - pt).abs().mean();
        let lv = loss.clone().into_scalar::<f32>();
        assert!(lv.is_finite());
        let grads = loss.backward();
        let _ = GradientsParams::from_grads(grads, &model);

        let valid = model.valid().to_device(&dev);
        let tmp = std::env::temp_dir().join(format!("m133b_test_{}.bpk", std::process::id()));
        valid.save_checkpoint(&tmp).expect("save bpk");
        let reloaded = SlotPhysicsWorldModel::new(&dev)
            .load_checkpoint(&tmp)
            .expect("load bpk");
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("meta.json"));
        assert_eq!(valid.param_count(), reloaded.param_count());
    }

    #[test]
    fn m133b_subpatch_camera_warp_cancels_pan_and_preserves_local_anomaly() {
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let mut prev = vec![0.0_f32; stride];
        let mut cur = vec![0.0_f32; stride];
        let make_bg = |r: usize, c: usize, ch: usize| -> f32 {
            ((r * 7 + c * 13 + ch) % 19) as f32 * 0.08
        };
        for r in 0..PHYSICS_GRID_H {
            for c in 0..PHYSICS_GRID_W {
                let off = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
                for ch in 0..PHYSICS_PATCH_DIM {
                    prev[off + ch] = make_bg(r, c, ch);
                    if r >= 1 && c >= 1 {
                        cur[off + ch] = make_bg(r - 1, c - 1, ch);
                    }
                }
            }
        }
        let (dr, dc, zoom, min_e, zero_e) = estimate_subpatch_camera_motion_16x16(&prev, &cur);
        assert!(
            (dr - 1.0).abs() <= 0.26 && (dc - 1.0).abs() <= 0.26 && (zoom - 1.0).abs() <= 0.04,
            "expected ~(1, 1, 1.0) pan, got ({dr}, {dc}, {zoom})"
        );
        assert!(min_e < 1e-3 && zero_e > 0.05);

        let mut warped = vec![0.0_f32; stride];
        warp_patches_bilinear_16x16(&prev, dr, dc, zoom, &mut warped);

        // Inject a local anomaly (vanished/teleported object in a 2x2 patch block).
        let mut cur_anom = cur.clone();
        for r in 7..9 {
            for c in 7..9 {
                let off = (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
                for ch in 0..PHYSICS_PATCH_DIM {
                    cur_anom[off + ch] = 3.5;
                }
            }
        }
        let (e_ok, _) = patch_residual_stats(&warped, &cur, 1, 4);
        let (e_bad, _) = patch_residual_stats(&warped, &cur_anom, 1, 4);
        assert!(e_ok < 1e-3, "expected clean warp residual, got {e_ok}");
        assert!(e_bad > 1.0, "anomaly must remain sharply detectable after warp");
    }

    #[test]
    fn m133b_camera_compensated_coasting_and_batched_voe_equivalence() {
        let dev = Device::flex();
        let grids = PhysicsStaticGrids::new(&dev);
        let model = SlotPhysicsWorldModel::new(&dev);
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let b = 1usize;
        let p_data: Vec<f32> = (0..stride)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let pt = Tensor::<3>::from_data(
            TensorData::new(p_data.clone(), [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            &dev,
        );
        let st1 = model.step_persistent_slots(pt.clone(), None, None, &grids);
        // Simulate background shifting +1.5 cols right (dr=0, dc=+1.5 -> cam_delta_xy=[0, -0.1]).
        let cam_d = Tensor::<3>::from_data(TensorData::new(vec![0.0_f32, -0.1], [b, 1, 2]), &dev);
        let st2 = model.step_persistent_slots(pt, Some(&st1), Some(&cam_d), &grids);
        assert_eq!(st2.obs_mass.dims(), [b, PHYSICS_NUM_SLOTS, 1]);
        assert!(st2.xy.clone().into_data().convert::<f32>().try_to_vec::<f32>().expect("xy").iter().all(|v| v.is_finite()));

        // Verify batched B=2 VoE matches single-video B=1 VoE on identical clips.
        let nf1 = PHYSICS_WINDOW_FRAMES + 3;
        let nf2 = PHYSICS_WINDOW_FRAMES + 4;
        let clip1: Vec<f32> = (0..nf1 * stride).map(|i| ((i % 31) as f32 - 15.0) * 0.03).collect();
        let clip2: Vec<f32> = (0..nf2 * stride).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
        let v1_single = compute_m133_batch_video_voe_with_gpu(&model, &[(&clip1, nf1)], 8, &dev, &grids).expect("b1 c1");
        let v2_single = compute_m133_batch_video_voe_with_gpu(&model, &[(&clip2, nf2)], 8, &dev, &grids).expect("b1 c2");
        let v_batch = compute_m133_batch_video_voe_with_gpu(&model, &[(&clip1, nf1), (&clip2, nf2)], 8, &dev, &grids).expect("b2");
        for arm in 0..9 {
            assert!(
                (v1_single[0][arm] - v_batch[0][arm]).abs() < 1e-4,
                "arm {arm} clip1 mismatch: {} vs {}",
                v1_single[0][arm],
                v_batch[0][arm]
            );
            assert!(
                (v2_single[0][arm] - v_batch[1][arm]).abs() < 1e-4,
                "arm {arm} clip2 mismatch: {} vs {}",
                v2_single[0][arm],
                v_batch[1][arm]
            );
        }
    }
}
