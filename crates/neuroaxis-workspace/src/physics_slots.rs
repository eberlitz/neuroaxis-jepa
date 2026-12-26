//! `M133` — Auto-Learned Persistent Object Slots (`DINOSAUR`, `R-340` / `SlotFormer`, `R-339` /
//! `PLATO`, `R-338`) + Long-Horizon Recurrent Spatial-Temporal Physics World Model on Native
//! `256×256` (`16×16` patches, `320d`) + Camera-Motion-Invariant VoE (`IntPhys 2`, `R-182`).
//!
//! Zero edits to frozen `data/checkpoints/` (`vision_dual_tower_512d.bpk` stays read-only).
//! Stages checkpoints strictly in `data/checkpoints_m133_physics/`.

use std::fs;
use std::path::{Path, PathBuf};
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
pub const PHYSICS_NUM_SLOTS: usize = 8;
pub const PHYSICS_SLOT_DIM: usize = 192;
pub const PHYSICS_WINDOW_FRAMES: usize = 8;
pub const PHYSICS_CLIP_FRAMES: usize = 12;
pub const PHYSICS_CAM_DIM: usize = 6;
pub const PHYSICS_STAGING_DIR: &str = "data/checkpoints_m133_physics";
pub const PHYSICS_CKPT_NAME: &str = "slot_physics_256_512d.bpk";
pub const PHYSICS_NUM_BLOCKS: usize = 3;
pub const PHYSICS_NUM_HEADS: usize = 6; // 192 / 6 = 32 per head
pub const PHYSICS_HEAD_DIM: usize = PHYSICS_SLOT_DIM / PHYSICS_NUM_HEADS;
pub const PHYSICS_FF_DIM: usize = 384;
pub const PHYSICS_SLOT_ITERS: usize = 3;

// ---------------------------------------------------------------------------
// 1. Compact `i8` Quantized Feature Shard Storage (Zero Extra Crates)
// ---------------------------------------------------------------------------

/// Compact per-clip quantized `[PHYSICS_CLIP_FRAMES, 256, 320]` feature shard (~983 KB on disk).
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
        buf.extend_from_slice(b"M133");
        buf.extend_from_slice(&(self.frames as u32).to_le_bytes());
        buf.extend_from_slice(&self.scale.to_le_bytes());
        for &q in &self.data {
            buf.push(q as u8);
        }
        fs::write(path, buf)
            .map_err(|e| WorkspaceError::Store(format!("write {}: {e}", path.display())))
    }

    pub fn load_file(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", path.display())))?;
        if bytes.len() < 12 || &bytes[0..4] != b"M133" {
            return Err(WorkspaceError::Store(format!(
                "invalid M133 shard header: {}",
                path.display()
            )));
        }
        let frames = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let scale = f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let expected = frames * PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        if bytes.len() != 12 + expected {
            return Err(WorkspaceError::Store(format!(
                "corrupt M133 shard {}: expected {} bytes, got {}",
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
// 2. Camera-Motion Registration & Helper Math (Pure Rust, Panic-Free)
// ---------------------------------------------------------------------------

/// Fast `[-2..=2]×[-2..=2]` integer grid registration over `[256, 320]` patches.
/// Returns `(best_dr, best_dc, min_median_err, zero_shift_median_err)`.
pub fn estimate_grid_shift_16x16(prev_patches: &[f32], cur_patches: &[f32]) -> (i32, i32, f32, f32) {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if prev_patches.len() < stride || cur_patches.len() < stride {
        return (0, 0, 0.0, 0.0);
    }
    let ch_step = 10usize; // 32 strided channels for <0.05 ms registration
    let mut errs = Vec::with_capacity(PHYSICS_NUM_PATCHES);
    let mut best = (0i32, 0i32, f32::INFINITY);
    let mut zero_med = 0.0_f32;

    for dr in -2i32..=2 {
        for dc in -2i32..=2 {
            errs.clear();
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
                    errs.push(sum / cnt.max(1) as f32);
                }
            }
            if errs.is_empty() {
                continue;
            }
            errs.sort_by(|a, b| a.total_cmp(b));
            let med = errs[errs.len() / 2];
            if dr == 0 && dc == 0 {
                zero_med = med;
            }
            if med < best.2 {
                best = (dr, dc, med);
            }
        }
    }
    (best.0, best.1, best.2, zero_med)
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
    let mut errs = Vec::with_capacity(PHYSICS_NUM_PATCHES);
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
            errs.push(sum / PHYSICS_PATCH_DIM as f32);
        }
    }
    if errs.is_empty() {
        return (0.0, 0.0);
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let med = errs[errs.len() / 2];
    let k = top_k.clamp(1, errs.len());
    let topk_mean = errs[errs.len() - k..].iter().sum::<f32>() / k as f32;
    (topk_mean, med)
}

fn build_coord_grid_4() -> Vec<f32> {
    let mut out = Vec::with_capacity(PHYSICS_NUM_PATCHES * 4);
    let hm = (PHYSICS_GRID_H - 1).max(1) as f32;
    let wm = (PHYSICS_GRID_W - 1).max(1) as f32;
    for r in 0..PHYSICS_GRID_H {
        let y = r as f32 / hm;
        for c in 0..PHYSICS_GRID_W {
            let x = c as f32 / wm;
            out.push(y);
            out.push(x);
            out.push(1.0 - y);
            out.push(1.0 - x);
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

// ---------------------------------------------------------------------------
// 3. `DinosaurSlotEncoder` (`R-340`) & `SlotPhysicsWorldModel` (`R-338`, `R-339`)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
pub struct DinosaurSlotEncoder {
    in_proj: Linear,
    in_norm: LayerNorm,
    slot_init: Linear,
    carry_proj: Linear,
    slot_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    upd_gate: Linear,
    upd_fc1: Linear,
    upd_fc2: Linear,
    // Factorized DINOSAUR decoder (avoids giant [B, K, 256, 192] broadcast activations).
    dec_feat: Linear,
    dec_query: Linear,
    pos_queries: Param<Tensor<3>>, // [1, 192, 256]
    pos_proj: Linear,
    dec_refine: Linear,
}

impl DinosaurSlotEncoder {
    pub fn new(device: &Device) -> Self {
        let pos_data = TensorData::new(
            {
                let mut v = Vec::with_capacity(PHYSICS_SLOT_DIM * PHYSICS_NUM_PATCHES);
                let mut s = 0x517c_c1b7_2722_0a95u64;
                for _ in 0..(PHYSICS_SLOT_DIM * PHYSICS_NUM_PATCHES) {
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
            [1, PHYSICS_SLOT_DIM, PHYSICS_NUM_PATCHES],
        );
        Self {
            in_proj: LinearConfig::new(PHYSICS_PATCH_DIM + 4, PHYSICS_SLOT_DIM).init(device),
            in_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_init: LinearConfig::new(PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM).init(device),
            carry_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            slot_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            q_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            k_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            v_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            upd_gate: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_SLOT_DIM).init(device),
            upd_fc1: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_SLOT_DIM).init(device),
            upd_fc2: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            dec_feat: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_PATCH_DIM).init(device),
            dec_query: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            pos_queries: Param::from_data(pos_data, device),
            pos_proj: LinearConfig::new(4, PHYSICS_PATCH_DIM).init(device),
            dec_refine: LinearConfig::new(PHYSICS_PATCH_DIM, PHYSICS_PATCH_DIM).init(device),
        }
    }

    /// Runs `3`-iteration competitive Slot Attention over `[B, 256, 320]` patches.
    /// Returns `(slots [B, 8, 192], xy_centroids [B, 8, 2], masks [B, 8, 256])`.
    pub fn bind_frame_slots(
        &self,
        patches: Tensor<3>,
        prev_slots: Option<Tensor<3>>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, n_cells, _] = patches.dims();
        let dev = patches.device();
        let c4 = build_coord_grid_4();
        let c4_t = Tensor::<3>::from_data(TensorData::new(c4, [1, n_cells, 4]), &dev)
            .repeat_dim(0, b);
        let x_in = Tensor::cat(vec![patches, c4_t], 2);
        let feats = self
            .in_norm
            .forward(activation::gelu(self.in_proj.forward(x_in)));
        let k = self.k_proj.forward(feats.clone()); // [B, 256, 192]
        let v = self.v_proj.forward(feats); // [B, 256, 192]

        let mut slots = if let Some(ps) = prev_slots {
            self.slot_norm
                .forward(ps.clone() + self.carry_proj.forward(ps) * 0.25)
        } else {
            let mut eye = vec![0.0_f32; PHYSICS_NUM_SLOTS * PHYSICS_NUM_SLOTS];
            for i in 0..PHYSICS_NUM_SLOTS {
                eye[i * PHYSICS_NUM_SLOTS + i] = 1.0;
            }
            let eye_t = Tensor::<3>::from_data(
                TensorData::new(eye, [1, PHYSICS_NUM_SLOTS, PHYSICS_NUM_SLOTS]),
                &dev,
            )
            .repeat_dim(0, b);
            self.slot_norm.forward(self.slot_init.forward(eye_t))
        };

        let scale = (PHYSICS_SLOT_DIM as f32).sqrt().recip();
        let kt = k.swap_dims(1, 2); // [B, 192, 256]
        let mut last_masks = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, n_cells], &dev);

        for _ in 0..PHYSICS_SLOT_ITERS {
            let s_norm = self.slot_norm.forward(slots.clone());
            let q = self.q_proj.forward(s_norm); // [B, K, 192]
            let logits = q.matmul(kt.clone()) * scale; // [B, K, 256]
            let attn = activation::softmax(logits, 1); // competitive across slots (dim 1)
            last_masks = attn.clone();
            let denom = attn.clone().sum_dim(2) + 1e-5; // [B, K, 1]
            let updates = attn.matmul(v.clone()) / denom; // [B, K, 192]
            let cat = Tensor::cat(vec![slots.clone(), updates], 2); // [B, K, 384]
            let gate = activation::sigmoid(self.upd_gate.forward(cat.clone()));
            let cand = self
                .upd_fc2
                .forward(activation::gelu(self.upd_fc1.forward(cat)));
            slots = self.slot_norm.forward(slots + gate * cand);
        }

        // Exact differentiable spatial centroids from slot attention masks [B, K, 256] @ [1, 256, 2]
        let xy_grid = Tensor::<3>::from_data(
            TensorData::new(build_xy_coords_2(), [1, n_cells, 2]),
            &dev,
        )
        .repeat_dim(0, b);
        let mass = last_masks.clone().sum_dim(2) + 1e-5; // [B, K, 1]
        let xy = last_masks.clone().matmul(xy_grid) / mass; // [B, K, 2]
        (slots, xy, last_masks)
    }

    /// Factorized `DINOSAUR` patch-feature decoder: `[B, K, 192] -> [B, 256, 320]`.
    pub fn decode_patches(&self, slots: Tensor<3>) -> Tensor<3> {
        let [b, _k, _d] = slots.dims();
        let dev = slots.device();
        let s_n = self.slot_norm.forward(slots);
        let slot_feat = self.dec_feat.forward(s_n.clone()); // [B, K, 320]
        let q = self.dec_query.forward(s_n); // [B, K, 192]
        let pq = self.pos_queries.val().repeat_dim(0, b); // [B, 192, 256]
        let mask_logits = q.matmul(pq) * (PHYSICS_SLOT_DIM as f32).sqrt().recip(); // [B, K, 256]
        let masks = activation::softmax(mask_logits, 1); // [B, K, 256]
        let c4 = build_coord_grid_4();
        let c4_t = Tensor::<3>::from_data(TensorData::new(c4, [1, PHYSICS_NUM_PATCHES, 4]), &dev)
            .repeat_dim(0, b);
        let recon = masks.swap_dims(1, 2).matmul(slot_feat) + self.pos_proj.forward(c4_t) * 0.25; // [B, 256, 320]
        recon.clone() + self.dec_refine.forward(activation::gelu(recon)) * 0.5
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

    fn mha_3d(x: Tensor<3>, qkv_lin: &Linear, out_lin: &Linear, causal: bool) -> Tensor<3> {
        let [n, seq, d] = x.dims();
        let dev = x.device();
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
        if causal {
            let mut mask = vec![0.0_f32; seq * seq];
            for i in 0..seq {
                for j in (i + 1)..seq {
                    mask[i * seq + j] = -1e9;
                }
            }
            let mask_t = Tensor::<4>::from_data(TensorData::new(mask, [1, 1, seq, seq]), &dev);
            att = att + mask_t;
        }
        let p = activation::softmax(att, 3);
        let ctx = p
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([n, seq, d]);
        out_lin.forward(ctx)
    }

    /// Factorized spatial (across `K` slots) + causal temporal (across `T` frames) + FFN.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, t, k, d] = x.dims();
        // 1. Spatial self-attention across K slots per frame.
        let xs = x.clone().reshape([b * t, k, d]);
        let hs = Self::mha_3d(self.norm_s.forward(xs), &self.qkv_s, &self.out_s, false)
            .reshape([b, t, k, d]);
        let x = x + hs;

        // 2. Causal temporal self-attention across T frames per slot.
        let xt = x.clone().swap_dims(1, 2).reshape([b * k, t, d]);
        let ht = Self::mha_3d(self.norm_t.forward(xt), &self.qkv_t, &self.out_t, true)
            .reshape([b, k, t, d])
            .swap_dims(1, 2);
        let x = x + ht;

        // 3. Pre-LN FFN.
        let xf = self.norm_f.forward(x.clone());
        x + self.ff2.forward(activation::gelu(self.ff1.forward(xf)))
    }
}

#[derive(Module, Debug)]
pub struct SlotPhysicsWorldModel {
    pub encoder: DinosaurSlotEncoder,
    cam_proj: Linear,
    xy_in_proj: Linear,
    temporal_pos: Linear,
    blocks: Vec<SlotPhysicsBlock>,
    final_norm: LayerNorm,
    slot_delta_head: Linear,
    xy_delta_head: Linear,
}

impl SlotPhysicsWorldModel {
    pub fn new(device: &Device) -> Self {
        let blocks = (0..PHYSICS_NUM_BLOCKS)
            .map(|_| SlotPhysicsBlock::new(device))
            .collect();
        Self {
            encoder: DinosaurSlotEncoder::new(device),
            cam_proj: LinearConfig::new(PHYSICS_CAM_DIM, PHYSICS_SLOT_DIM).init(device),
            xy_in_proj: LinearConfig::new(2, PHYSICS_SLOT_DIM).init(device),
            temporal_pos: LinearConfig::new(PHYSICS_WINDOW_FRAMES, PHYSICS_SLOT_DIM).init(device),
            blocks,
            final_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            xy_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, 2).init(device),
        }
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Predicts `(next_slots [B, K, 192], next_xy [B, K, 2], next_patches [B, 256, 320])`
    /// from rolling slot window `[B, W, K, 192]`, centroids `[B, W, K, 2]`, camera shift `[B, W, 6]`,
    /// and the observed `last_patches [B, 256, 320]` using a slot-delta residual:
    /// `next_patches = last_patches + (decode_patches(next_slots) - decode_patches(last_slot))`.
    pub fn predict_next_from_window(
        &self,
        slot_win: Tensor<4>,
        xy_win: Tensor<4>,
        cam_win: Tensor<3>,
        last_patches: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, w, k, d] = slot_win.dims();
        let dev = slot_win.device();
        let cam_emb = self
            .cam_proj
            .forward(cam_win)
            .reshape([b, w, 1, d])
            .repeat_dim(2, k);
        let xy_emb = self.xy_in_proj.forward(xy_win.clone()) * 0.25;

        let mut tp = vec![0.0_f32; w * PHYSICS_WINDOW_FRAMES];
        for i in 0..w {
            let col = i.min(PHYSICS_WINDOW_FRAMES - 1);
            tp[i * PHYSICS_WINDOW_FRAMES + col] = 1.0;
        }
        let tp_emb = self
            .temporal_pos
            .forward(Tensor::<2>::from_data(
                TensorData::new(tp, [w, PHYSICS_WINDOW_FRAMES]),
                &dev,
            ))
            .reshape([1, w, 1, d])
            .repeat_dim(0, b)
            .repeat_dim(2, k);

        let mut h = slot_win.clone() + cam_emb + xy_emb + tp_emb;
        for blk in &self.blocks {
            h = blk.forward(h);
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
            .forward(last_slot.clone() + self.slot_delta_head.forward(h_last.clone()) * 0.5);
        let next_xy = last_xy + self.xy_delta_head.forward(h_last) * 0.25;
        let dec_cur = self.encoder.decode_patches(last_slot);
        let dec_next = self.encoder.decode_patches(next_slots.clone());
        let next_patches = last_patches + (dec_next - dec_cur);
        (next_slots, next_xy, next_patches)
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
            "milestone": "M133",
            "grid": [PHYSICS_GRID_H, PHYSICS_GRID_W],
            "patch_dim": PHYSICS_PATCH_DIM,
            "num_slots": PHYSICS_NUM_SLOTS,
            "slot_dim": PHYSICS_SLOT_DIM,
            "window_frames": PHYSICS_WINDOW_FRAMES,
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
// 4. Video VoE Inference (All 9 Arms incl. Camera-Registered Controls)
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

fn smooth3_max(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    if xs.len() < 3 {
        return xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    }
    xs.windows(3)
        .map(|w| (w[0] + w[1] + w[2]) / 3.0)
        .fold(f32::NEG_INFINITY, f32::max)
}

fn slice_max(xs: &[f32]) -> f32 {
    xs.iter().copied().fold(0.0_f32, f32::max)
}

fn vec_median(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 1e-5;
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2].max(1e-5)
}

fn cam_vec6(dr: i32, dc: i32, min_err: f32, zero_err: f32) -> [f32; PHYSICS_CAM_DIM] {
    let gain = if zero_err > 1e-5 {
        ((zero_err - min_err) / zero_err).clamp(0.0, 1.0)
    } else {
        0.0
    };
    [
        dr as f32 / 2.0,
        dc as f32 / 2.0,
        (dr.abs() + dc.abs()) as f32 / 4.0,
        gain,
        min_err.min(2.0),
        zero_err.min(2.0),
    ]
}

/// Scores a single decoded video's frozen `[N, 256, 320]` patch sequence across all 9 `M133` arms.
pub fn compute_m133_video_voe(
    model: &SlotPhysicsWorldModel,
    patches_all: &[f32],
    num_frames: usize,
    top_k: usize,
    device: &Device,
) -> Result<[f32; 9], WorkspaceError> {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    if num_frames < PHYSICS_WINDOW_FRAMES + 2 || patches_all.len() < num_frames * stride {
        return Err(WorkspaceError::InvalidConfig(format!(
            "video too short for M133 VoE: frames={num_frames}"
        )));
    }
    let k = PHYSICS_NUM_SLOTS;
    let d = PHYSICS_SLOT_DIM;
    let w = PHYSICS_WINDOW_FRAMES;

    // Step 1: Causal warm-started DINOSAUR slot extraction across all frames.
    let mut slots_all: Vec<Vec<f32>> = Vec::with_capacity(num_frames);
    let mut xy_all: Vec<Vec<f32>> = Vec::with_capacity(num_frames);
    let mut masks_all: Vec<Vec<f32>> = Vec::with_capacity(num_frames);
    let mut cam_all: Vec<[f32; PHYSICS_CAM_DIM]> = Vec::with_capacity(num_frames);
    let mut shift_all: Vec<(i32, i32)> = Vec::with_capacity(num_frames);
    let mut prev_slot_t: Option<Tensor<3>> = None;

    for t in 0..num_frames {
        let off = t * stride;
        let pt = Tensor::<3>::from_data(
            TensorData::new(
                patches_all[off..off + stride].to_vec(),
                [1, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
            ),
            device,
        );
        let (st, xt, mt) = model.encoder.bind_frame_slots(pt, prev_slot_t);
        prev_slot_t = Some(st.clone());
        let sv = st
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let xv = xt
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let mv = mt
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        slots_all.push(sv);
        xy_all.push(xv);
        masks_all.push(mv);
        if t == 0 {
            cam_all.push([0.0; PHYSICS_CAM_DIM]);
            shift_all.push((0, 0));
        } else {
            let p_off = (t - 1) * stride;
            let (dr, dc, me, ze) =
                estimate_grid_shift_16x16(&patches_all[p_off..p_off + stride], &patches_all[off..off + stride]);
            cam_all.push(cam_vec6(dr, dc, me, ze));
            shift_all.push((dr, dc));
        }
    }

    // Step 2: Batched sliding-window physics rollouts for t = W-1 .. N-2 predicting t+1.
    let n_win = num_frames - w;
    let mut slot_win_flat = Vec::with_capacity(n_win * w * k * d);
    let mut xy_win_flat = Vec::with_capacity(n_win * w * k * 2);
    let mut cam_win_flat = Vec::with_capacity(n_win * w * PHYSICS_CAM_DIM);
    let mut last_patch_flat = Vec::with_capacity(n_win * stride);
    for wi in 0..n_win {
        for j in 0..w {
            slot_win_flat.extend_from_slice(&slots_all[wi + j]);
            xy_win_flat.extend_from_slice(&xy_all[wi + j]);
            cam_win_flat.extend_from_slice(&cam_all[wi + j]);
        }
        let lp_off = (wi + w - 1) * stride;
        last_patch_flat.extend_from_slice(&patches_all[lp_off..lp_off + stride]);
    }
    let sw_t = Tensor::<4>::from_data(TensorData::new(slot_win_flat, [n_win, w, k, d]), device);
    let xw_t = Tensor::<4>::from_data(TensorData::new(xy_win_flat, [n_win, w, k, 2]), device);
    let cw_t = Tensor::<3>::from_data(
        TensorData::new(cam_win_flat, [n_win, w, PHYSICS_CAM_DIM]),
        device,
    );
    let lp_t = Tensor::<3>::from_data(
        TensorData::new(last_patch_flat, [n_win, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
        device,
    );
    let (ps_t, px_t, pp_t) = model.predict_next_from_window(sw_t, xw_t, cw_t, lp_t);
    let pred_slots = ps_t
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    let pred_xy = px_t
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    let pred_patches = pp_t
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

    let mut slot_errs = Vec::with_capacity(n_win);
    let mut xy_errs = Vec::with_capacity(n_win);
    let mut patch_inv_errs = Vec::with_capacity(n_win);
    let mut ctrl_copy_errs = Vec::with_capacity(n_win);
    let mut ctrl_cam_copy_errs = Vec::with_capacity(n_win);
    let mut ctrl_inertia_errs = Vec::with_capacity(n_win);
    let mut inertia_buf = vec![0.0_f32; stride];

    for wi in 0..n_win {
        let tgt_t = wi + w;
        let last_t = tgt_t - 1;
        let prev_t = tgt_t - 2;
        let tgt_s = &slots_all[tgt_t];
        let tgt_x = &xy_all[tgt_t];
        let ps = &pred_slots[wi * k * d..(wi + 1) * k * d];
        let px = &pred_xy[wi * k * 2..(wi + 1) * k * 2];

        // Area-weighted foreground slot latent error: fg_w = (1 - area_k).clamp(0.15, 1.0).
        let tgt_m = &masks_all[tgt_t];
        let mut s_per: Vec<f32> = (0..k)
            .map(|si| {
                let m_off = si * PHYSICS_NUM_PATCHES;
                let area_k = tgt_m[m_off..m_off + PHYSICS_NUM_PATCHES]
                    .iter()
                    .sum::<f32>()
                    / PHYSICS_NUM_PATCHES as f32;
                let fg_w = (1.0 - area_k).clamp(0.15, 1.0);
                let mut sum = 0.0_f32;
                for c in 0..d {
                    sum += (ps[si * d + c] - tgt_s[si * d + c]).abs();
                }
                (sum / d as f32) * fg_w
            })
            .collect();
        s_per.sort_by(|a, b| b.total_cmp(a));
        slot_errs.push((s_per[0] + s_per[1]) * 0.5);

        // Camera-median-flow-subtracted foreground slot centroid jump.
        let mut dxs = Vec::with_capacity(k);
        let mut dys = Vec::with_capacity(k);
        for si in 0..k {
            dys.push(tgt_x[si * 2] - px[si * 2]);
            dxs.push(tgt_x[si * 2 + 1] - px[si * 2 + 1]);
        }
        let med_dy = vec_median(&dys);
        let med_dx = vec_median(&dxs);
        let max_jump = dys
            .iter()
            .zip(dxs.iter())
            .map(|(&dy, &dx)| ((dy - med_dy).powi(2) + (dx - med_dx).powi(2)).sqrt())
            .fold(0.0_f32, f32::max);
        xy_errs.push(max_jump);

        let (dr, dc) = shift_all[tgt_t];
        let tgt_p = &patches_all[tgt_t * stride..(tgt_t + 1) * stride];
        let last_p = &patches_all[last_t * stride..(last_t + 1) * stride];
        let prev_p = &patches_all[prev_t * stride..(prev_t + 1) * stride];
        let pp = &pred_patches[wi * stride..(wi + 1) * stride];

        // Estimate shift directly on (pp, tgt_p) to avoid double-shifting predictions that
        // already absorbed camera pan via cam_proj.
        let (p_dr, p_dc, _, _) = estimate_grid_shift_16x16(pp, tgt_p);
        let (p_top, p_med) = cam_registered_topk_l1(pp, tgt_p, p_dr, p_dc, top_k);
        patch_inv_errs.push(p_top / p_med.max(1e-5));

        let (c_top, _) = cam_registered_topk_l1(last_p, tgt_p, 0, 0, top_k);
        ctrl_copy_errs.push(c_top);

        let (cc_top, cc_med) = cam_registered_topk_l1(last_p, tgt_p, dr, dc, top_k);
        ctrl_cam_copy_errs.push(cc_top / cc_med.max(1e-5));

        for i in 0..stride {
            inertia_buf[i] = 2.0 * last_p[i] - prev_p[i];
        }
        let (in_top, _) = cam_registered_topk_l1(&inertia_buf, tgt_p, 0, 0, top_k);
        ctrl_inertia_errs.push(in_top);
    }

    let slot_med = vec_median(&slot_errs);
    let slot_norm: Vec<f32> = slot_errs.iter().map(|&v| v / slot_med).collect();
    let s_max = slice_max(&slot_norm);
    let s_sm3 = smooth3_max(&slot_norm);
    let x_max = slice_max(&xy_errs);
    let p_max = slice_max(&patch_inv_errs);
    let p_sm3 = smooth3_max(&patch_inv_errs);
    let hybrid = (s_sm3 + p_sm3 + x_max) / 3.0;

    Ok([
        s_max,
        s_sm3,
        x_max,
        p_max,
        p_sm3,
        hybrid,
        slice_max(&ctrl_copy_errs),
        slice_max(&ctrl_cam_copy_errs),
        slice_max(&ctrl_inertia_errs),
    ])
}

// ---------------------------------------------------------------------------
// 5. Self-Supervised `CLEVRER` Training Loop
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub seed: u64,
    pub out_dir: PathBuf,
}

impl Default for PhysicsTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 14,
            batch_size: 8,
            lr: 6e-4,
            seed: 133,
            out_dir: PathBuf::from(PHYSICS_STAGING_DIR),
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

fn build_batch_tensors(
    shards: &[PhysicsClipShard],
    indices: &[usize],
    apply_occ: bool,
    rng: &mut u64,
    device: &Device,
) -> (Vec<Tensor<3>>, Tensor<3>) {
    let b = indices.len();
    let t_frames = PHYSICS_CLIP_FRAMES;
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let mut per_frame = vec![vec![0.0_f32; b * stride]; t_frames];
    let mut cam_flat = vec![0.0_f32; b * t_frames * PHYSICS_CAM_DIM];
    let mut tmp_prev = vec![0.0_f32; stride];
    let mut tmp_cur = vec![0.0_f32; stride];

    for (bi, &idx) in indices.iter().enumerate() {
        let sh = &shards[idx];
        for (t, pf_slot) in per_frame.iter_mut().enumerate().take(t_frames) {
            sh.frame_f32_into(t, &mut tmp_cur);
            if t > 0 {
                let (dr, dc, me, ze) = estimate_grid_shift_16x16(&tmp_prev, &tmp_cur);
                let c6 = cam_vec6(dr, dc, me, ze);
                let coff = (bi * t_frames + t) * PHYSICS_CAM_DIM;
                cam_flat[coff..coff + PHYSICS_CAM_DIM].copy_from_slice(&c6);
            }
            let boff = bi * stride;
            pf_slot[boff..boff + stride].copy_from_slice(&tmp_cur);
            std::mem::swap(&mut tmp_prev, &mut tmp_cur);
        }
    }

    // Optional 4-column vertical occlusion strip masking on frames W-3..W-1 during training.
    let mut frame_tensors = Vec::with_capacity(t_frames);
    let occ_col = (next_u64(rng) as usize) % (PHYSICS_GRID_W - 4);
    for (t, mut buf) in per_frame.into_iter().enumerate() {
        if apply_occ && (PHYSICS_WINDOW_FRAMES - 3..PHYSICS_WINDOW_FRAMES).contains(&t) {
            for bi in 0..b {
                let boff = bi * stride;
                for r in 0..PHYSICS_GRID_H {
                    for c in occ_col..(occ_col + 4) {
                        let poff = boff + (r * PHYSICS_GRID_W + c) * PHYSICS_PATCH_DIM;
                        for ch in 0..PHYSICS_PATCH_DIM {
                            buf[poff + ch] = 0.0;
                        }
                    }
                }
            }
        }
        frame_tensors.push(Tensor::<3>::from_data(
            TensorData::new(buf, [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            device,
        ));
    }
    let cam_t = Tensor::<3>::from_data(
        TensorData::new(cam_flat, [b, t_frames, PHYSICS_CAM_DIM]),
        device,
    );
    (frame_tensors, cam_t)
}

fn eval_val_metrics(
    model: &SlotPhysicsWorldModel,
    val_shards: &[PhysicsClipShard],
    device: &Device,
) -> Result<(f32, f32, f32, f32, f32), WorkspaceError> {
    if val_shards.is_empty() {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0));
    }
    let mut rng = 999u64;
    let mut cos_sum = 0.0_f32;
    let mut pred_l1_sum = 0.0_f32;
    let mut copy_l1_sum = 0.0_f32;
    let mut active_sum = 0.0_f32;
    let mut cf_ok = 0usize;
    let mut n_clips = 0usize;

    for chunk_start in (0..val_shards.len()).step_by(8) {
        let end = (chunk_start + 8).min(val_shards.len());
        let idxs: Vec<usize> = (chunk_start..end).collect();
        let b = idxs.len();
        let (frames, cam_t) = build_batch_tensors(val_shards, &idxs, false, &mut rng, device);
        let mut prev_s: Option<Tensor<3>> = None;
        let mut slot_seq = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
        let mut xy_seq = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
        let mut mask_last_sum = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, PHYSICS_NUM_PATCHES], device);
        let mut recon_cos_batch = 0.0_f32;

        for (t, frame_t) in frames.iter().enumerate().take(PHYSICS_WINDOW_FRAMES) {
            let (s, xy, m) = model.encoder.bind_frame_slots(frame_t.clone(), prev_s);
            prev_s = Some(s.clone());
            if t == PHYSICS_WINDOW_FRAMES - 1 {
                let rec = model.encoder.decode_patches(s.clone());
                let dot = (rec.clone() * frame_t.clone()).sum_dim(2);
                let nr = rec.powf_scalar(2.0).sum_dim(2).sqrt() + 1e-6;
                let nt = frame_t.clone().powf_scalar(2.0).sum_dim(2).sqrt() + 1e-6;
                recon_cos_batch = (dot / (nr * nt))
                    .mean()
                    .into_scalar::<f32>();
                mask_last_sum = m;
            }
            slot_seq.push(s.reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
            xy_seq.push(xy.reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
        }
        let sw = Tensor::cat(slot_seq, 1);
        let xw = Tensor::cat(xy_seq, 1);
        let cw = cam_t.slice([0..b, 0..PHYSICS_WINDOW_FRAMES, 0..PHYSICS_CAM_DIM]);
        let last = frames[PHYSICS_WINDOW_FRAMES - 1].clone();
        let (_ps, _px, pp) = model.predict_next_from_window(sw, xw, cw, last.clone());
        let tgt = frames[PHYSICS_WINDOW_FRAMES].clone();
        let early = frames[0].clone();
        let pred_l1 = (pp.clone() - tgt.clone()).abs().mean().into_scalar::<f32>();
        let copy_l1 = (last - tgt.clone()).abs().mean().into_scalar::<f32>();

        // Same-scene temporal violation check: true future frames[W] vs earlier frame frames[0].
        let pp_v = pp
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let tg_v = tgt
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let er_v = early
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        for i in 0..b {
            let mut e_pos = 0.0_f32;
            let mut e_neg = 0.0_f32;
            for c in (0..stride).step_by(8) {
                let pv = pp_v[i * stride + c];
                e_pos += (pv - tg_v[i * stride + c]).abs();
                e_neg += (pv - er_v[i * stride + c]).abs();
            }
            if e_neg > e_pos {
                cf_ok += 1;
            }
        }

        let mass_v = mask_last_sum
            .mean_dim(2)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let mut active_cnt = 0usize;
        for bi in 0..b {
            let thresh = 0.5 / PHYSICS_NUM_SLOTS as f32;
            active_cnt += (0..PHYSICS_NUM_SLOTS)
                .filter(|&k| mass_v[bi * PHYSICS_NUM_SLOTS + k] >= thresh)
                .count();
        }

        cos_sum += recon_cos_batch * b as f32;
        pred_l1_sum += pred_l1 * b as f32;
        copy_l1_sum += copy_l1 * b as f32;
        active_sum += active_cnt as f32;
        n_clips += b;
    }

    let nf = n_clips.max(1) as f32;
    Ok((
        cos_sum / nf,
        pred_l1_sum / nf,
        copy_l1_sum / nf,
        active_sum / nf,
        cf_ok as f32 / nf,
    ))
}

pub fn train_slot_physics_world_model<F>(
    train_shards: &[PhysicsClipShard],
    val_shards: &[PhysicsClipShard],
    cfg: &PhysicsTrainConfig,
    device: &Device,
    mut on_epoch: F,
) -> Result<(SlotPhysicsWorldModel, Vec<PhysicsEpochReport>), WorkspaceError>
where
    F: FnMut(&PhysicsEpochReport),
{
    if train_shards.len() < 2 {
        return Err(WorkspaceError::InvalidConfig(
            "need at least 2 training shards".to_string(),
        ));
    }
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let mut model = SlotPhysicsWorldModel::new(&train_dev).train();
    let mut opt = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut rng = cfg.seed.max(1);
    let bs = cfg.batch_size.clamp(1, train_shards.len());
    let mut reports = Vec::with_capacity(cfg.epochs);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_ckpt_path = cfg.out_dir.join(PHYSICS_CKPT_NAME);
    let _ = &mut best_ckpt_path;

    for ep in 0..cfg.epochs {
        let t0 = Instant::now();
        let prog = ep as f32 / (cfg.epochs.saturating_sub(1)).max(1) as f32;
        let cos_lr = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let lr = cfg.lr * (0.1 + 0.9 * cos_lr as f64);

        let mut order: Vec<usize> = (0..train_shards.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut loss_sum = 0.0_f32;
        let mut steps = 0usize;
        for chunk in order.chunks(bs) {
            let b = chunk.len();
            let apply_occ = (next_u64(&mut rng) % 10) < 4; // 40% occlusion persistence drills
            let (frames_in, cam_t) = build_batch_tensors(train_shards, chunk, apply_occ, &mut rng, &train_dev);
            let (frames_tgt, _) = if apply_occ {
                build_batch_tensors(train_shards, chunk, false, &mut rng, &train_dev)
            } else {
                (frames_in.clone(), cam_t.clone())
            };

            let mut prev_s: Option<Tensor<3>> = None;
            let mut slots_w = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
            let mut xys_w = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
            let mut l_dino = Tensor::<1>::zeros([1], &train_dev);

            for t in 0..PHYSICS_WINDOW_FRAMES {
                let (s, xy, m) = model.encoder.bind_frame_slots(frames_in[t].clone(), prev_s);
                prev_s = Some(s.clone());
                if t == PHYSICS_WINDOW_FRAMES - 1 || t == 0 {
                    let rec = model.encoder.decode_patches(s.clone());
                    let l1 = (rec.clone() - frames_tgt[t].clone()).abs().mean();
                    let dot = (rec.clone() * frames_tgt[t].clone()).sum_dim(2);
                    let nr = rec.powf_scalar(2.0).sum_dim(2).sqrt() + 1e-6;
                    let nt = frames_tgt[t].clone().powf_scalar(2.0).sum_dim(2).sqrt() + 1e-6;
                    let l_cos = (dot / (nr * nt)).mean().neg() + 1.0;
                    // Slot-mask diversity penalty (encourages uniform active utilization across K slots).
                    let slot_mass = m.mean_dim(2).reshape([b, PHYSICS_NUM_SLOTS]); // [B, K]
                    let target_m = 1.0 / PHYSICS_NUM_SLOTS as f32;
                    let l_div = (slot_mass - target_m).powf_scalar(2.0).mean() * 4.0;
                    l_dino = l_dino + (l1 + l_cos * 0.5 + l_div).reshape([1]);
                }
                slots_w.push(s.reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                xys_w.push(xy.reshape([b, 1, PHYSICS_NUM_SLOTS, 2]));
            }
            let l_dino = l_dino * 0.5;

            // Detached target slots/centroids at t = W and t = W+1.
            let (tgt_s1, tgt_xy1, _) = model
                .encoder
                .bind_frame_slots(frames_tgt[PHYSICS_WINDOW_FRAMES].clone(), prev_s.clone().map(|x| x.detach()));
            let tgt_s1 = tgt_s1.detach();
            let tgt_xy1 = tgt_xy1.detach();
            let (tgt_s2, tgt_xy2, _) = model.encoder.bind_frame_slots(
                frames_tgt[PHYSICS_WINDOW_FRAMES + 1].clone(),
                Some(tgt_s1.clone()),
            );
            let tgt_s2 = tgt_s2.detach();
            let tgt_xy2 = tgt_xy2.detach();

            let sw1 = Tensor::cat(slots_w, 1);
            let xw1 = Tensor::cat(xys_w, 1);
            let cw1 = cam_t.clone().slice([0..b, 0..PHYSICS_WINDOW_FRAMES, 0..PHYSICS_CAM_DIM]);
            let (ps1, px1, pp1) = model.predict_next_from_window(
                sw1.clone(),
                xw1.clone(),
                cw1,
                frames_in[PHYSICS_WINDOW_FRAMES - 1].clone(),
            );

            let l_slot1 = (ps1.clone() - tgt_s1).abs().mean()
                + (px1.clone() - tgt_xy1).abs().mean() * 0.5;
            let l_patch1 = (pp1.clone() - frames_tgt[PHYSICS_WINDOW_FRAMES].clone()).abs().mean();

            // 2-step autoregressive rollout loss.
            let sw2 = Tensor::cat(
                vec![
                    sw1.slice([0..b, 1..PHYSICS_WINDOW_FRAMES, 0..PHYSICS_NUM_SLOTS, 0..PHYSICS_SLOT_DIM]),
                    ps1.reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]),
                ],
                1,
            );
            let xw2 = Tensor::cat(
                vec![
                    xw1.slice([0..b, 1..PHYSICS_WINDOW_FRAMES, 0..PHYSICS_NUM_SLOTS, 0..2]),
                    px1.reshape([b, 1, PHYSICS_NUM_SLOTS, 2]),
                ],
                1,
            );
            let cw2 = cam_t.slice([0..b, 1..(PHYSICS_WINDOW_FRAMES + 1), 0..PHYSICS_CAM_DIM]);
            let (ps2, px2, pp2) = model.predict_next_from_window(sw2, xw2, cw2, pp1);
            let l_slot2 = (ps2 - tgt_s2).abs().mean() + (px2 - tgt_xy2).abs().mean() * 0.5;
            let l_patch2 = (pp2 - frames_tgt[PHYSICS_WINDOW_FRAMES + 1].clone()).abs().mean();

            let loss = l_dino
                + (l_slot1 + l_slot2 * 0.5) * 1.5
                + (l_patch1 + l_patch2 * 0.5) * (if apply_occ { 1.5 } else { 1.0 });

            let l_val = loss.clone().into_scalar::<f32>();
            if l_val.is_finite() {
                let grads = loss.backward();
                let grads = GradientsParams::from_grads(grads, &model);
                model = opt.step(lr, model, grads);
                loss_sum += l_val;
                steps += 1;
            }
        }

        let valid_model = model.clone().valid().to_device(&infer_dev);
        let (val_cos, val_pred, val_copy, val_active, val_cf) =
            eval_val_metrics(&valid_model, val_shards, &infer_dev)?;
        let score = (val_copy - val_pred) * 10.0 + val_cos * 0.5 + val_cf * 0.5;
        if score > best_score {
            best_score = score;
            valid_model.save_checkpoint(&best_ckpt_path)?;
        }

        let rep = PhysicsEpochReport {
            epoch: ep + 1,
            train_loss: loss_sum / steps.max(1) as f32,
            val_slot_recon_cos: val_cos,
            val_patch_pred_l1: val_pred,
            val_copy_last_l1: val_copy,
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
    Ok((final_model, reports))
}

// ---------------------------------------------------------------------------
// 6. Unit Tests (`M133-1`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m133_1_slot_physics_forward_backward_finite_and_bpk_roundtrip() {
        let dev = Device::flex();
        let train_dev = dev.clone().autodiff();
        let model = SlotPhysicsWorldModel::new(&train_dev);
        let b = 2usize;
        let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let p_data: Vec<f32> = (0..b * stride).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let pt = Tensor::<3>::from_data(
            TensorData::new(p_data, [b, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            &train_dev,
        );
        let (slots, xy, masks) = model.encoder.bind_frame_slots(pt.clone(), None);
        assert_eq!(slots.dims(), [b, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]);
        assert_eq!(xy.dims(), [b, PHYSICS_NUM_SLOTS, 2]);
        let mask_sum = masks
            .sum_dim(1)
            .mean()
            .into_scalar::<f32>();
        assert!((mask_sum - 1.0).abs() < 1e-3, "slot masks must sum to 1, got {mask_sum}");

        let rec = model.encoder.decode_patches(slots.clone());
        let loss = (rec - pt).abs().mean();
        let lv = loss.clone().into_scalar::<f32>();
        assert!(lv.is_finite());
        let grads = loss.backward();
        let _ = GradientsParams::from_grads(grads, &model);

        let valid = model.valid().to_device(&dev);
        let tmp = std::env::temp_dir().join(format!("m133_test_{}.bpk", std::process::id()));
        valid.save_checkpoint(&tmp).expect("save bpk");
        let reloaded = SlotPhysicsWorldModel::new(&dev)
            .load_checkpoint(&tmp)
            .expect("load bpk");
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("meta.json"));
        assert_eq!(valid.param_count(), reloaded.param_count());
    }

    #[test]
    fn m133_1_camera_shift_registration_cancels_pan_and_preserves_local_anomaly() {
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
        let (dr, dc, min_e, zero_e) = estimate_grid_shift_16x16(&prev, &cur);
        assert_eq!((dr, dc), (1, 1), "must recover exact (1, 1) pan");
        assert!(min_e < 1e-4 && zero_e > 0.05);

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
        let (e_ok, _) = cam_registered_topk_l1(&prev, &cur, dr, dc, 4);
        let (e_bad, _) = cam_registered_topk_l1(&prev, &cur_anom, dr, dc, 4);
        assert!(e_ok < 1e-4);
        assert!(e_bad > 1.0, "anomaly must remain sharply detectable after cam reg");
    }
}
