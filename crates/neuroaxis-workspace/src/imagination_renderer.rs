//! Detached pixel-space Rectified-Flow `x`-prediction Imagination Renderer (`M66`, `D-004`, `D-062`).
//!
//! Strictly outside `JEPA-2`'s autodiff graph (frozen encoders run under `without_autodiff()`).
//! Grounded in:
//! - `R-009` (`D-JEPA`): swappable detached decoder recovering pixels from latent slots.
//! - `R-099` / `R-205` (Flow Matching / Rectified Flow): straight-line OT interpolation (`4–8` ODE steps).
//! - `R-157` (`JiT`): `x`-prediction target (`predict_x1`) for low-capacity stability.
//! - `R-206` (SD3): logit-normal timestep sampling concentrating training on mid-noise scales.
//! - `R-209` (`PixelFlow`): end-to-end VAE-free pixel-space flow matching.
//! - `R-208` (MeanFlow, counterpoint): noted as JVP-blocked in `burn`; not used here.
//! - `R-113` (`Orbia`): 3-axis revisit-persistence evaluation protocol.
//!
//! All rendered [`SensoryFrame`] outputs are tagged `is_imagination = true` (`M67`) so they can
//! never leak into `AssociativeMemory`, Hebbian synapses, Hopfield episodes, or Sleep replay.

use std::f32::consts::PI;
use std::path::Path;

use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, Linear, LinearConfig, PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    DecoderChannelKind, DecoderId, ModalityId, RoutedOutputPacket, SensoryFrame,
    cosine_similarity, l2_normalize,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::neural_encoders::VISION_INPUT_SIZE;
use crate::output_pipeline::RoutedDecoder;

/// Spatial map channels exposed by `NeuralVisionEncoder::forward_with_spatial_map` (`[B, 320, 8, 8]`).
pub const IMAGINATION_SPATIAL_CHANNELS: usize = 320;
/// Spatial map resolution (`8x8`) exposed by `NeuralVisionEncoder::forward_with_spatial_map`.
pub const IMAGINATION_SPATIAL_SIZE: usize = 8;
/// Default number of straight-line Rectified-Flow Euler ODE steps (`R-205`).
pub const DEFAULT_FLOW_STEPS: usize = 8;

/// Number of motion-regime LoRA experts (`M94`: static, smooth motion, fast/contact motion).
pub const MOTION_LORA_EXPERTS: usize = 3;
/// Low-rank bottleneck dimension for each motion-regime LoRA adapter (`M94`).
pub const MOTION_LORA_RANK: usize = 16;
/// Hard serialized checkpoint budget for `MotionRegimeLoraBank` (`1 MiB`).
pub const MOTION_LORA_MAX_BYTES: usize = 1_048_576;
/// Default AR(1) correlation factor for rollout initial noise (`M94`).
pub const DEFAULT_ROLLOUT_NOISE_RHO: f32 = 0.90;
/// Pixel L1 motion threshold separating dynamic vs static regions (`M94`).
pub const DYNAMIC_MASK_THRESHOLD: f32 = 0.04;
/// Default checkpoint basename for the motion-regime LoRA bank (`M94`).
pub const MOTION_LORA_CKPT_BASENAME: &str = "imagination_motion_lora";

/// Conditioning arm for `M66` controlled A/B comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImaginationCondArm {
    /// Arm A: Plane-1 `512d` latent vector only.
    Plane1Only,
    /// Arm B: Plane-1 `512d` + read-only Plane-2 `[320, 8, 8]` spatial tap fused at the `8x8` bottleneck.
    Plane1PlusSpatialTap,
}

impl ImaginationCondArm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plane1Only => "arm_a_plane1_only",
            Self::Plane1PlusSpatialTap => "arm_b_plane1_plus_spatial_tap",
        }
    }

    pub fn checkpoint_filename(self, dim: usize) -> String {
        match self {
            Self::Plane1Only => format!("imagination_arm_a_{dim}d.bpk"),
            Self::Plane1PlusSpatialTap => format!("imagination_arm_b_{dim}d.bpk"),
        }
    }
}

/// Metrics for one renderer arm on one benchmark split (`M66` Step 0 + A/B gate).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M66BenchArmReport {
    pub arm_name: String,
    pub samples: usize,
    /// Cycle cosine: `cos(VisionEncoder(render(z)), z)`.
    pub cycle_cos: f32,
    /// Peak signal-to-noise ratio (dB) on `[0, 1]` CHW RGB.
    pub psnr_db: f32,
    /// Mean luminance-contrast-structure similarity index on `[0, 1]` CHW RGB.
    pub ssim: f32,
    /// Orbia-style revisit consistency cosine across repeated renders of the same pose/scene (`R-113`).
    pub orbia_revisit_cos: f32,
    /// Mean rendering latency per frame (milliseconds).
    pub ms_per_frame: f32,
    /// Trainable parameter count (`0` for trivial baselines).
    pub param_count: usize,
}

/// Full `M66` benchmark report comparing trivial baselines and trained arms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M66BenchReport {
    pub vision_encoder_note: String,
    pub frozen_hashes_unchanged: bool,
    pub coco_val: Vec<M66BenchArmReport>,
    pub simworld2d: Vec<M66BenchArmReport>,
}

/// Metrics for one renderer arm on one benchmark split (`M92` Plane-3 reference bypass sweep).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M92BenchArmReport {
    pub arm_name: String,
    pub samples: usize,
    // Matched reference (`ref = target`, input-preservation axis)
    pub matched_cycle_cos: f32,
    pub matched_psnr_db: f32,
    pub matched_ssim: f32,
    pub matched_orbia_revisit_cos: f32,
    // Dropped reference (`ref = None`, pure Plane-1 + Plane-2 imagination axis)
    pub dropped_cycle_cos: f32,
    pub dropped_psnr_db: f32,
    pub dropped_ssim: f32,
    pub dropped_orbia_revisit_cos: f32,
    // Mismatched reference (`ref = other`, anti-shortcut probe)
    pub mismatch_target_cycle_cos: f32,
    pub mismatch_ref_cycle_cos: f32,
    pub mismatch_target_psnr_db: f32,
    pub mismatch_ref_psnr_db: f32,
    pub ref_copy_rate: f32,
    pub anti_shortcut_pass: bool,
    // Runtime & parameter footprint
    pub ms_per_frame_matched: f32,
    pub ms_per_frame_dropped: f32,
    pub param_count: usize,
    pub ref_encoder_params: usize,
}

/// Full `M92` benchmark report comparing Step-0 Arm B and reference-guided sweep arms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M92BenchReport {
    pub vision_encoder_note: String,
    pub frozen_hashes_unchanged: bool,
    pub coco_val: Vec<M92BenchArmReport>,
    pub simworld2d: Vec<M92BenchArmReport>,
}

/// Dynamic-vs-static region metrics for a single rollout transition (`M94`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DynamicStaticMetrics {
    pub dynamic_psnr_db: f32,
    pub static_psnr_db: f32,
    pub static_flicker_l1: f32,
    pub dynamic_motion_err: f32,
    pub dynamic_pixel_frac: f32,
}

/// Computes dynamic-vs-static region fidelity, static background flicker, and motion error
/// between consecutive ground-truth and predicted `[0, 1]` CHW RGB frames (`M94`).
pub fn compute_dynamic_static_metrics(
    prev_gt: &[f32],
    curr_gt: &[f32],
    prev_pred: &[f32],
    curr_pred: &[f32],
    threshold: f32,
) -> DynamicStaticMetrics {
    let n = prev_gt
        .len()
        .min(curr_gt.len())
        .min(prev_pred.len())
        .min(curr_pred.len());
    let area = n / 3;
    if area == 0 {
        return DynamicStaticMetrics::default();
    }
    let mut dyn_sq = 0.0_f64;
    let mut dyn_cnt = 0usize;
    let mut dyn_motion_err = 0.0_f64;
    let mut stat_sq = 0.0_f64;
    let mut stat_cnt = 0usize;
    let mut stat_flicker = 0.0_f64;
    let mut dyn_pixels = 0usize;

    for p in 0..area {
        let mut gt_delta_l1 = 0.0_f32;
        for c in 0..3 {
            let idx = c * area + p;
            gt_delta_l1 += (curr_gt[idx].clamp(0.0, 1.0) - prev_gt[idx].clamp(0.0, 1.0)).abs();
        }
        gt_delta_l1 /= 3.0;
        let is_dyn = gt_delta_l1 > threshold;
        if is_dyn {
            dyn_pixels += 1;
        }
        for c in 0..3 {
            let idx = c * area + p;
            let pg = prev_gt[idx].clamp(0.0, 1.0) as f64;
            let cg = curr_gt[idx].clamp(0.0, 1.0) as f64;
            let pp = prev_pred[idx].clamp(0.0, 1.0) as f64;
            let cp = curr_pred[idx].clamp(0.0, 1.0) as f64;
            let err = cp - cg;
            if is_dyn {
                dyn_sq += err * err;
                dyn_motion_err += ((cp - pp) - (cg - pg)).abs();
                dyn_cnt += 1;
            } else {
                stat_sq += err * err;
                stat_flicker += (cp - pp).abs();
                stat_cnt += 1;
            }
        }
    }

    let mse_to_psnr = |sq: f64, cnt: usize| -> f32 {
        if cnt == 0 {
            return 0.0;
        }
        let mse = sq / (cnt as f64);
        if mse <= 1e-10 {
            99.0
        } else {
            (-10.0 * mse.log10()) as f32
        }
    };

    DynamicStaticMetrics {
        dynamic_psnr_db: mse_to_psnr(dyn_sq, dyn_cnt),
        static_psnr_db: mse_to_psnr(stat_sq, stat_cnt),
        static_flicker_l1: if stat_cnt > 0 {
            (stat_flicker / (stat_cnt as f64)) as f32
        } else {
            0.0
        },
        dynamic_motion_err: if dyn_cnt > 0 {
            (dyn_motion_err / (dyn_cnt as f64)) as f32
        } else {
            0.0
        },
        dynamic_pixel_frac: (dyn_pixels as f32) / (area as f32),
    }
}

/// Metrics for one rollout arm on one held-out benchmark suite (`M94`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M94BenchArmReport {
    pub arm_name: String,
    pub episodes: usize,
    pub transitions: usize,
    pub rollout_cycle_cos: f32,
    pub rollout_psnr_db: f32,
    pub rollout_ssim: f32,
    pub dynamic_psnr_db: f32,
    pub static_psnr_db: f32,
    pub static_flicker_l1: f32,
    pub dynamic_motion_err: f32,
    pub ms_per_frame: f32,
    pub lora_bytes: usize,
    pub stasis_regime_flicker_l1: f32,
    pub dynamic_regime_flicker_l1: f32,
}

/// Full `M94` benchmark report comparing rollout baselines and motion-regime LoRA.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M94BenchReport {
    pub vision_encoder_note: String,
    pub frozen_hashes_unchanged: bool,
    pub noise_rho: f32,
    pub rollout_horizon: usize,
    pub lora_bytes: usize,
    pub simworld2d_detour: Vec<M94BenchArmReport>,
    pub pushblock_heldout: Vec<M94BenchArmReport>,
}

// ---------------------------------------------------------------------------
// M92: Plane-3 Detached Visual Detail Bank (RAM-only, bounded, TTL, M67-safe)
// ---------------------------------------------------------------------------

/// Default maximum frames held in [`VisualDetailBank`].
pub const DEFAULT_VISUAL_DETAIL_CAPACITY: usize = 64;
/// Default TTL (in epochs) for entries in [`VisualDetailBank`].
pub const DEFAULT_VISUAL_DETAIL_TTL_EPOCHS: u64 = 256;
/// Default cosine threshold above which a new entry is considered redundant.
pub const DEFAULT_VISUAL_DETAIL_MIN_NOVELTY_COS: f32 = 0.985;

/// One detached, RAM-only visual reference entry (`M92`).
#[derive(Debug, Clone)]
pub struct VisualDetailEntry {
    pub semantic_key: Vec<f32>,
    pub rgb_chw: Vec<f32>,
    pub created_epoch: u64,
    pub last_accessed_epoch: u64,
    pub ttl_epochs: u64,
    pub source_tag: String,
}

/// Telemetry-only summary statistics for [`VisualDetailBank`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VisualDetailBankStats {
    pub len: usize,
    pub capacity: usize,
    pub stored_total: u64,
    pub recalled_total: u64,
    pub evictions: u64,
    pub expired_pruned: u64,
    pub rejected_redundant: u64,
    pub rejected_imagination: u64,
}

/// Bounded, TTL'd, RAM-only Plane-3 visual reference bank (`M92`, mirrors `TextDetailBank` /
/// `AcousticDetailBank`). Never persisted into `AssociativeMemory`, `memory.cbor`, or Sleep replay.
/// Rejects `is_imagination == true` frames unconditionally per `M67`.
#[derive(Debug, Clone)]
pub struct VisualDetailBank {
    capacity: usize,
    default_ttl_epochs: u64,
    min_novelty_cos: f32,
    entries: Vec<VisualDetailEntry>,
    stored_total: u64,
    recalled_total: u64,
    evictions: u64,
    expired_pruned: u64,
    rejected_redundant: u64,
    rejected_imagination: u64,
}

impl VisualDetailBank {
    pub fn new(capacity: usize, default_ttl_epochs: u64) -> Self {
        Self {
            capacity: capacity.max(1),
            default_ttl_epochs: default_ttl_epochs.max(1),
            min_novelty_cos: DEFAULT_VISUAL_DETAIL_MIN_NOVELTY_COS,
            entries: Vec::new(),
            stored_total: 0,
            recalled_total: 0,
            evictions: 0,
            expired_pruned: 0,
            rejected_redundant: 0,
            rejected_imagination: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn stats(&self) -> VisualDetailBankStats {
        VisualDetailBankStats {
            len: self.entries.len(),
            capacity: self.capacity,
            stored_total: self.stored_total,
            recalled_total: self.recalled_total,
            evictions: self.evictions,
            expired_pruned: self.expired_pruned,
            rejected_redundant: self.rejected_redundant,
            rejected_imagination: self.rejected_imagination,
        }
    }

    /// Removes entries whose age meets or exceeds `ttl_epochs`. Returns number removed.
    pub fn prune_expired(&mut self, current_epoch: u64) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|e| current_epoch.saturating_sub(e.created_epoch) < e.ttl_epochs);
        let removed = before.saturating_sub(self.entries.len());
        self.expired_pruned += removed as u64;
        removed
    }

    /// Stores a real perceptual frame reference. Returns `false` if rejected (imagined frame per
    /// `M67`, empty payload, or redundant duplicate above `min_novelty_cos`).
    pub fn store(
        &mut self,
        semantic_key: Vec<f32>,
        rgb_chw: Vec<f32>,
        epoch: u64,
        is_imagination: bool,
        source_tag: impl Into<String>,
    ) -> bool {
        if is_imagination {
            self.rejected_imagination += 1;
            return false;
        }
        if semantic_key.is_empty() || rgb_chw.is_empty() {
            return false;
        }
        self.prune_expired(epoch);
        let key_norm = l2_normalize(&semantic_key);
        if self
            .entries
            .iter()
            .any(|e| cosine_similarity(&e.semantic_key, &key_norm) > self.min_novelty_cos)
        {
            self.rejected_redundant += 1;
            return false;
        }
        if self.entries.len() >= self.capacity {
            if let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.last_accessed_epoch, e.created_epoch))
            {
                self.entries.remove(lru_idx);
                self.evictions += 1;
            }
        }
        self.entries.push(VisualDetailEntry {
            semantic_key: key_norm,
            rgb_chw,
            created_epoch: epoch,
            last_accessed_epoch: epoch,
            ttl_epochs: self.default_ttl_epochs,
            source_tag: source_tag.into(),
        });
        self.stored_total += 1;
        true
    }

    /// Recalls the best non-expired reference frame with cosine similarity `>= min_cos`.
    pub fn recall_best(
        &mut self,
        query_key: &[f32],
        current_epoch: u64,
        min_cos: f32,
    ) -> Option<(&[f32], f32)> {
        self.prune_expired(current_epoch);
        if query_key.is_empty() || self.entries.is_empty() {
            return None;
        }
        let q = l2_normalize(query_key);
        let mut best_idx = None;
        let mut best_cos = min_cos;
        for (idx, entry) in self.entries.iter().enumerate() {
            let sim = cosine_similarity(&entry.semantic_key, &q);
            if sim >= best_cos {
                best_cos = sim;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx?;
        self.entries[idx].last_accessed_epoch = current_epoch;
        self.recalled_total += 1;
        Some((self.entries[idx].rgb_chw.as_slice(), best_cos))
    }
}

impl Default for VisualDetailBank {
    fn default() -> Self {
        Self::new(DEFAULT_VISUAL_DETAIL_CAPACITY, DEFAULT_VISUAL_DETAIL_TTL_EPOCHS)
    }
}

/// Computes PSNR (dB) between two `[0, 1]` CHW RGB images of equal length.
pub fn compute_psnr_db(a_chw: &[f32], b_chw: &[f32]) -> f32 {
    let n = a_chw.len().min(b_chw.len());
    if n == 0 {
        return 0.0;
    }
    let mse: f64 = a_chw[..n]
        .iter()
        .zip(b_chw[..n].iter())
        .map(|(&x, &y)| {
            let d = (x.clamp(0.0, 1.0) - y.clamp(0.0, 1.0)) as f64;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    if mse <= 1e-10 {
        return 99.0;
    }
    (-10.0 * mse.log10()) as f32
}

/// Computes global-patch-averaged SSIM across RGB channels for `[0, 1]` CHW images (`3 x H x W`).
/// Uses `8x8` non-overlapping spatial blocks (fast, deterministic, pure Rust).
pub fn compute_ssim(a_chw: &[f32], b_chw: &[f32], h: usize, w: usize) -> f32 {
    let plane = h.saturating_mul(w);
    if plane == 0 || a_chw.len() < 3 * plane || b_chw.len() < 3 * plane {
        return 0.0;
    }
    let c1 = (0.01_f64).powi(2);
    let c2 = (0.03_f64).powi(2);
    let block = 8usize.min(h).min(w).max(1);
    let mut sum = 0.0_f64;
    let mut count = 0usize;

    for ch in 0..3usize {
        let base = ch * plane;
        let mut y = 0usize;
        while y + block <= h {
            let mut x = 0usize;
            while x + block <= w {
                let mut mx = 0.0_f64;
                let mut my = 0.0_f64;
                let n = (block * block) as f64;
                for dy in 0..block {
                    let row = base + (y + dy) * w + x;
                    for dx in 0..block {
                        mx += a_chw[row + dx].clamp(0.0, 1.0) as f64;
                        my += b_chw[row + dx].clamp(0.0, 1.0) as f64;
                    }
                }
                mx /= n;
                my /= n;
                let mut vx = 0.0_f64;
                let mut vy = 0.0_f64;
                let mut cov = 0.0_f64;
                for dy in 0..block {
                    let row = base + (y + dy) * w + x;
                    for dx in 0..block {
                        let dx_v = a_chw[row + dx].clamp(0.0, 1.0) as f64 - mx;
                        let dy_v = b_chw[row + dx].clamp(0.0, 1.0) as f64 - my;
                        vx += dx_v * dx_v;
                        vy += dy_v * dy_v;
                        cov += dx_v * dy_v;
                    }
                }
                vx /= n;
                vy /= n;
                cov /= n;
                let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
                let den = (mx * mx + my * my + c1) * (vx + vy + c2);
                if den > 0.0 {
                    sum += num / den;
                    count += 1;
                }
                x += block;
            }
            y += block;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / (count as f64)) as f32
    }
}

/// Trivial baseline renderer #1: always emits the pixelwise mean image of the reference bank.
#[derive(Debug, Clone)]
pub struct TrivialMeanRenderer {
    pub mean_chw: Vec<f32>,
}

impl TrivialMeanRenderer {
    pub fn fit(frames_chw: &[Vec<f32>]) -> Self {
        let len = frames_chw.first().map(|v| v.len()).unwrap_or(0);
        if frames_chw.is_empty() || len == 0 {
            return Self {
                mean_chw: vec![0.5; 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE],
            };
        }
        let mut acc = vec![0.0_f64; len];
        for f in frames_chw {
            for (dst, &v) in acc.iter_mut().zip(f.iter()) {
                *dst += v.clamp(0.0, 1.0) as f64;
            }
        }
        let inv = 1.0 / (frames_chw.len() as f64);
        Self {
            mean_chw: acc.into_iter().map(|v| (v * inv) as f32).collect(),
        }
    }

    pub fn render(&self) -> &[f32] {
        &self.mean_chw
    }
}

/// Trivial baseline renderer #2: retrieves the nearest reference frame by `VisionEncoder` cosine.
#[derive(Debug, Clone)]
pub struct TrivialNearestNeighborRenderer {
    embs: Vec<Vec<f32>>,
    frames_chw: Vec<Vec<f32>>,
}

impl TrivialNearestNeighborRenderer {
    pub fn new(embs: Vec<Vec<f32>>, frames_chw: Vec<Vec<f32>>) -> Self {
        Self { embs, frames_chw }
    }

    /// Retrieves the closest frame in the bank, optionally excluding `exclude_idx` (leave-one-out).
    pub fn render(&self, query_z: &[f32], exclude_idx: Option<usize>) -> &[f32] {
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, emb) in self.embs.iter().enumerate() {
            if exclude_idx == Some(i) {
                continue;
            }
            let s = cosine_similarity(query_z, emb);
            if s > best_sim {
                best_sim = s;
                best_idx = i;
            }
        }
        &self.frames_chw[best_idx]
    }
}

/// Nearest-neighbor 2× spatial upsampling in pure Burn ops (portable across Vulkan/ROCm/Metal/flex).
fn upsample2x_nearest(x: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h, 1, w, 1])
        .repeat_dim(3, 2)
        .repeat_dim(5, 2)
        .reshape([b, c, h * 2, w * 2])
}

/// Sinusoidal timestep embedding `[B] -> [B, out_dim]` computed purely on GPU (no host sync).
fn sinusoidal_time_emb(t: &Tensor<1>, out_dim: usize, device: &Device) -> Tensor<2> {
    let [b] = t.dims();
    let half = (out_dim / 2).max(1);
    let cos_dim = out_dim - half;
    let freqs_sin: Vec<f32> = (0..half)
        .map(|i| (-(i as f32) * (10_000.0_f32.ln()) / (half as f32)).exp() * 2.0 * PI)
        .collect();
    let f_sin = Tensor::<2>::from_data(TensorData::new(freqs_sin, [1, half]), device);
    let ang_sin = t.clone().reshape([b, 1]) * f_sin;
    if cos_dim == half {
        Tensor::cat(vec![ang_sin.clone().sin(), ang_sin.cos()], 1)
    } else {
        let freqs_cos: Vec<f32> = (0..cos_dim)
            .map(|i| (-(i as f32) * (10_000.0_f32.ln()) / (half as f32)).exp() * 2.0 * PI)
            .collect();
        let f_cos = Tensor::<2>::from_data(TensorData::new(freqs_cos, [1, cos_dim]), device);
        let ang_cos = t.clone().reshape([b, 1]) * f_cos;
        Tensor::cat(vec![ang_sin.sin(), ang_cos.cos()], 1)
    }
}

/// Deterministic Box-Muller standard normal vector (for reproducible Euler flow sampling).
pub fn deterministic_randn(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u01 = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        u.clamp(1e-6, 1.0 - 1e-6)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push(r * theta.cos());
        if out.len() < len {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Samples `b` timesteps `t in (0.001, 0.999)` from a logit-normal distribution (`R-206`, SD3).
pub fn sample_logit_normal_timesteps(b: usize, seed: u64) -> Vec<f32> {
    deterministic_randn(b, seed)
        .into_iter()
        .map(|g| (1.0 / (1.0 + (-g).exp())).clamp(0.001, 0.999))
        .collect()
}

/// AR(1) correlated Gaussian noise step for temporally smooth video rollouts (`M94`).
/// Preserves zero mean and unit variance: `eps_t = rho * eps_{t-1} + sqrt(1 - rho^2) * eta_t`.
pub fn correlated_randn_step(prev_eps: &[f32], rho: f32, seed: u64) -> Vec<f32> {
    let r = rho.clamp(0.0, 1.0);
    let s = (1.0 - r * r).max(0.0).sqrt();
    let eta = deterministic_randn(prev_eps.len(), seed);
    prev_eps
        .iter()
        .zip(eta.iter())
        .map(|(&p, &e)| r * p + s * e)
        .collect()
}

// ---------------------------------------------------------------------------
// M94: Motion-Regime LoRA Experts (< 1 MiB, zero-init identity, gated router)
// ---------------------------------------------------------------------------

/// Low-rank Linear LoRA residual (`x -> b(a(x))`, `b` initialized to exact zeros).
#[derive(Module, Debug)]
struct LinearLora {
    a: Linear,
    b: Linear,
}

impl LinearLora {
    fn new(dim: usize, rank: usize, device: &Device) -> Self {
        Self {
            a: LinearConfig::new(dim, rank).with_bias(false).init(device),
            b: LinearConfig::new(rank, dim)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.b.forward(self.a.forward(x))
    }
}

/// Low-rank `1x1` Conv2d LoRA residual (`x -> b(a(x))`, `b` initialized to exact zeros).
#[derive(Module, Debug)]
struct Conv1x1Lora {
    a: Conv2d,
    b: Conv2d,
}

impl Conv1x1Lora {
    fn new(ch: usize, rank: usize, device: &Device) -> Self {
        Self {
            a: Conv2dConfig::new([ch, rank], [1, 1])
                .with_bias(false)
                .init(device),
            b: Conv2dConfig::new([rank, ch], [1, 1])
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.b.forward(self.a.forward(x))
    }
}

/// One motion-regime LoRA expert spanning conditioning + bottleneck + decoder scales (`M94`).
#[derive(Module, Debug)]
struct MotionLoraExpert {
    cond_lora: LinearLora,
    mid_lora: Conv1x1Lora,
    dec4_lora: Conv1x1Lora,
    dec3_lora: Conv1x1Lora,
    dec2_lora: Conv1x1Lora,
    dec1_lora: Conv1x1Lora,
}

impl MotionLoraExpert {
    fn new(cond_dim: usize, rank: usize, device: &Device) -> Self {
        Self {
            cond_lora: LinearLora::new(cond_dim, rank, device),
            mid_lora: Conv1x1Lora::new(320, rank, device),
            dec4_lora: Conv1x1Lora::new(192, rank, device),
            dec3_lora: Conv1x1Lora::new(128, rank, device),
            dec2_lora: Conv1x1Lora::new(64, rank, device),
            dec1_lora: Conv1x1Lora::new(64, rank, device),
        }
    }
}

/// Bank of `MOTION_LORA_EXPERTS = 3` low-rank motion-regime experts (`static`, `smooth`, `fast`)
/// with a learned latent-delta softmax router (`M94`). Serialized size is `~0.46 MiB << 1 MiB`.
#[derive(Module, Debug)]
pub struct MotionRegimeLoraBank {
    router_fc1: Linear,
    router_fc2: Linear,
    experts: Vec<MotionLoraExpert>,
    latent_dim: usize,
    rank: usize,
}

impl MotionRegimeLoraBank {
    pub fn new(latent_dim: usize, device: &Device) -> Self {
        let cond_dim = 256usize;
        let experts = (0..MOTION_LORA_EXPERTS)
            .map(|_| MotionLoraExpert::new(cond_dim, MOTION_LORA_RANK, device))
            .collect();
        Self {
            router_fc1: LinearConfig::new(latent_dim + 2, 32).init(device),
            router_fc2: LinearConfig::new(32, MOTION_LORA_EXPERTS).init(device),
            experts,
            latent_dim,
            rank: MOTION_LORA_RANK,
        }
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn num_experts(&self) -> usize {
        self.experts.len()
    }

    /// Computes soft routing weights `[B, 3]` from `(z_prev, z_curr)` latent motion delta features:
    /// `[delta_z (512), ||delta_z||_2, 1 - cos(z_prev, z_curr)]`.
    pub fn route_weights(&self, z_prev: &Tensor<2>, z_curr: &Tensor<2>) -> Tensor<2> {
        let delta = z_curr.clone() - z_prev.clone();
        let norm = (delta.clone() * delta.clone())
            .sum_dim(1)
            .clamp_min(1e-8)
            .sqrt();
        let dot = (z_prev.clone() * z_curr.clone()).sum_dim(1);
        let one_minus_cos = dot * -1.0 + 1.0;
        let feat = Tensor::cat(vec![delta, norm, one_minus_cos], 1);
        let h = activation::silu(self.router_fc1.forward(feat));
        activation::softmax(self.router_fc2.forward(h), 1)
    }

    fn apply_2d<F>(&self, x: Tensor<2>, weights: &Tensor<2>, f: F) -> Tensor<2>
    where
        F: Fn(&MotionLoraExpert, Tensor<2>) -> Tensor<2>,
    {
        let [b, _] = weights.dims();
        let mut out = x.clone();
        for (i, exp) in self.experts.iter().enumerate() {
            let w = weights.clone().slice([0..b, i..(i + 1)]);
            out = out + f(exp, x.clone()) * w;
        }
        out
    }

    fn apply_4d<F>(&self, x: Tensor<4>, weights: &Tensor<2>, f: F) -> Tensor<4>
    where
        F: Fn(&MotionLoraExpert, Tensor<4>) -> Tensor<4>,
    {
        let [b, _] = weights.dims();
        let mut out = x.clone();
        for (i, exp) in self.experts.iter().enumerate() {
            let w = weights
                .clone()
                .slice([0..b, i..(i + 1)])
                .reshape([b, 1, 1, 1]);
            out = out + f(exp, x.clone()) * w;
        }
        out
    }

    pub fn apply_cond(&self, x: Tensor<2>, weights: &Tensor<2>) -> Tensor<2> {
        self.apply_2d(x, weights, |e, t| e.cond_lora.forward(t))
    }

    pub fn apply_mid(&self, x: Tensor<4>, weights: &Tensor<2>) -> Tensor<4> {
        self.apply_4d(x, weights, |e, t| e.mid_lora.forward(t))
    }

    pub fn apply_dec4(&self, x: Tensor<4>, weights: &Tensor<2>) -> Tensor<4> {
        self.apply_4d(x, weights, |e, t| e.dec4_lora.forward(t))
    }

    pub fn apply_dec3(&self, x: Tensor<4>, weights: &Tensor<2>) -> Tensor<4> {
        self.apply_4d(x, weights, |e, t| e.dec3_lora.forward(t))
    }

    pub fn apply_dec2(&self, x: Tensor<4>, weights: &Tensor<2>) -> Tensor<4> {
        self.apply_4d(x, weights, |e, t| e.dec2_lora.forward(t))
    }

    pub fn apply_dec1(&self, x: Tensor<4>, weights: &Tensor<2>) -> Tensor<4> {
        self.apply_4d(x, weights, |e, t| e.dec1_lora.forward(t))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// FiLM-conditioned residual block (`GroupNorm -> SiLU -> Conv -> FiLM -> GroupNorm -> SiLU -> Conv`).
#[derive(Module, Debug)]
struct FilmResBlock {
    norm1: GroupNorm,
    conv1: Conv2d,
    film: Linear,
    norm2: GroupNorm,
    conv2: Conv2d,
    skip: Option<Conv2d>,
    out_ch: usize,
}

impl FilmResBlock {
    fn new(in_ch: usize, out_ch: usize, cond_dim: usize, device: &Device) -> Self {
        let g1 = 8usize.min(in_ch).max(1);
        let g2 = 8usize.min(out_ch).max(1);
        let skip = if in_ch != out_ch {
            Some(Conv2dConfig::new([in_ch, out_ch], [1, 1]).init(device))
        } else {
            None
        };
        Self {
            norm1: GroupNormConfig::new(g1, in_ch).init(device),
            conv1: Conv2dConfig::new([in_ch, out_ch], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            film: LinearConfig::new(cond_dim, out_ch * 2).init(device),
            norm2: GroupNormConfig::new(g2, out_ch).init(device),
            conv2: Conv2dConfig::new([out_ch, out_ch], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            skip,
            out_ch,
        }
    }

    fn forward(&self, x: Tensor<4>, cond: Tensor<2>) -> Tensor<4> {
        let [b, _, _, _] = x.dims();
        let h = activation::silu(self.norm1.forward(x.clone()));
        let h = self.conv1.forward(h);
        let ss = self.film.forward(cond);
        let scale = ss
            .clone()
            .slice([0..b, 0..self.out_ch])
            .reshape([b, self.out_ch, 1, 1]);
        let shift = ss
            .slice([0..b, self.out_ch..(self.out_ch * 2)])
            .reshape([b, self.out_ch, 1, 1]);
        let h = self.norm2.forward(h) * (scale + 1.0) + shift;
        let h = self.conv2.forward(activation::silu(h));
        let res = match &self.skip {
            Some(s) => s.forward(x),
            None => x,
        };
        res + h
    }
}

/// Compact `~10–14M`-parameter detached pixel-space Rectified-Flow `x`-prediction UNet (`M66`).
#[derive(Module, Debug)]
pub struct ImaginationRenderer {
    cond_fc1: Linear,
    cond_fc2: Linear,
    stem: Conv2d,
    // Encoder: 128 -> 64 -> 32 -> 16 -> 8
    enc1: FilmResBlock,
    down1: Conv2d,
    enc2: FilmResBlock,
    down2: Conv2d,
    enc3: FilmResBlock,
    down3: Conv2d,
    enc4: FilmResBlock,
    down4: Conv2d,
    // Bottleneck at 8x8 (optional Plane-2 `[320, 8, 8]` spatial tap projection for Arm B)
    spatial_proj: Option<Conv2d>,
    mid1: FilmResBlock,
    mid2: FilmResBlock,
    // Decoder: 8 -> 16 -> 32 -> 64 -> 128
    dec4: FilmResBlock,
    dec3: FilmResBlock,
    dec2: FilmResBlock,
    dec1: FilmResBlock,
    head_norm: GroupNorm,
    head: Conv2d,
    latent_dim: usize,
    cond_dim: usize,
    has_spatial_tap: bool,
}

impl ImaginationRenderer {
    /// Builds a new `ImaginationRenderer` for the given `latent_dim` (`512`) and conditioning arm.
    /// Channel widths `(64, 128, 192, 256)` yield `~11–12M` parameters (compact, fits `< 1 GiB` train VRAM).
    pub fn new(latent_dim: usize, arm: ImaginationCondArm, device: &Device) -> Self {
        let cond_dim = 256usize;
        let has_spatial_tap = matches!(arm, ImaginationCondArm::Plane1PlusSpatialTap);
        let spatial_proj = has_spatial_tap
            .then(|| Conv2dConfig::new([IMAGINATION_SPATIAL_CHANNELS, 320], [1, 1]).init(device));
        Self {
            cond_fc1: LinearConfig::new(latent_dim + cond_dim, cond_dim).init(device),
            cond_fc2: LinearConfig::new(cond_dim, cond_dim).init(device),
            stem: Conv2dConfig::new([3, 64], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc1: FilmResBlock::new(64, 64, cond_dim, device),
            down1: Conv2dConfig::new([64, 64], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc2: FilmResBlock::new(64, 128, cond_dim, device),
            down2: Conv2dConfig::new([128, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc3: FilmResBlock::new(128, 192, cond_dim, device),
            down3: Conv2dConfig::new([192, 192], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc4: FilmResBlock::new(192, 320, cond_dim, device),
            down4: Conv2dConfig::new([320, 320], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            spatial_proj,
            mid1: FilmResBlock::new(320, 320, cond_dim, device),
            mid2: FilmResBlock::new(320, 320, cond_dim, device),
            dec4: FilmResBlock::new(320 + 320, 192, cond_dim, device),
            dec3: FilmResBlock::new(192 + 192, 128, cond_dim, device),
            dec2: FilmResBlock::new(128 + 128, 64, cond_dim, device),
            dec1: FilmResBlock::new(64 + 64, 64, cond_dim, device),
            head_norm: GroupNormConfig::new(8, 64).init(device),
            head: Conv2dConfig::new([64, 3], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            latent_dim,
            cond_dim,
            has_spatial_tap,
        }
    }

    pub fn arm(&self) -> ImaginationCondArm {
        if self.has_spatial_tap {
            ImaginationCondArm::Plane1PlusSpatialTap
        } else {
            ImaginationCondArm::Plane1Only
        }
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// Predicts straight-line Rectified-Flow velocity `v = x_1 - eps` (`[B, 3, H, W]`) from
    /// noisy `x_t = (1-t)*eps + t*x_1`, timestep `t in [0, 1]`, Plane-1 latent `z_512`, and
    /// optional Plane-2 `[B, 320, 8, 8]` tap (`R-205`).
    pub fn predict_velocity(
        &self,
        x_t: Tensor<4>,
        t: Tensor<1>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
    ) -> Tensor<4> {
        self.predict_velocity_with_detail_residuals(x_t, t, z_512, spatial_8x8, None)
    }

    /// Predicts Rectified-Flow velocity with optional detached Plane-3 multi-scale detail residuals
    /// `[r2_64, r3_32, r4_16, r5_8]` injected additively into `(h2, h3, h4, mid)`.
    pub fn predict_velocity_with_detail_residuals(
        &self,
        x_t: Tensor<4>,
        t: Tensor<1>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        detail_residuals: Option<[Tensor<4>; 4]>,
    ) -> Tensor<4> {
        self.predict_velocity_with_detail_and_lora(
            x_t,
            t,
            z_512,
            spatial_8x8,
            detail_residuals,
            None,
        )
    }

    /// Predicts Rectified-Flow velocity with optional detached Plane-3 multi-scale detail residuals
    /// and optional `M94` motion-regime LoRA expert bank residuals.
    pub fn predict_velocity_with_detail_and_lora(
        &self,
        x_t: Tensor<4>,
        t: Tensor<1>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        detail_residuals: Option<[Tensor<4>; 4]>,
        lora: Option<(&MotionRegimeLoraBank, &Tensor<2>)>,
    ) -> Tensor<4> {
        let device = x_t.device();
        let t_emb = sinusoidal_time_emb(&t, self.cond_dim, &device);
        let cond_in = Tensor::cat(vec![z_512, t_emb], 1);
        let mut cond = self.cond_fc2.forward(activation::silu(self.cond_fc1.forward(cond_in)));
        if let Some((bank, w)) = lora {
            cond = bank.apply_cond(cond, w);
        }

        let (r2, r3, r4, r5) = match detail_residuals {
            Some([a, b, c, d]) => (Some(a), Some(b), Some(c), Some(d)),
            None => (None, None, None, None),
        };

        let h1 = self.enc1.forward(self.stem.forward(x_t), cond.clone()); // 128
        let mut h2 = self.enc2.forward(self.down1.forward(h1.clone()), cond.clone()); // 64
        if let Some(res) = r2 {
            h2 = h2 + res;
        }
        let mut h3 = self.enc3.forward(self.down2.forward(h2.clone()), cond.clone()); // 32
        if let Some(res) = r3 {
            h3 = h3 + res;
        }
        let mut h4 = self.enc4.forward(self.down3.forward(h3.clone()), cond.clone()); // 16
        if let Some(res) = r4 {
            h4 = h4 + res;
        }
        let mut mid = self.down4.forward(h4.clone()); // 8
        if let (Some(proj), Some(sp)) = (&self.spatial_proj, spatial_8x8) {
            mid = mid + proj.forward(sp);
        }
        if let Some(res) = r5 {
            mid = mid + res;
        }
        let mut mid = self.mid2.forward(self.mid1.forward(mid, cond.clone()), cond.clone());
        if let Some((bank, w)) = lora {
            mid = bank.apply_mid(mid, w);
        }

        let u4 = Tensor::cat(vec![upsample2x_nearest(mid), h4], 1);
        let mut d4 = self.dec4.forward(u4, cond.clone());
        if let Some((bank, w)) = lora {
            d4 = bank.apply_dec4(d4, w);
        }
        let u3 = Tensor::cat(vec![upsample2x_nearest(d4), h3], 1);
        let mut d3 = self.dec3.forward(u3, cond.clone());
        if let Some((bank, w)) = lora {
            d3 = bank.apply_dec3(d3, w);
        }
        let u2 = Tensor::cat(vec![upsample2x_nearest(d3), h2], 1);
        let mut d2 = self.dec2.forward(u2, cond.clone());
        if let Some((bank, w)) = lora {
            d2 = bank.apply_dec2(d2, w);
        }
        let u1 = Tensor::cat(vec![upsample2x_nearest(d2), h1], 1);
        let mut d1 = self.dec1.forward(u1, cond);
        if let Some((bank, w)) = lora {
            d1 = bank.apply_dec1(d1, w);
        }
        self.head.forward(activation::silu(self.head_norm.forward(d1)))
    }

    /// Computes exact Rectified-Flow velocity-prediction MSE loss (`R-205`) on a clean batch `x1`
    /// in `[0, 1]` (`[B, 3, H, W]`) with uniform `t in [0, 1]` (eliminates skip-connection shortcut
    /// and `t = 0.0` out-of-distribution gap).
    pub fn rectified_flow_loss(
        &self,
        x1_01: Tensor<4>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        _seed: u64,
    ) -> Tensor<1> {
        let device = x1_01.device();
        let [b, c, h, w] = x1_01.dims();
        let x1 = x1_01 * 2.0 - 1.0;
        let eps = Tensor::<4>::random(
            [b, c, h, w],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let t_1d = Tensor::<1>::random(
            [b],
            burn::tensor::Distribution::Uniform(0.0, 1.0),
            &device,
        );
        let t_4d = t_1d.clone().reshape([b, 1, 1, 1]);
        let x_t = eps.clone() * (t_4d.clone() * -1.0 + 1.0) + x1.clone() * t_4d;
        let v_target = x1 - eps;
        let v_pred = self.predict_velocity(x_t, t_1d, z_512, spatial_8x8);
        let diff = v_pred - v_target;
        (diff.clone() * diff).mean()
    }

    /// Generates a single `[0, 1]` CHW RGB image (`3 x size x size`) using straight-line Euler ODE steps (`R-205`).
    pub fn sample_euler(
        &self,
        z_512: &[f32],
        spatial_8x8: Option<&[f32]>,
        size: usize,
        steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if z_512.len() != self.latent_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {}-dim latent, got {}",
                self.latent_dim,
                z_512.len()
            )));
        }
        let n_steps = steps.max(1);
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let z_norm = l2_normalize(z_512);
        let z_t = Tensor::<2>::from_data(TensorData::new(z_norm, [1, self.latent_dim]), &infer_dev);
        let sp_t = match spatial_8x8 {
            Some(sp) if self.has_spatial_tap => {
                let expected = IMAGINATION_SPATIAL_CHANNELS
                    * IMAGINATION_SPATIAL_SIZE
                    * IMAGINATION_SPATIAL_SIZE;
                if sp.len() != expected {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "expected {expected} spatial tap floats, got {}",
                        sp.len()
                    )));
                }
                Some(Tensor::<4>::from_data(
                    TensorData::new(
                        sp.to_vec(),
                        [
                            1,
                            IMAGINATION_SPATIAL_CHANNELS,
                            IMAGINATION_SPATIAL_SIZE,
                            IMAGINATION_SPATIAL_SIZE,
                        ],
                    ),
                    &infer_dev,
                ))
            }
            _ => None,
        };

        let init = deterministic_randn(3 * size * size, seed);
        let mut x = Tensor::<4>::from_data(TensorData::new(init, [1, 3, size, size]), &infer_dev);
        let dt = 1.0_f32 / (n_steps as f32);
        for s in 0..n_steps {
            let t_val = (s as f32) * dt;
            let t_1d = Tensor::<1>::from_data(TensorData::new(vec![t_val], [1]), &infer_dev);
            let v_hat = valid.predict_velocity(x.clone(), t_1d, z_t.clone(), sp_t.clone());
            x = x + v_hat * dt;
        }
        let raw = x
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(raw
            .into_iter()
            .map(|v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
            .collect())
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

// ---------------------------------------------------------------------------
// M92: Detached Plane-3 Visual Reference Encoder & Guided Imagination Renderer
// ---------------------------------------------------------------------------

/// Detached `~1.66M`-parameter multi-scale convolutional reference encoder (`M92`).
/// Extracts `[64x64, 32x32, 16x16, 8x8]` detail residuals gated by Plane-1 semantic agreement.
#[derive(Module, Debug)]
pub struct VisualRefEncoder {
    stem: Conv2d,
    stem_norm: GroupNorm,
    down1: Conv2d,
    norm1: GroupNorm,
    conv1: Conv2d,
    norm1b: GroupNorm,
    down2: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    norm2b: GroupNorm,
    down3: Conv2d,
    norm3: GroupNorm,
    conv3: Conv2d,
    norm3b: GroupNorm,
    down4: Conv2d,
    norm4: GroupNorm,
    proj2: Conv2d,
    proj3: Conv2d,
    proj4: Conv2d,
    proj5: Conv2d,
    gate_fc1: Linear,
    gate_fc2: Linear,
}

impl VisualRefEncoder {
    pub fn new(latent_dim: usize, device: &Device) -> Self {
        Self {
            stem: Conv2dConfig::new([3, 48], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem_norm: GroupNormConfig::new(8, 48).init(device),
            down1: Conv2dConfig::new([48, 96], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm1: GroupNormConfig::new(8, 96).init(device),
            conv1: Conv2dConfig::new([96, 96], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm1b: GroupNormConfig::new(8, 96).init(device),
            down2: Conv2dConfig::new([96, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm2: GroupNormConfig::new(8, 128).init(device),
            conv2: Conv2dConfig::new([128, 128], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm2b: GroupNormConfig::new(8, 128).init(device),
            down3: Conv2dConfig::new([128, 192], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm3: GroupNormConfig::new(8, 192).init(device),
            conv3: Conv2dConfig::new([192, 192], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm3b: GroupNormConfig::new(8, 192).init(device),
            down4: Conv2dConfig::new([192, 256], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm4: GroupNormConfig::new(8, 256).init(device),
            proj2: Conv2dConfig::new([96, 128], [1, 1]).init(device),
            proj3: Conv2dConfig::new([128, 192], [1, 1]).init(device),
            proj4: Conv2dConfig::new([192, 320], [1, 1]).init(device),
            proj5: Conv2dConfig::new([256, 320], [1, 1]).init(device),
            gate_fc1: LinearConfig::new(latent_dim + 256, 128).init(device),
            gate_fc2: LinearConfig::new(128, 4).init(device),
        }
    }

    /// Encodes a reference image (`[-1, 1]`, `[B, 3, H, W]`) into 4 gated multi-scale residuals
    /// `[r2_64, r3_32, r4_16, r5_8]` conditioned on Plane-1 `z_512` and binary `ref_mask [B, 1]`.
    pub fn encode_gated(
        &self,
        ref_rgb: Tensor<4>,
        z_512: &Tensor<2>,
        ref_mask: Tensor<2>,
    ) -> [Tensor<4>; 4] {
        let [b, _, _, _] = ref_rgb.dims();
        let f0 = activation::silu(self.stem_norm.forward(self.stem.forward(ref_rgb)));
        let f2 = activation::silu(self.norm1.forward(self.down1.forward(f0)));
        let f2 = activation::silu(self.norm1b.forward(self.conv1.forward(f2)));
        let f3 = activation::silu(self.norm2.forward(self.down2.forward(f2.clone())));
        let f3 = activation::silu(self.norm2b.forward(self.conv2.forward(f3)));
        let f4 = activation::silu(self.norm3.forward(self.down3.forward(f3.clone())));
        let f4 = activation::silu(self.norm3b.forward(self.conv3.forward(f4)));
        let f5 = activation::silu(self.norm4.forward(self.down4.forward(f4.clone())));

        let pooled = f5.clone().mean_dim(2).mean_dim(3).reshape([b, 256]);
        let gate_in = Tensor::cat(vec![z_512.clone(), pooled], 1);
        let gate_logits = self
            .gate_fc2
            .forward(activation::silu(self.gate_fc1.forward(gate_in)));
        let gates = activation::sigmoid(gate_logits) * ref_mask; // [B, 4]

        let g2 = gates.clone().slice([0..b, 0..1]).reshape([b, 1, 1, 1]);
        let g3 = gates.clone().slice([0..b, 1..2]).reshape([b, 1, 1, 1]);
        let g4 = gates.clone().slice([0..b, 2..3]).reshape([b, 1, 1, 1]);
        let g5 = gates.slice([0..b, 3..4]).reshape([b, 1, 1, 1]);

        [
            self.proj2.forward(f2) * g2,
            self.proj3.forward(f3) * g3,
            self.proj4.forward(f4) * g4,
            self.proj5.forward(f5) * g5,
        ]
    }
}

/// Separate checkpoint wrapper pairing an unmodified `M66` [`ImaginationRenderer`] (`base`) with
/// a detached Plane-3 [`VisualRefEncoder`] (`M92`). Keeps existing `arm_a` / `arm_b` `.bpk` files
/// 100% loadable via `BinFileRecorder`.
#[derive(Module, Debug)]
pub struct RefGuidedImaginationRenderer {
    pub base: ImaginationRenderer,
    pub ref_encoder: VisualRefEncoder,
}

impl RefGuidedImaginationRenderer {
    pub fn new(latent_dim: usize, device: &Device) -> Self {
        Self {
            base: ImaginationRenderer::new(latent_dim, ImaginationCondArm::Plane1PlusSpatialTap, device),
            ref_encoder: VisualRefEncoder::new(latent_dim, device),
        }
    }

    /// Warm-starts from an existing frozen `M66` Arm B [`ImaginationRenderer`] without modifying it.
    pub fn from_arm_b(base: ImaginationRenderer, device: &Device) -> Self {
        let latent_dim = base.latent_dim();
        Self {
            base,
            ref_encoder: VisualRefEncoder::new(latent_dim, device),
        }
    }

    pub fn latent_dim(&self) -> usize {
        self.base.latent_dim()
    }

    pub fn ref_encoder_num_params(&self) -> usize {
        self.ref_encoder.num_params()
    }

    pub fn predict_velocity_with_ref(
        &self,
        x_t: Tensor<4>,
        t: Tensor<1>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        ref_m11: Option<(Tensor<4>, Tensor<2>)>,
    ) -> Tensor<4> {
        let detail_res = ref_m11.map(|(ref_rgb, ref_mask)| {
            self.ref_encoder.encode_gated(ref_rgb, &z_512, ref_mask)
        });
        self.base
            .predict_velocity_with_detail_residuals(x_t, t, z_512, spatial_8x8, detail_res)
    }

    /// Rectified-Flow velocity training loss with per-sample reference dropout (`p_drop`) and
    /// anti-shortcut mismatched reference substitution (`p_mismatch`).
    pub fn rectified_flow_loss_with_ref(
        &self,
        x1_01: Tensor<4>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        p_drop: f32,
        p_mismatch: f32,
        seed: u64,
    ) -> Tensor<1> {
        let device = x1_01.device();
        let [b, c, h, w] = x1_01.dims();
        let x1 = x1_01 * 2.0 - 1.0;

        let p_drop = p_drop.clamp(0.0, 1.0);
        let p_mismatch = p_mismatch.clamp(0.0, 1.0 - p_drop);

        let mut s = seed.wrapping_add(0x92_00_92_a5);
        let mut next_u01 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let mut mask_vals = vec![1.0_f32; b];
        let mut perm_indices: Vec<usize> = (0..b).collect();
        for i in 0..b {
            let u = next_u01();
            if u < p_drop {
                mask_vals[i] = 0.0;
            } else if u < p_drop + p_mismatch && b > 1 {
                mask_vals[i] = 1.0;
                perm_indices[i] = (i + 1) % b;
            } else {
                mask_vals[i] = 1.0;
            }
        }

        let mask_2d = Tensor::<2>::from_data(TensorData::new(mask_vals, [b, 1]), &device);
        let mask_4d = mask_2d.clone().reshape([b, 1, 1, 1]);
        let idx_t = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(perm_indices.iter().map(|&v| v as i64).collect(), [b]),
            &device,
        );
        let ref_rgb = x1.clone().select(0, idx_t) * mask_4d;

        let eps = Tensor::<4>::random(
            [b, c, h, w],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let t_1d = Tensor::<1>::random(
            [b],
            burn::tensor::Distribution::Uniform(0.0, 1.0),
            &device,
        );
        let t_4d = t_1d.clone().reshape([b, 1, 1, 1]);
        let x_t = eps.clone() * (t_4d.clone() * -1.0 + 1.0) + x1.clone() * t_4d;
        let v_target = x1 - eps;
        let v_pred = self.predict_velocity_with_ref(
            x_t,
            t_1d,
            z_512,
            spatial_8x8,
            Some((ref_rgb, mask_2d)),
        );
        let diff = v_pred - v_target;
        (diff.clone() * diff).mean()
    }

    /// Samples a `[0, 1]` CHW frame via straight-line Euler ODE steps. When `ref_01` is `None`,
    /// completely skips [`VisualRefEncoder`] (`detail_residuals = None`). When `Some`, encodes the
    /// reference image once before the Euler loop and reuses the gated residuals at every step.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_euler_with_ref(
        &self,
        z_512: &[f32],
        spatial_8x8: Option<&[f32]>,
        ref_01: Option<&[f32]>,
        size: usize,
        steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        self.sample_euler_with_ref_and_lora(
            None,
            z_512,
            spatial_8x8,
            ref_01,
            None,
            None,
            size,
            steps,
            seed,
            device,
        )
    }

    /// Rectified-Flow rollout LoRA training loss (`M94`) on consecutive `(prev_01, next_01)` pairs
    /// conditioned on `prev_01` as the `M92` reference frame with Self-Forcing noise (`R-107`),
    /// occasional reference dropout (`p_drop`), dynamic-region loss weighting (`dynamic_weight`),
    /// and `spatial_8x8 = None` (matching future imagined rollout steps without live Plane-2 tap).
    ///
    /// **Caller must pass only `GradientsParams::from_grads(grads, &lora)` to the optimizer so
    /// `self` (`RefGuidedImaginationRenderer`) weights remain frozen.**
    #[allow(clippy::too_many_arguments)]
    pub fn rectified_flow_rollout_lora_loss(
        &self,
        prev_01: Tensor<4>,
        next_01: Tensor<4>,
        z_prev: Tensor<2>,
        z_next: Tensor<2>,
        lora: &MotionRegimeLoraBank,
        p_drop: f32,
        ref_noise_std: f32,
        dynamic_weight: f32,
        seed: u64,
    ) -> Tensor<1> {
        let device = next_01.device();
        let [b, c, h, w] = next_01.dims();

        // Dynamic pixel weighting from ground-truth frame difference.
        let diff_mean = (next_01.clone() - prev_01.clone()).abs().mean_dim(1); // [B, 1, H, W]
        let dyn_mask = diff_mean.greater_elem(DYNAMIC_MASK_THRESHOLD).float();
        let extra = (dynamic_weight - 1.0).max(0.0);
        let weight_map = dyn_mask * extra + 1.0;

        let x1 = next_01 * 2.0 - 1.0;
        let mut prev_m11 = prev_01 * 2.0 - 1.0;
        if ref_noise_std > 0.0 {
            let ref_eps = Tensor::<4>::random(
                [b, c, h, w],
                burn::tensor::Distribution::Normal(0.0, ref_noise_std as f64),
                &device,
            );
            prev_m11 = (prev_m11 + ref_eps).clamp(-1.0, 1.0);
        }

        let p_drop = p_drop.clamp(0.0, 1.0);
        let mut s = seed.wrapping_add(0x94_00_94_b3);
        let mut next_u01 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let mask_vals: Vec<f32> = (0..b)
            .map(|_| if next_u01() < p_drop { 0.0 } else { 1.0 })
            .collect();
        let mask_2d = Tensor::<2>::from_data(TensorData::new(mask_vals, [b, 1]), &device);
        let mask_4d = mask_2d.clone().reshape([b, 1, 1, 1]);
        let ref_rgb = prev_m11 * mask_4d;

        let detail_res = self.ref_encoder.encode_gated(ref_rgb, &z_next, mask_2d);
        let weights = lora.route_weights(&z_prev, &z_next);

        let eps = Tensor::<4>::random(
            [b, c, h, w],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let t_1d = Tensor::<1>::random(
            [b],
            burn::tensor::Distribution::Uniform(0.0, 1.0),
            &device,
        );
        let t_4d = t_1d.clone().reshape([b, 1, 1, 1]);
        let x_t = eps.clone() * (t_4d.clone() * -1.0 + 1.0) + x1.clone() * t_4d;
        let v_target = x1 - eps;
        let v_pred = self.base.predict_velocity_with_detail_and_lora(
            x_t,
            t_1d,
            z_next,
            None,
            Some(detail_res),
            Some((lora, &weights)),
        );
        let err = v_pred - v_target;
        (err.clone() * err * weight_map).mean()
    }

    /// Samples a `[0, 1]` CHW frame via straight-line Euler ODE steps with optional `M92`
    /// reference guidance, optional `M94` [`MotionRegimeLoraBank`], and optional caller-supplied
    /// initial noise tensor (for AR(1) correlated video rollouts).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_euler_with_ref_and_lora(
        &self,
        z_prev: Option<&[f32]>,
        z_512: &[f32],
        spatial_8x8: Option<&[f32]>,
        ref_01: Option<&[f32]>,
        lora: Option<&MotionRegimeLoraBank>,
        init_noise: Option<&[f32]>,
        size: usize,
        steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let latent_dim = self.latent_dim();
        if z_512.len() != latent_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {latent_dim}-dim latent, got {}",
                z_512.len()
            )));
        }
        let n_steps = steps.max(1);
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let z_norm = l2_normalize(z_512);
        let z_t = Tensor::<2>::from_data(TensorData::new(z_norm.clone(), [1, latent_dim]), &infer_dev);
        let sp_t = match spatial_8x8 {
            Some(sp) if valid.base.has_spatial_tap => {
                let expected = IMAGINATION_SPATIAL_CHANNELS
                    * IMAGINATION_SPATIAL_SIZE
                    * IMAGINATION_SPATIAL_SIZE;
                if sp.len() != expected {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "expected {expected} spatial tap floats, got {}",
                        sp.len()
                    )));
                }
                Some(Tensor::<4>::from_data(
                    TensorData::new(
                        sp.to_vec(),
                        [
                            1,
                            IMAGINATION_SPATIAL_CHANNELS,
                            IMAGINATION_SPATIAL_SIZE,
                            IMAGINATION_SPATIAL_SIZE,
                        ],
                    ),
                    &infer_dev,
                ))
            }
            _ => None,
        };

        let detail_res = match ref_01 {
            Some(r) => {
                let expected = 3 * size * size;
                if r.len() != expected {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "expected {expected} ref RGB floats, got {}",
                        r.len()
                    )));
                }
                let r_m11: Vec<f32> = r.iter().map(|&v| v.clamp(0.0, 1.0) * 2.0 - 1.0).collect();
                let r_t = Tensor::<4>::from_data(
                    TensorData::new(r_m11, [1, 3, size, size]),
                    &infer_dev,
                );
                let mask = Tensor::<2>::from_data(TensorData::new(vec![1.0_f32], [1, 1]), &infer_dev);
                Some(valid.ref_encoder.encode_gated(r_t, &z_t, mask))
            }
            None => None,
        };

        let lora_valid = lora.map(|bank| {
            let b_val = bank.clone().valid().to_device(&infer_dev);
            let zp_norm = z_prev.map(l2_normalize).unwrap_or_else(|| z_norm.clone());
            let zp_t = Tensor::<2>::from_data(TensorData::new(zp_norm, [1, latent_dim]), &infer_dev);
            let w = b_val.route_weights(&zp_t, &z_t);
            (b_val, w)
        });

        let expected_px = 3 * size * size;
        let init = match init_noise {
            Some(buf) => {
                if buf.len() != expected_px {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "expected {expected_px} init noise floats, got {}",
                        buf.len()
                    )));
                }
                buf.to_vec()
            }
            None => deterministic_randn(expected_px, seed),
        };
        let mut x = Tensor::<4>::from_data(TensorData::new(init, [1, 3, size, size]), &infer_dev);
        let dt = 1.0_f32 / (n_steps as f32);
        for s in 0..n_steps {
            let t_val = (s as f32) * dt;
            let t_1d = Tensor::<1>::from_data(TensorData::new(vec![t_val], [1]), &infer_dev);
            let res_clone = detail_res
                .as_ref()
                .map(|[a, b, c, d]| [a.clone(), b.clone(), c.clone(), d.clone()]);
            let lora_ref = lora_valid.as_ref().map(|(b_val, w)| (b_val, w));
            let v_hat = valid.base.predict_velocity_with_detail_and_lora(
                x.clone(),
                t_1d,
                z_t.clone(),
                sp_t.clone(),
                res_clone,
                lora_ref,
            );
            x = x + v_hat * dt;
        }
        let raw = x
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(raw
            .into_iter()
            .map(|v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
            .collect())
    }

    /// Generates a temporally smooth multi-step video rollout `z_0 -> ... -> z_K` (`M94`)
    /// by feeding `frame_{k-1}` as the `M92` reference input and propagating AR(1) correlated
    /// initial noise across steps (`spatial_8x8 = None` for future imagined frames `k >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn rollout_video_frames(
        &self,
        z_seq: &[Vec<f32>],
        initial_frame_01: Option<&[f32]>,
        initial_spatial_8x8: Option<&[f32]>,
        lora: Option<&MotionRegimeLoraBank>,
        rho: f32,
        size: usize,
        steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, WorkspaceError> {
        if z_seq.is_empty() {
            return Ok(Vec::new());
        }
        let mut frames = Vec::with_capacity(z_seq.len());
        let mut eps = deterministic_randn(3 * size * size, seed);

        let frame0 = match initial_frame_01 {
            Some(f0) => f0.to_vec(),
            None => self.sample_euler_with_ref_and_lora(
                None,
                &z_seq[0],
                initial_spatial_8x8,
                None,
                None,
                Some(&eps),
                size,
                steps,
                seed,
                device,
            )?,
        };
        frames.push(frame0);

        for k in 1..z_seq.len() {
            eps = correlated_randn_step(&eps, rho, seed.wrapping_add(k as u64));
            let fk = self.sample_euler_with_ref_and_lora(
                Some(&z_seq[k - 1]),
                &z_seq[k],
                None,
                Some(&frames[k - 1]),
                lora,
                Some(&eps),
                size,
                steps,
                seed.wrapping_add(k as u64),
                device,
            )?;
            frames.push(fk);
        }
        Ok(frames)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// [`RoutedDecoder`] wrapper exposing [`ImaginationRenderer`] (and optional M92 Plane-3
/// [`RefGuidedImaginationRenderer`] + RAM-only [`VisualDetailBank`]) through `DecoderRegistry`.
/// Every emitted [`SensoryFrame`] is explicitly tagged `is_imagination = true` (`M67`).
pub struct ImaginationRoutedDecoder {
    id: DecoderId,
    channel: DecoderChannelKind,
    renderer: ImaginationRenderer,
    ref_renderer: Option<RefGuidedImaginationRenderer>,
    motion_lora: Option<MotionRegimeLoraBank>,
    pub detail_bank: Option<VisualDetailBank>,
    shared_detail_bank: Option<std::sync::Arc<std::sync::Mutex<VisualDetailBank>>>,
    vision_encoder: Option<crate::multimodal_monitor::VisualMonitorEncoder>,
    monitor: Option<crate::multimodal_monitor::MultimodalSelfMonitor>,
    device: Device,
    steps: usize,
    noise_rho: f32,
    prev_z: Option<Vec<f32>>,
    prev_eps: Option<Vec<f32>>,
    pub last_rendered_frame: Option<SensoryFrame>,
    pub last_monitor_cycle_cosine: Option<f32>,
    pub total_accepted_renders: u64,
    pub total_rejected_renders: u64,
}

impl ImaginationRoutedDecoder {
    pub fn new(id: impl Into<String>, renderer: ImaginationRenderer, device: Device) -> Self {
        Self {
            id: DecoderId(id.into()),
            channel: DecoderChannelKind::Custom("vision_imagination".to_string()),
            renderer,
            ref_renderer: None,
            motion_lora: None,
            detail_bank: None,
            shared_detail_bank: None,
            vision_encoder: None,
            monitor: None,
            device,
            steps: DEFAULT_FLOW_STEPS,
            noise_rho: DEFAULT_ROLLOUT_NOISE_RHO,
            prev_z: None,
            prev_eps: None,
            last_rendered_frame: None,
            last_monitor_cycle_cosine: None,
            total_accepted_renders: 0,
            total_rejected_renders: 0,
        }
    }

    /// Attaches an optional M92 [`RefGuidedImaginationRenderer`] and RAM-only [`VisualDetailBank`].
    pub fn with_ref_guidance(
        mut self,
        ref_renderer: RefGuidedImaginationRenderer,
        detail_bank: VisualDetailBank,
    ) -> Self {
        self.ref_renderer = Some(ref_renderer);
        self.detail_bank = Some(detail_bank);
        self
    }

    /// Attaches an optional M94 [`MotionRegimeLoraBank`] for temporally smooth video rollouts.
    pub fn with_motion_lora(mut self, lora: MotionRegimeLoraBank) -> Self {
        self.motion_lora = Some(lora);
        self
    }

    /// Shares a live RAM-only [`VisualDetailBank`] fed by non-imagined camera observations (`M92`).
    pub fn with_shared_detail_bank(
        mut self,
        bank: std::sync::Arc<std::sync::Mutex<VisualDetailBank>>,
    ) -> Self {
        self.shared_detail_bank = Some(bank);
        self
    }

    /// Attaches an M113 [`MultimodalSelfMonitor`] + frozen `NeuralVisionEncoder` to gate
    /// emitted visual imagination frames on signal health and cycle consistency (`R-241`).
    pub fn with_self_monitor(
        mut self,
        vision_encoder: crate::neural_encoders::NeuralVisionEncoder,
        monitor: crate::multimodal_monitor::MultimodalSelfMonitor,
    ) -> Self {
        self.vision_encoder = Some(crate::multimodal_monitor::VisualMonitorEncoder::Legacy(
            Box::new(vision_encoder),
        ));
        self.monitor = Some(monitor);
        self
    }

    /// Attaches an M113 [`MultimodalSelfMonitor`] + preferred M120+ `VisionDualTowerEncoder`.
    pub fn with_dual_tower_self_monitor(
        mut self,
        vision_encoder: crate::vision_dual_tower::VisionDualTowerEncoder,
        monitor: crate::multimodal_monitor::MultimodalSelfMonitor,
    ) -> Self {
        self.vision_encoder = Some(crate::multimodal_monitor::VisualMonitorEncoder::DualTower(
            Box::new(vision_encoder),
        ));
        self.monitor = Some(monitor);
        self
    }
}

impl RoutedDecoder for ImaginationRoutedDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        self.channel.clone()
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        let z = engine.workspace_summary();
        if z.len() != self.renderer.latent_dim() {
            return;
        }
        let expected_px = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let detail_ref_chw = if self.ref_renderer.is_some() {
            let shared_ref = self.shared_detail_bank.as_ref().and_then(|arc| {
                arc.lock().ok().and_then(|mut bank| {
                    bank.recall_best(z, packet.thought.epoch, 0.70)
                        .map(|(chw, _)| chw.to_vec())
                })
            });
            shared_ref.or_else(|| {
                self.detail_bank
                    .as_mut()
                    .and_then(|bank| bank.recall_best(z, packet.thought.epoch, 0.70))
                    .map(|(chw, _)| chw.to_vec())
            })
        } else {
            None
        };
        let use_lora_rollout = self.ref_renderer.is_some()
            && self.motion_lora.is_some()
            && self.prev_z.is_some()
            && self
                .last_rendered_frame
                .as_ref()
                .and_then(|f| f.raw_features.as_deref())
                .is_some();
        let prev_eps_snapshot = self.prev_eps.clone();
        let prev_z_snapshot = self.prev_z.clone();
        let prev_frame_snapshot = self
            .last_rendered_frame
            .as_ref()
            .and_then(|f| f.raw_features.clone());
        let mut last_eps_used: Option<Vec<f32>> = None;

        let mut render_once = |seed: u64| -> Option<Vec<f32>> {
            if let Some(ref_ren) = &self.ref_renderer {
                if use_lora_rollout {
                    let (Some(lora), Some(prev_z), Some(prev_frame)) = (
                        self.motion_lora.as_ref(),
                        prev_z_snapshot.as_deref(),
                        prev_frame_snapshot.as_deref(),
                    ) else {
                        return None;
                    };
                    let eps = match prev_eps_snapshot.as_deref() {
                        Some(p) if p.len() == expected_px => {
                            correlated_randn_step(p, self.noise_rho, seed)
                        }
                        _ => deterministic_randn(expected_px, seed),
                    };
                    let res = ref_ren
                        .sample_euler_with_ref_and_lora(
                            Some(prev_z),
                            z,
                            None,
                            Some(prev_frame),
                            Some(lora),
                            Some(&eps),
                            VISION_INPUT_SIZE,
                            self.steps,
                            seed,
                            &self.device,
                        )
                        .ok();
                    if res.is_some() {
                        last_eps_used = Some(eps);
                    }
                    res
                } else {
                    let eps = deterministic_randn(expected_px, seed);
                    let res = ref_ren
                        .sample_euler_with_ref_and_lora(
                            None,
                            z,
                            None,
                            detail_ref_chw.as_deref(),
                            self.motion_lora.as_ref(),
                            Some(&eps),
                            VISION_INPUT_SIZE,
                            self.steps,
                            seed,
                            &self.device,
                        )
                        .ok();
                    if res.is_some() {
                        last_eps_used = Some(eps);
                    }
                    res
                }
            } else {
                self.renderer
                    .sample_euler(
                        z,
                        None,
                        VISION_INPUT_SIZE,
                        self.steps,
                        seed,
                        &self.device,
                    )
                    .ok()
            }
        };

        let accepted_chw: Option<(Vec<f32>, Option<f32>)> =
            if let (Some(vis_enc), Some(monitor)) = (&self.vision_encoder, &self.monitor) {
                let dec = monitor.monitor_visual_any(
                    z,
                    packet.thought.epoch,
                    vis_enc,
                    &self.device,
                    &mut render_once,
                );
                if let Some(((chw, _z_re), sc)) = dec.winner {
                    self.last_monitor_cycle_cosine = Some(sc.cycle_cosine);
                    self.total_accepted_renders = self.total_accepted_renders.saturating_add(1);
                    Some((chw, Some(sc.cycle_cosine)))
                } else {
                    self.total_rejected_renders = self.total_rejected_renders.saturating_add(1);
                    None
                }
            } else {
                render_once(packet.thought.epoch).map(|chw| {
                    self.total_accepted_renders = self.total_accepted_renders.saturating_add(1);
                    (chw, None)
                })
            };

        if let Some((chw, _cyc)) = accepted_chw {
            if let Some(eps) = last_eps_used {
                self.prev_eps = Some(eps);
            }
            self.prev_z = Some(l2_normalize(z));
            self.last_rendered_frame = Some(
                SensoryFrame {
                    modality: ModalityId::vision(),
                    embedding: l2_normalize(z),
                    raw_features: Some(chw),
                    text: None,
                    salience: 0.5,
                    source_summary: Some(format!("imagination_render_e{}", packet.thought.epoch)),
                    is_imagination: true,
                    slots: Vec::new(),
                    slot_boxes: Vec::new(),
                }
                .with_imagination(true),
            );
        }
    }

    fn render_mental_sketch(
        &mut self,
        modality: crate::multimodal_monitor::SketchModality,
        _slots_flat: &[f32],
        target_z: &[f32],
        seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        if modality != crate::multimodal_monitor::SketchModality::Visual {
            return None;
        }
        let (vis_enc, monitor) = (self.vision_encoder.as_ref()?, self.monitor.as_ref()?);
        if target_z.len() != self.renderer.latent_dim() {
            return None;
        }
        let expected_px = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let dec = monitor.monitor_visual_any(
            target_z,
            seed,
            vis_enc,
            &self.device,
            |cand_seed| {
                if let Some(ref_ren) = &self.ref_renderer {
                    let eps = deterministic_randn(expected_px, cand_seed);
                    ref_ren
                        .sample_euler_with_ref_and_lora(
                            None,
                            target_z,
                            None,
                            None,
                            self.motion_lora.as_ref(),
                            Some(&eps),
                            VISION_INPUT_SIZE,
                            self.steps,
                            cand_seed,
                            &self.device,
                        )
                        .ok()
                } else {
                    self.renderer
                        .sample_euler(
                            target_z,
                            None,
                            VISION_INPUT_SIZE,
                            self.steps,
                            cand_seed,
                            &self.device,
                        )
                        .ok()
                }
            },
        );
        Some(dec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamWConfig, GradientsParams};
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn psnr_and_ssim_sanity() {
        let h = 16usize;
        let w = 16usize;
        let n = 3 * h * w;
        let a: Vec<f32> = (0..n).map(|i| ((i % 32) as f32) / 31.0).collect();
        let b: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
        assert!(compute_psnr_db(&a, &a) >= 90.0);
        assert!((compute_ssim(&a, &a, h, w) - 1.0).abs() < 1e-4);
        assert!(compute_psnr_db(&a, &b) < 15.0);
        assert!(compute_ssim(&a, &b, h, w) < 0.2);
    }

    #[test]
    fn imagination_renderer_arm_a_and_arm_b_forward_and_sample_finite() {
        let device = Device::flex();
        device.seed(66);
        let dim = 64usize;
        let z = deterministic_unit_vec(123, dim);
        let arm_a = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &device);
        let arm_b =
            ImaginationRenderer::new(dim, ImaginationCondArm::Plane1PlusSpatialTap, &device);
        assert!(arm_a.num_params() > 10_000_000 && arm_a.num_params() < 15_000_000,
            "Arm A params {} out of 10-15M range", arm_a.num_params());
        assert!(arm_b.num_params() > arm_a.num_params());

        let img_a = arm_a
            .sample_euler(&z, None, 32, 2, 1, &device)
            .expect("arm_a sample");
        assert_eq!(img_a.len(), 3 * 32 * 32);
        assert!(img_a.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        let sp = vec![0.1_f32; IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE];
        let img_b = arm_b
            .sample_euler(&z, Some(&sp), VISION_INPUT_SIZE, 1, 1, &device)
            .expect("arm_b sample");
        assert_eq!(img_b.len(), 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        assert!(img_b.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn imagination_renderer_loss_decreases_on_synthetic_batch() {
        let dev = Device::flex().autodiff();
        dev.seed(7);
        let dim = 32usize;
        let mut model = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &dev);
        let mut optim = AdamWConfig::new().init();
        let x1 = Tensor::<4>::from_data(TensorData::new(vec![0.8_f32; 3 * 32 * 32], [1, 3, 32, 32]), &dev);
        let z = Tensor::<2>::from_data(
            TensorData::new(deterministic_unit_vec(9, dim), [1, dim]),
            &dev,
        );
        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..8u64 {
            let loss = model.rectified_flow_loss(x1.clone(), z.clone(), None, 42 + step);
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first = lv;
            }
            last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(2e-3, model, grads);
        }
        assert!(last.is_finite() && last < first, "expected loss drop: {first:.4} -> {last:.4}");
    }

    #[test]
    fn imagination_renderer_reconstructs_synthetic_target() {
        let dev = Device::flex().autodiff();
        dev.seed(123);
        let dim = 32usize;
        let sz = 32usize;
        let area = sz * sz;
        let mut target = vec![0.0_f32; 3 * area];
        for y in 0..sz {
            for x in 0..sz {
                let idx = y * sz + x;
                target[idx] = (x as f32) / ((sz - 1) as f32);
                target[area + idx] = (y as f32) / ((sz - 1) as f32);
                target[2 * area + idx] = 0.25;
            }
        }
        let mut model = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &dev);
        let mut optim = AdamWConfig::new().init();
        let b = 4usize;
        let x1_batch: Vec<f32> = std::iter::repeat_n(target.iter().copied(), b)
            .flatten()
            .collect();
        let z_vec = deterministic_unit_vec(19, dim);
        let z_batch: Vec<f32> = std::iter::repeat_n(z_vec.iter().copied(), b)
            .flatten()
            .collect();
        let x1 = Tensor::<4>::from_data(TensorData::new(x1_batch, [b, 3, sz, sz]), &dev);
        let z = Tensor::<2>::from_data(TensorData::new(z_batch, [b, dim]), &dev);

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..50u64 {
            let loss = model.rectified_flow_loss(x1.clone(), z.clone(), None, step);
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(1e-3, model, grads);
        }
        let recon = model
            .sample_euler(&z_vec, None, sz, 8, 777, &dev)
            .expect("euler sample");
        assert!(recon.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let psnr = compute_psnr_db(&recon, &target);
        let rmin = recon.iter().copied().fold(f32::INFINITY, f32::min);
        let rmax = recon.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rmean = recon.iter().sum::<f32>() / (recon.len() as f32);
        assert!(
            psnr > 14.0,
            "expected synthetic reconstruction PSNR > 14.0 dB, got {psnr:.2} dB (loss {first_loss:.4} -> {last_loss:.4}, recon min={rmin:.3} max={rmax:.3} mean={rmean:.3})"
        );
    }

    #[test]
    fn m92_visual_detail_bank_ttl_capacity_dedup_and_m67_quarantine() {
        let mut bank = VisualDetailBank::new(2, 10);
        let k1 = deterministic_unit_vec(1, 16);
        let k2 = deterministic_unit_vec(2, 16);
        let k3 = deterministic_unit_vec(3, 16);
        let rgb = vec![0.5_f32; 3 * 4 * 4];

        // M67 quarantine: imagined frames are strictly rejected.
        assert!(!bank.store(k1.clone(), rgb.clone(), 0, true, "imagined"));
        assert_eq!(bank.stats().rejected_imagination, 1);
        assert!(bank.is_empty());

        // Real frames accepted; duplicate rejected.
        assert!(bank.store(k1.clone(), rgb.clone(), 1, false, "cam0"));
        assert!(!bank.store(k1.clone(), rgb.clone(), 2, false, "cam0_dup"));
        assert_eq!(bank.stats().rejected_redundant, 1);
        assert_eq!(bank.len(), 1);

        // LRU eviction when exceeding capacity=2.
        assert!(bank.store(k2.clone(), rgb.clone(), 2, false, "cam1"));
        assert!(bank.recall_best(&k1, 3, 0.9).is_some()); // touch k1 so k2 is LRU
        assert!(bank.store(k3.clone(), rgb.clone(), 4, false, "cam2"));
        assert_eq!(bank.len(), 2);
        assert_eq!(bank.stats().evictions, 1);
        assert!(bank.recall_best(&k2, 4, 0.9).is_none());
        assert!(bank.recall_best(&k1, 4, 0.9).is_some());
        assert!(bank.recall_best(&k3, 4, 0.9).is_some());

        // TTL expiry removes stale entries.
        assert_eq!(bank.prune_expired(12), 1); // k1 (created 1, age 11 >= 10)
        assert_eq!(bank.len(), 1);
        assert!(bank.recall_best(&k1, 12, 0.9).is_none());
        assert!(bank.recall_best(&k3, 12, 0.9).is_some());
    }

    #[test]
    fn m92_ref_guided_renderer_forward_sample_and_loss_decreases() {
        let dev = Device::flex().autodiff();
        dev.seed(92);
        let dim = 32usize;
        let mut model = RefGuidedImaginationRenderer::new(dim, &dev);
        let ref_params = model.ref_encoder_num_params();
        assert!(
            ref_params > 1_000_000 && ref_params < 2_500_000,
            "VisualRefEncoder params {ref_params} outside 1.0M-2.5M"
        );

        let mut optim = AdamWConfig::new().init();
        let x1_vec = vec![0.7_f32; 2 * 3 * 32 * 32];
        let x1 = Tensor::<4>::from_data(TensorData::new(x1_vec, [2, 3, 32, 32]), &dev);
        let z_vec = [deterministic_unit_vec(11, dim), deterministic_unit_vec(22, dim)].concat();
        let z = Tensor::<2>::from_data(TensorData::new(z_vec, [2, dim]), &dev);

        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..6u64 {
            let loss = model.rectified_flow_loss_with_ref(x1.clone(), z.clone(), None, 0.3, 0.15, 100 + step);
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first = lv;
            }
            last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(1e-3, model, grads);
        }
        assert!(last.is_finite() && last < first, "expected loss drop: {first:.4} -> {last:.4}");

        let z0 = deterministic_unit_vec(11, dim);
        let ref_img = vec![0.7_f32; 3 * 32 * 32];
        let out_matched = model
            .sample_euler_with_ref(&z0, None, Some(&ref_img), 32, 2, 7, &dev)
            .expect("matched sample");
        let out_dropped = model
            .sample_euler_with_ref(&z0, None, None, 32, 2, 7, &dev)
            .expect("dropped sample");
        assert!(out_matched.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(out_dropped.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn m92_ref_guided_renderer_from_arm_b_preserves_dropped_output() {
        let dev = Device::flex();
        dev.seed(123);
        let dim = 32usize;
        let base = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1PlusSpatialTap, &dev);
        let z = deterministic_unit_vec(5, dim);
        let sp = vec![0.05_f32; IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE];
        let base_out = base
            .sample_euler(&z, Some(&sp), VISION_INPUT_SIZE, 1, 13, &dev)
            .expect("base sample");

        let wrapped = RefGuidedImaginationRenderer::from_arm_b(base, &dev);
        let drop_out = wrapped
            .sample_euler_with_ref(&z, Some(&sp), None, VISION_INPUT_SIZE, 1, 13, &dev)
            .expect("wrapped dropped sample");

        assert_eq!(base_out.len(), drop_out.len());
        let max_diff = base_out
            .iter()
            .zip(drop_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "expected identical dropped output, max_diff={max_diff}");
    }

    #[test]
    fn m94_motion_lora_zero_init_identity_and_under_1mib() {
        let dev = Device::flex();
        dev.seed(94);
        let dim = 512usize;
        let lora = MotionRegimeLoraBank::new(dim, &dev);
        assert_eq!(lora.num_experts(), MOTION_LORA_EXPERTS);
        assert_eq!(lora.rank(), MOTION_LORA_RANK);
        assert!(
            lora.num_params() < 262_144,
            "LoRA params {} exceeded 262144 ceiling",
            lora.num_params()
        );

        let tmp = std::env::temp_dir().join(format!("m94_lora_size_{}.bpk", std::process::id()));
        lora.save_checkpoint(&tmp).expect("save lora");
        let bytes = std::fs::metadata(&tmp).expect("lora metadata").len() as usize;
        let _ = std::fs::remove_file(&tmp);
        assert!(
            bytes < MOTION_LORA_MAX_BYTES,
            "serialized LoRA size {bytes} exceeded 1 MiB"
        );

        let base = RefGuidedImaginationRenderer::new(dim, &dev);
        let z0 = deterministic_unit_vec(11, dim);
        let z1 = deterministic_unit_vec(22, dim);
        let ref_img = vec![0.4_f32; 3 * 32 * 32];
        let out_base = base
            .sample_euler_with_ref(&z1, None, Some(&ref_img), 32, 2, 7, &dev)
            .expect("base sample");
        let out_lora = base
            .sample_euler_with_ref_and_lora(
                Some(&z0),
                &z1,
                None,
                Some(&ref_img),
                Some(&lora),
                None,
                32,
                2,
                7,
                &dev,
            )
            .expect("lora sample");
        let max_diff = out_base
            .iter()
            .zip(out_lora.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "zero-init LoRA should match base within 1e-5, got {max_diff}"
        );
    }

    #[test]
    fn m94_correlated_noise_preserves_variance_and_correlation() {
        let n = 16_384usize;
        let rho = 0.90_f32;
        let e0 = deterministic_randn(n, 101);
        let e1 = correlated_randn_step(&e0, rho, 102);

        let mean = e1.iter().sum::<f32>() / (n as f32);
        let var = e1.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
        let std = var.sqrt();
        let cov = e0
            .iter()
            .zip(e1.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            / (n as f32);
        assert!(mean.abs() < 0.05, "mean drifted: {mean}");
        assert!((std - 1.0).abs() < 0.05, "std drifted: {std}");
        assert!(
            (cov - rho).abs() < 0.05,
            "empirical corr {cov} far from rho {rho}"
        );
    }

    #[test]
    fn m94_rollout_lora_loss_decreases_and_base_weights_frozen() {
        let dev = Device::flex().autodiff();
        dev.seed(940);
        let dim = 32usize;
        let sz = 32usize;
        let base = RefGuidedImaginationRenderer::new(dim, &dev);
        let base_snap_before = base
            .base
            .cond_fc1
            .weight
            .val()
            .try_into_data()
            .expect("read base weight before")
            .try_to_vec::<f32>()
            .expect("vec before");

        let mut lora = MotionRegimeLoraBank::new(dim, &dev);
        let mut optim = AdamWConfig::new().init();
        let prev = Tensor::<4>::from_data(TensorData::new(vec![0.2_f32; 2 * 3 * sz * sz], [2, 3, sz, sz]), &dev);
        let next = Tensor::<4>::from_data(TensorData::new(vec![0.8_f32; 2 * 3 * sz * sz], [2, 3, sz, sz]), &dev);
        let z_prev = Tensor::<2>::from_data(
            TensorData::new([deterministic_unit_vec(1, dim), deterministic_unit_vec(2, dim)].concat(), [2, dim]),
            &dev,
        );
        let z_next = Tensor::<2>::from_data(
            TensorData::new([deterministic_unit_vec(3, dim), deterministic_unit_vec(4, dim)].concat(), [2, dim]),
            &dev,
        );

        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..4u64 {
            let loss = base.rectified_flow_rollout_lora_loss(
                prev.clone(),
                next.clone(),
                z_prev.clone(),
                z_next.clone(),
                &lora,
                0.0,
                0.01,
                2.0,
                500 + step,
            );
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first = lv;
            }
            last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &lora);
            lora = optim.step(5e-3, lora, grads);
        }
        assert!(
            last.is_finite() && last < first,
            "expected LoRA loss drop: {first:.4} -> {last:.4}"
        );

        let base_snap_after = base
            .base
            .cond_fc1
            .weight
            .val()
            .try_into_data()
            .expect("read base weight after")
            .try_to_vec::<f32>()
            .expect("vec after");
        assert_eq!(base_snap_before, base_snap_after, "base weights must stay frozen");
    }

    #[test]
    fn m94_dynamic_static_metrics_distinguish_copy_vs_flicker() {
        let area = 16usize;
        let mut prev_gt = vec![0.2_f32; 3 * area];
        let mut curr_gt = vec![0.2_f32; 3 * area];
        // Make first 4 pixels move strongly.
        for c in 0..3 {
            for p in 0..4 {
                curr_gt[c * area + p] = 0.9;
            }
        }
        let copy_metrics = compute_dynamic_static_metrics(
            &prev_gt,
            &curr_gt,
            &prev_gt,
            &prev_gt,
            DYNAMIC_MASK_THRESHOLD,
        );
        assert_eq!(copy_metrics.static_flicker_l1, 0.0);
        assert!(copy_metrics.dynamic_motion_err > 0.5);
        assert!((copy_metrics.dynamic_pixel_frac - 0.25).abs() < 1e-4);

        // True motion matches ground truth exactly.
        let true_metrics = compute_dynamic_static_metrics(
            &prev_gt,
            &curr_gt,
            &prev_gt,
            &curr_gt,
            DYNAMIC_MASK_THRESHOLD,
        );
        assert_eq!(true_metrics.static_flicker_l1, 0.0);
        assert_eq!(true_metrics.dynamic_motion_err, 0.0);
        assert!(true_metrics.dynamic_psnr_db >= 90.0);

        // Flickering background increases static_flicker_l1.
        prev_gt[area - 1] = 0.2;
        let mut flick = curr_gt.clone();
        flick[area - 1] = 0.8;
        let flick_metrics = compute_dynamic_static_metrics(
            &prev_gt,
            &curr_gt,
            &prev_gt,
            &flick,
            DYNAMIC_MASK_THRESHOLD,
        );
        assert!(flick_metrics.static_flicker_l1 > 0.0);
        assert_eq!(flick_metrics.dynamic_motion_err, 0.0);
    }
}
