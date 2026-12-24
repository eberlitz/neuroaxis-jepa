//! Milestone 119 (`BRAIN-8`): Multi-Encoder Fusion Hygiene (`RMSNorm` + `α_k`,
//! Branch Dropout & `z_shared`/`z_private` Factorization).
//!
//! As specialized Vision, Audio, and Text encoders feed the shared `512d` hub,
//! mismatched encoder norms, single-stream dominance, and conflating cross-modal
//! meaning with modality-private detail hurt robustness and alignment.
//!
//! This module provides:
//! 1. Per-encoder `RMSNorm` + learnable positive scalar gain `α_k` at the adapter boundary.
//! 2. Branch dropout (`p ∈ [0.15, 0.25]`) during adapter training, guaranteeing at least
//!    one active present stream per sample so no single encoder dominates or collapses
//!    missing-modality inference.
//! 3. Decorrelated `z_shared` (`512d`) vs `z_private` (`128d`) factorization paired with
//!    isotropic `SIGReg` (`crate::world_model::compute_sigreg_loss`) and a private-residual
//!    reconstruction head so `z_private` retains genuine spatial/phonetic/lexical detail.
//! 4. Zero-stall CPU fast-path [`HostFusionHygieneCache`] for wake-time `CognitiveEngine`.

use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{DEFAULT_CONCEPT_DIM, ModalityId, l2_norm, l2_normalize};
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::world_model::compute_sigreg_loss;

pub const FUSION_HYGIENE_CKPT_BASENAME: &str = "fusion_hygiene_512d.bpk";
pub const FUSION_HYGIENE_META_BASENAME: &str = "fusion_hygiene_512d.meta.json";

pub const STREAM_VISION: usize = 0;
pub const STREAM_AUDIO: usize = 1;
pub const STREAM_TEXT: usize = 2;
pub const DEFAULT_NUM_STREAMS: usize = 3;
pub const DEFAULT_PRIVATE_DIM: usize = 128;
pub const DEFAULT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_ALPHA_MIN: f32 = 0.05;
pub const DEFAULT_ALPHA_MAX: f32 = 8.0;
pub const DEFAULT_RMS_EPS: f32 = 1e-6;

/// Maps a [`ModalityId`] to its canonical fusion stream index (`0=Vision, 1=Audio, 2=Text`).
pub fn stream_index_for_modality(modality: &ModalityId) -> usize {
    if *modality == ModalityId::vision() {
        STREAM_VISION
    } else if *modality == ModalityId::audio() {
        STREAM_AUDIO
    } else if *modality == ModalityId::text() || *modality == ModalityId::inner_voice() {
        STREAM_TEXT
    } else {
        let s = modality.as_str();
        if s.contains("vis") || s.contains("img") || s.contains("cam") || s.contains("video") {
            STREAM_VISION
        } else if s.contains("aud") || s.contains("speech") || s.contains("voice") || s.contains("mic") {
            STREAM_AUDIO
        } else {
            STREAM_TEXT
        }
    }
}

/// Computes `softplus(raw) + DEFAULT_ALPHA_MIN`, clamped to `[DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX]`.
pub fn alpha_from_raw(raw: f32) -> f32 {
    let sp = if raw > 20.0 {
        raw
    } else if raw < -20.0 {
        raw.exp()
    } else {
        (1.0 + raw.exp()).ln()
    };
    (sp + DEFAULT_ALPHA_MIN).clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX)
}

/// Inverse of [`alpha_from_raw`] for initializing `alpha_raw` so `alpha_k == target` at init.
pub fn raw_from_alpha(target: f32) -> f32 {
    let shifted = (target - DEFAULT_ALPHA_MIN).max(1e-4);
    if shifted > 20.0 {
        shifted
    } else {
        (shifted.exp() - 1.0).max(1e-6).ln()
    }
}

/// CPU per-vector RMS normalization: `x_i / sqrt(mean(x^2) + eps)`.
pub fn rms_normalize_slice(v: &[f32], eps: f32) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let mean_sq: f32 = v.iter().map(|&x| x * x).sum::<f32>() / (v.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps.max(1e-12)).sqrt();
    v.iter().map(|&x| x * inv_rms).collect()
}

/// CPU per-vector RMS normalization followed by positive scalar gain `alpha_k`.
pub fn rms_normalize_with_alpha(v: &[f32], alpha: f32, eps: f32) -> Vec<f32> {
    let gain = alpha.clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX);
    let mut out = rms_normalize_slice(v, eps);
    for x in &mut out {
        *x *= gain;
    }
    out
}

/// Burn tensor RMS normalization over the last dimension (`[B, D] -> [B, D]`).
pub fn rms_normalize_tensor(x: Tensor<2>, eps: f32) -> Tensor<2> {
    let rms = x
        .clone()
        .square()
        .mean_dim(1)
        .add_scalar(eps.max(1e-12))
        .sqrt();
    x / rms
}

/// Configuration for [`FusionHygieneAdapter`] and its training/eval pipeline (`M119`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusionHygieneConfig {
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default = "default_private_dim")]
    pub private_dim: usize,
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    #[serde(default = "default_num_streams")]
    pub num_streams: usize,
    #[serde(default = "default_branch_dropout_p")]
    pub branch_dropout_p: f32,
    #[serde(default = "default_residual_scale")]
    pub residual_scale: f32,
    #[serde(default = "default_eps")]
    pub eps: f32,
    #[serde(default = "default_lambda_align")]
    pub lambda_align: f32,
    #[serde(default = "default_lambda_anchor")]
    pub lambda_anchor: f32,
    #[serde(default = "default_lambda_decorr")]
    pub lambda_decorr: f32,
    #[serde(default = "default_lambda_private_recon")]
    pub lambda_private_recon: f32,
    #[serde(default = "default_lambda_sigreg")]
    pub lambda_sigreg: f32,
    #[serde(default = "default_sigreg_slices")]
    pub sigreg_slices: usize,
}

fn default_dim() -> usize {
    DEFAULT_CONCEPT_DIM
}
fn default_private_dim() -> usize {
    DEFAULT_PRIVATE_DIM
}
fn default_hidden_dim() -> usize {
    DEFAULT_HIDDEN_DIM
}
fn default_num_streams() -> usize {
    DEFAULT_NUM_STREAMS
}
fn default_branch_dropout_p() -> f32 {
    0.20
}
fn default_residual_scale() -> f32 {
    0.25
}
fn default_eps() -> f32 {
    DEFAULT_RMS_EPS
}
fn default_lambda_align() -> f32 {
    1.0
}
fn default_lambda_anchor() -> f32 {
    1.0
}
fn default_lambda_decorr() -> f32 {
    25.0
}
fn default_lambda_private_recon() -> f32 {
    0.5
}
fn default_lambda_sigreg() -> f32 {
    0.05
}
fn default_sigreg_slices() -> usize {
    16
}

impl Default for FusionHygieneConfig {
    fn default() -> Self {
        Self {
            dim: default_dim(),
            private_dim: default_private_dim(),
            hidden_dim: default_hidden_dim(),
            num_streams: default_num_streams(),
            branch_dropout_p: default_branch_dropout_p(),
            residual_scale: default_residual_scale(),
            eps: default_eps(),
            lambda_align: default_lambda_align(),
            lambda_anchor: default_lambda_anchor(),
            lambda_decorr: default_lambda_decorr(),
            lambda_private_recon: default_lambda_private_recon(),
            lambda_sigreg: default_lambda_sigreg(),
            sigreg_slices: default_sigreg_slices(),
        }
    }
}

/// Sidecar metadata saved next to `fusion_hygiene_512d.bpk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusionHygieneMeta {
    pub config: FusionHygieneConfig,
    pub alpha_gains: Vec<f32>,
    #[serde(default)]
    pub epochs: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub best_val_loss: f32,
    #[serde(default)]
    pub param_count: usize,
    #[serde(default)]
    pub stream_names: Vec<String>,
}

/// Output of CPU [`HostFusionHygieneCache::fuse_streams`].
#[derive(Debug, Clone)]
pub struct FusionHygieneOutput {
    pub z_shared: Vec<f32>,
    pub z_privates: Vec<(usize, Vec<f32>)>,
    pub active_gains: Vec<f32>,
}

/// Output of Burn [`FusionHygieneAdapter::forward_streams`].
#[derive(Debug)]
pub struct FusionHygieneForward {
    pub z_shared: Tensor<2>,
    pub z_privates: Vec<Option<Tensor<2>>>,
    pub x_norms: Vec<Option<Tensor<2>>>,
}

/// Breakdown of M119 fusion hygiene training losses.
#[derive(Debug, Clone, Copy, Default)]
pub struct FusionHygieneLossBreakdown {
    pub total: f32,
    pub align: f32,
    pub anchor: f32,
    pub decorr: f32,
    pub private_recon: f32,
    pub sigreg: f32,
}

/// Compact (`~1.1M` params / `~4.5 MiB` FP32) multi-encoder fusion hygiene module (`M119`).
#[derive(Module, Debug)]
pub struct FusionHygieneAdapter {
    pub alpha_raw: Param<Tensor<1>>,
    pub shared_fc1: Linear,
    pub shared_fc2: Linear,
    pub private_enc: Linear,
    pub private_dec: Linear,
    pub dim: usize,
    pub private_dim: usize,
    pub hidden_dim: usize,
    pub num_streams: usize,
    pub residual_scale: f32,
    pub eps: f32,
}

impl FusionHygieneAdapter {
    /// Creates a new [`FusionHygieneAdapter`] with `alpha_k == 1.0` and zero-initialized
    /// `shared_fc2` so `z_shared` matches exact L2-normalized hygienic fusion at init.
    pub fn new(cfg: &FusionHygieneConfig, device: &Device) -> Self {
        let k = cfg.num_streams.max(1);
        let init_raw = raw_from_alpha(1.0);
        let alpha_raw = Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(vec![init_raw; k], [k]),
            device,
        ));
        let shared_fc1 = LinearConfig::new(cfg.dim, cfg.hidden_dim)
            .with_initializer(Initializer::KaimingUniform {
                gain: 1.0,
                fan_out_only: false,
            })
            .init(device);
        let shared_fc2 = LinearConfig::new(cfg.hidden_dim, cfg.dim)
            .with_initializer(Initializer::Zeros)
            .init(device);
        let private_enc = LinearConfig::new(cfg.dim, cfg.private_dim)
            .with_initializer(Initializer::KaimingUniform {
                gain: 1.0,
                fan_out_only: false,
            })
            .init(device);
        let private_dec = LinearConfig::new(cfg.private_dim, cfg.dim)
            .with_initializer(Initializer::KaimingUniform {
                gain: 1.0,
                fan_out_only: false,
            })
            .init(device);
        Self {
            alpha_raw,
            shared_fc1,
            shared_fc2,
            private_enc,
            private_dec,
            dim: cfg.dim,
            private_dim: cfg.private_dim,
            hidden_dim: cfg.hidden_dim,
            num_streams: k,
            residual_scale: cfg.residual_scale,
            eps: cfg.eps,
        }
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Computes positive bounded scalar gains `α_k = softplus(alpha_raw_k) + 0.05` (`[K]`).
    pub fn alpha_gains_tensor(&self) -> Tensor<1> {
        activation::softplus(self.alpha_raw.val(), 1.0)
            .add_scalar(DEFAULT_ALPHA_MIN)
            .clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX)
    }

    /// Forward pass fusing optional streams (`[B, D]`) with optional binary `active_mask` (`[B, K]`).
    ///
    /// Applies per-stream `RMSNorm(x_k) * α_k`, masked weighted fusion, residual shared projection,
    /// and per-stream `z_private_k = private_enc(RMSNorm(x_k))`.
    pub fn forward_streams(
        &self,
        streams: &[Option<Tensor<2>>],
        active_mask: Option<&Tensor<2>>,
        device: &Device,
    ) -> Result<FusionHygieneForward, WorkspaceError> {
        let mut batch_size: Option<usize> = None;
        for s in streams.iter().flatten() {
            let [b, d] = s.dims();
            if d != self.dim {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "FusionHygieneAdapter expected dim {}, got {d}",
                    self.dim
                )));
            }
            if let Some(prev_b) = batch_size {
                if prev_b != b {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "FusionHygieneAdapter batch mismatch: {prev_b} vs {b}"
                    )));
                }
            } else {
                batch_size = Some(b);
            }
        }
        let b = batch_size.ok_or_else(|| {
            WorkspaceError::InvalidConfig("FusionHygieneAdapter received zero present streams".into())
        })?;

        let alphas = self.alpha_gains_tensor(); // [K]
        let mut sum_vec = Tensor::<2>::zeros([b, self.dim], device);
        let mut sum_weight = Tensor::<2>::zeros([b, 1], device);
        let mut x_norms: Vec<Option<Tensor<2>>> = Vec::with_capacity(streams.len());

        for (k, opt_x) in streams.iter().enumerate() {
            let Some(x) = opt_x else {
                x_norms.push(None);
                continue;
            };
            let idx = k.min(self.num_streams.saturating_sub(1));
            let alpha_k = alphas.clone().narrow(0, idx, 1).unsqueeze_dim::<2>(0); // [1, 1]
            let x_norm = rms_normalize_tensor(x.clone(), self.eps);
            let gate = match active_mask {
                Some(mask) => mask.clone().slice([0..b, k..k + 1]), // [B, 1]
                None => Tensor::<2>::ones([b, 1], device),
            };
            let eff_w = gate * alpha_k; // [B, 1]
            sum_vec = sum_vec + x_norm.clone() * eff_w.clone();
            sum_weight = sum_weight + eff_w;
            x_norms.push(Some(x_norm));
        }

        let fused = sum_vec / sum_weight.clamp_min(1e-6);
        let h = activation::gelu(self.shared_fc1.forward(fused.clone()));
        let delta = self.shared_fc2.forward(h);
        let z_shared = l2_normalize_rows(fused + delta.mul_scalar(self.residual_scale), self.dim);

        // Feed the orthogonal modality-private residual `x_norm - (x_norm · z_shared_det) * z_shared_det`
        // into `private_enc` so `z_private` structurally excludes `z_shared` energy (`M119` v2).
        let z_det = z_shared.clone().detach();
        let mut z_privates: Vec<Option<Tensor<2>>> = Vec::with_capacity(streams.len());
        for opt_xn in &x_norms {
            if let Some(x_norm) = opt_xn {
                let dot = (x_norm.clone() * z_det.clone()).sum_dim(1); // [B, 1]
                let x_res = x_norm.clone() - z_det.clone() * dot;
                z_privates.push(Some(self.private_enc.forward(x_res)));
            } else {
                z_privates.push(None);
            }
        }

        Ok(FusionHygieneForward {
            z_shared,
            z_privates,
            x_norms,
        })
    }

    /// Reconstructs modality-private residual `x_norm - proj(x_norm, z_shared)` from `z_private`.
    pub fn decode_private(&self, z_private: Tensor<2>) -> Tensor<2> {
        self.private_dec.forward(z_private)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }

    /// Builds a [`FusionHygieneMeta`] snapshot from the current module weights.
    pub fn build_meta(
        &self,
        cfg: &FusionHygieneConfig,
        epochs: usize,
        seed: u64,
        best_val_loss: f32,
    ) -> Result<FusionHygieneMeta, WorkspaceError> {
        let alpha_gains = self
            .alpha_gains_tensor()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(FusionHygieneMeta {
            config: cfg.clone(),
            alpha_gains,
            epochs,
            seed,
            best_val_loss,
            param_count: self.param_count(),
            stream_names: vec!["vision".into(), "audio".into(), "text".into()],
        })
    }
}

/// Samples a deterministic branch-dropout mask (`[batch_size * num_streams]` row-major `0.0/1.0`)
/// over `present_mask`. Guarantees at least one present stream survives for every row.
pub fn sample_branch_dropout_mask(
    present_mask: &[f32],
    batch_size: usize,
    num_streams: usize,
    dropout_p: f32,
    seed: u64,
) -> Vec<f32> {
    let p = dropout_p.clamp(0.0, 0.95);
    let mut out = vec![0.0f32; batch_size * num_streams];
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    let mut next_u01 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = z ^ (z >> 31);
        ((z >> 40) as f32) / ((1u64 << 24) as f32)
    };

    for row in 0..batch_size {
        let base = row * num_streams;
        let mut present_indices = Vec::with_capacity(num_streams);
        let mut active_count = 0usize;
        for k in 0..num_streams {
            if present_mask[base + k] > 0.5 {
                present_indices.push(k);
                let keep = p <= 0.0 || next_u01() >= p;
                if keep {
                    out[base + k] = 1.0;
                    active_count += 1;
                }
            }
        }
        if active_count == 0 && !present_indices.is_empty() {
            let pick = (next_u01() * (present_indices.len() as f32)) as usize;
            let k = present_indices[pick.min(present_indices.len() - 1)];
            out[base + k] = 1.0;
        }
    }
    out
}

/// Squared Frobenius norm of batch cross-covariance between column-centered `z_shared` (`[B, D]`)
/// and `z_private` (`[B, P]`), normalized by `D * P`.
pub fn cross_covariance_decorr_loss(z_shared: Tensor<2>, z_private: Tensor<2>) -> Tensor<1> {
    let [b, _d] = z_shared.dims();
    if b <= 1 {
        return Tensor::<1>::zeros([1], &z_shared.device());
    }
    let s_mean = z_shared.clone().mean_dim(0);
    let p_mean = z_private.clone().mean_dim(0);
    let s_c = z_shared - s_mean;
    let p_c = z_private - p_mean;

    // Normalize each dimension to unit RMS across the batch so decorr measures correlation^2.
    let s_std = s_c
        .clone()
        .square()
        .mean_dim(0)
        .add_scalar(1e-6)
        .sqrt();
    let p_std = p_c
        .clone()
        .square()
        .mean_dim(0)
        .add_scalar(1e-6)
        .sqrt();
    let s_n = s_c / s_std;
    let p_n = p_c / p_std;

    let cov = s_n.transpose().matmul(p_n).div_scalar(b as f32);
    cov.square().mean()
}

/// Computes the full M119 fusion hygiene loss on a paired multi-stream batch.
///
/// - `streams`: per-stream optional `[B, D]` input tensors.
/// - `anchor_hub`: `[B, D]` L2-normalized target hub vector (keeps `512d` geometry anchored).
/// - `present_mask`: `[B, K]` binary mask of actually present streams in the batch.
/// - `dropout_mask`: `[B, K]` binary mask after branch dropout (always `>= 1` active per row).
#[allow(clippy::too_many_arguments)]
pub fn compute_fusion_hygiene_loss(
    model: &FusionHygieneAdapter,
    cfg: &FusionHygieneConfig,
    streams: &[Option<Tensor<2>>],
    anchor_hub: &Tensor<2>,
    present_mask: &Tensor<2>,
    dropout_mask: &Tensor<2>,
    step_seed: u64,
    device: &Device,
) -> Result<(Tensor<1>, FusionHygieneLossBreakdown), WorkspaceError> {
    let fwd_drop = model.forward_streams(streams, Some(dropout_mask), device)?;
    let fwd_full = model.forward_streams(streams, Some(present_mask), device)?;

    let [b, d] = fwd_drop.z_shared.dims();
    let anchor_norm = l2_normalize_rows(anchor_hub.clone(), d);

    // 1. Anchor retention (prevents hub geometry drift).
    let cos_anchor = (fwd_drop.z_shared.clone() * anchor_norm.clone()).sum_dim(1);
    let loss_anchor = cos_anchor.mul_scalar(-1.0).add_scalar(1.0).mean();

    // 2. Missing-modality consistency: dropped view matches full-stream view (stop-grad teacher).
    let z_teacher = fwd_full.z_shared.clone().detach();
    let cos_align = (fwd_drop.z_shared.clone() * z_teacher).sum_dim(1);
    let loss_align = cos_align.mul_scalar(-1.0).add_scalar(1.0).mean();

    // 3. Shared/Private decorrelation + private residual reconstruction.
    let mut decorr_acc = Tensor::<1>::zeros([1], device);
    let mut recon_acc = Tensor::<1>::zeros([1], device);
    let mut stream_count = 0usize;
    let mut first_zp: Option<Tensor<2>> = None;

    for (k, (opt_x, opt_zp)) in fwd_full
        .x_norms
        .iter()
        .zip(fwd_full.z_privates.iter())
        .enumerate()
    {
        if let (Some(x_norm), Some(zp)) = (opt_x, opt_zp) {
            let dec_k = cross_covariance_decorr_loss(fwd_drop.z_shared.clone(), zp.clone());
            // Weight each sample by stream presence so absent rows don't bias reconstruction.
            let m_k = present_mask.clone().slice([0..b, k..k + 1]); // [B, 1]
            let z_det = fwd_full.z_shared.clone().detach();
            // Project out z_shared from RMS-normalized x_norm along unit z_shared direction.
            let dot = (x_norm.clone() * z_det.clone()).sum_dim(1); // [B, 1]
            let residual = x_norm.clone() - z_det * dot;
            let pred_res = model.decode_private(zp.clone());
            let mse_row = (pred_res - residual).square().mean_dim(1); // [B, 1]
            let masked_mse = (mse_row * m_k.clone()).sum() / m_k.sum().clamp_min(1.0);

            decorr_acc = decorr_acc + dec_k;
            recon_acc = recon_acc + masked_mse;
            if first_zp.is_none() {
                first_zp = Some(zp.clone());
            }
            stream_count += 1;
        }
    }
    let inv_cnt = 1.0 / (stream_count.max(1) as f32);
    let loss_decorr = decorr_acc.mul_scalar(inv_cnt);
    let loss_private_recon = recon_acc.mul_scalar(inv_cnt);

    // 4. Isotropic SIGReg on z_shared (+ first private stream when available) to avoid collapse.
    let mut loss_sigreg = compute_sigreg_loss(
        fwd_drop.z_shared.clone(),
        cfg.sigreg_slices,
        step_seed.wrapping_mul(17).wrapping_add(1),
    );
    if let Some(zp) = first_zp {
        loss_sigreg = (loss_sigreg
            + compute_sigreg_loss(
                zp,
                cfg.sigreg_slices,
                step_seed.wrapping_mul(31).wrapping_add(7),
            ))
        .mul_scalar(0.5);
    }

    // Gentle balance regularizer keeping `alpha_k` near 1.0 on already-RMS-normalized streams.
    let alpha_reg = model
        .alpha_gains_tensor()
        .sub_scalar(1.0)
        .square()
        .mean()
        .mul_scalar(0.05);

    let total = loss_align.clone().mul_scalar(cfg.lambda_align)
        + loss_anchor.clone().mul_scalar(cfg.lambda_anchor)
        + loss_decorr.clone().mul_scalar(cfg.lambda_decorr)
        + loss_private_recon.clone().mul_scalar(cfg.lambda_private_recon)
        + loss_sigreg.clone().mul_scalar(cfg.lambda_sigreg)
        + alpha_reg;

    let read_s = |t: &Tensor<1>| -> f32 {
        t.clone()
            .try_into_data()
            .ok()
            .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0)
    };
    let breakdown = FusionHygieneLossBreakdown {
        total: read_s(&total),
        align: read_s(&loss_align),
        anchor: read_s(&loss_anchor),
        decorr: read_s(&loss_decorr),
        private_recon: read_s(&loss_private_recon),
        sigreg: read_s(&loss_sigreg),
    };
    Ok((total, breakdown))
}

fn linear_cpu(x: &[f32], w: &[f32], b: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = b.to_vec();
    for (i, &xi) in x.iter().enumerate().take(in_dim) {
        if xi.abs() <= 1e-8 {
            continue;
        }
        let row = &w[i * out_dim..(i + 1) * out_dim];
        for (dst, &wij) in out.iter_mut().zip(row.iter()) {
            *dst += xi * wij;
        }
    }
    out
}

fn exact_erf(z: f32) -> f32 {
    let sign = if z < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let az = f64::from(z.abs());
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-az * az).exp();
    (sign * y) as f32
}

fn exact_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + exact_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Zero-stall CPU fast-path cache extracted from [`FusionHygieneAdapter`] for wake-time inference.
#[derive(Debug, Clone)]
pub struct HostFusionHygieneCache {
    pub dim: usize,
    pub private_dim: usize,
    pub hidden_dim: usize,
    pub num_streams: usize,
    pub residual_scale: f32,
    pub eps: f32,
    pub alpha_gains: Vec<f32>,
    shared_fc1_w: Vec<f32>,
    shared_fc1_b: Vec<f32>,
    shared_fc2_w: Vec<f32>,
    shared_fc2_b: Vec<f32>,
    private_enc_w: Vec<f32>,
    private_enc_b: Vec<f32>,
    private_dec_w: Vec<f32>,
    private_dec_b: Vec<f32>,
}

impl HostFusionHygieneCache {
    /// Extracts all weights in one readback from a [`FusionHygieneAdapter`].
    pub fn from_module(adapter: &FusionHygieneAdapter) -> Result<Self, WorkspaceError> {
        let d = adapter.dim;
        let h = adapter.hidden_dim;
        let p = adapter.private_dim;
        let k = adapter.num_streams;
        let dev = adapter.alpha_raw.val().device();

        let read_vec = |t: Tensor<1>| -> Result<Vec<f32>, WorkspaceError> {
            t.try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
        };
        let bias_or_zero = |opt: Option<&Param<Tensor<1>>>, len: usize| -> Tensor<1> {
            opt.map(|b| b.val().reshape([len]))
                .unwrap_or_else(|| Tensor::<1>::zeros([len], &dev))
        };

        let alpha_gains = read_vec(adapter.alpha_gains_tensor().reshape([k]))?;
        let shared_fc1_w = read_vec(adapter.shared_fc1.weight.val().reshape([d * h]))?;
        let shared_fc1_b = read_vec(bias_or_zero(adapter.shared_fc1.bias.as_ref(), h))?;
        let shared_fc2_w = read_vec(adapter.shared_fc2.weight.val().reshape([h * d]))?;
        let shared_fc2_b = read_vec(bias_or_zero(adapter.shared_fc2.bias.as_ref(), d))?;
        let private_enc_w = read_vec(adapter.private_enc.weight.val().reshape([d * p]))?;
        let private_enc_b = read_vec(bias_or_zero(adapter.private_enc.bias.as_ref(), p))?;
        let private_dec_w = read_vec(adapter.private_dec.weight.val().reshape([p * d]))?;
        let private_dec_b = read_vec(bias_or_zero(adapter.private_dec.bias.as_ref(), d))?;

        Ok(Self {
            dim: d,
            private_dim: p,
            hidden_dim: h,
            num_streams: k,
            residual_scale: adapter.residual_scale,
            eps: adapter.eps,
            alpha_gains,
            shared_fc1_w,
            shared_fc1_b,
            shared_fc2_w,
            shared_fc2_b,
            private_enc_w,
            private_enc_b,
            private_dec_w,
            private_dec_b,
        })
    }

    /// Loads `fusion_hygiene_512d.bpk` + `.meta.json` from `ckpt_dir` (or treats `ckpt_dir`
    /// as a direct `.bpk` file path if it ends with `.bpk`).
    pub fn load_from_checkpoint(
        ckpt_dir_or_file: &Path,
        device: &Device,
    ) -> Result<Option<Self>, WorkspaceError> {
        let (ckpt_path, meta_path) = if ckpt_dir_or_file.is_file() {
            let meta = ckpt_dir_or_file.with_extension("meta.json");
            (ckpt_dir_or_file.to_path_buf(), meta)
        } else {
            (
                ckpt_dir_or_file.join(FUSION_HYGIENE_CKPT_BASENAME),
                ckpt_dir_or_file.join(FUSION_HYGIENE_META_BASENAME),
            )
        };
        if !ckpt_path.is_file() {
            return Ok(None);
        }
        let cfg = if meta_path.is_file() {
            let raw = fs::read_to_string(&meta_path)
                .map_err(|e| WorkspaceError::Store(format!("read fusion hygiene meta: {e}")))?;
            let meta: FusionHygieneMeta = serde_json::from_str(&raw)
                .map_err(|e| WorkspaceError::Store(format!("parse fusion hygiene meta: {e}")))?;
            meta.config
        } else {
            FusionHygieneConfig::default()
        };
        let infer_dev = device.clone().without_autodiff();
        let module = FusionHygieneAdapter::new(&cfg, &infer_dev)
            .load_checkpoint(&ckpt_path)?
            .valid()
            .to_device(&infer_dev);
        Self::from_module(&module).map(Some)
    }

    /// Returns the learned scalar gain `α_k` for `stream_idx`.
    pub fn alpha_for(&self, stream_idx: usize) -> f32 {
        let idx = stream_idx.min(self.alpha_gains.len().saturating_sub(1));
        self.alpha_gains
            .get(idx)
            .copied()
            .unwrap_or(1.0)
            .clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX)
    }

    /// Applies boundary `RMSNorm(v) * α_k` for `stream_idx`.
    pub fn normalize_stream(&self, stream_idx: usize, v: &[f32]) -> Vec<f32> {
        rms_normalize_with_alpha(v, self.alpha_for(stream_idx), self.eps)
    }

    /// Encodes a single RMS-normalized stream into its `z_private` subspace (`[private_dim]`).
    pub fn encode_private_from_norm(&self, x_norm: &[f32]) -> Vec<f32> {
        linear_cpu(
            x_norm,
            &self.private_enc_w,
            &self.private_enc_b,
            self.dim,
            self.private_dim,
        )
    }

    /// Reconstructs modality-private residual (`[dim]`) from `z_private`.
    pub fn decode_private(&self, z_private: &[f32]) -> Vec<f32> {
        linear_cpu(
            z_private,
            &self.private_dec_w,
            &self.private_dec_b,
            self.private_dim,
            self.dim,
        )
    }

    /// Fuses active `(stream_idx, vec)` pairs using `RMSNorm + α_k`, shared residual projection,
    /// and orthogonal-residual `z_private` factorization on CPU.
    pub fn fuse_streams(&self, streams: &[(usize, &[f32])]) -> FusionHygieneOutput {
        let mut fused = vec![0.0f32; self.dim];
        let mut weight_sum = 0.0f32;
        let mut norm_streams: Vec<(usize, Vec<f32>)> = Vec::with_capacity(streams.len());
        let mut active_gains = Vec::with_capacity(streams.len());

        for &(k, raw) in streams {
            if raw.len() != self.dim || l2_norm(raw) <= 1e-8 {
                continue;
            }
            let x_norm = rms_normalize_slice(raw, self.eps);
            let alpha = self.alpha_for(k);
            for (dst, &xn) in fused.iter_mut().zip(x_norm.iter()) {
                *dst += xn * alpha;
            }
            weight_sum += alpha;
            norm_streams.push((k, x_norm));
            active_gains.push(alpha);
        }

        if weight_sum <= 1e-8 {
            return FusionHygieneOutput {
                z_shared: vec![0.0f32; self.dim],
                z_privates: Vec::new(),
                active_gains,
            };
        }
        for v in &mut fused {
            *v /= weight_sum;
        }
        let mut h = linear_cpu(
            &fused,
            &self.shared_fc1_w,
            &self.shared_fc1_b,
            self.dim,
            self.hidden_dim,
        );
        for v in &mut h {
            *v = exact_gelu(*v);
        }
        let delta = linear_cpu(
            &h,
            &self.shared_fc2_w,
            &self.shared_fc2_b,
            self.hidden_dim,
            self.dim,
        );
        for (dst, &d) in fused.iter_mut().zip(delta.iter()) {
            *dst += self.residual_scale * d;
        }
        let z_shared = l2_normalize(&fused);
        let mut z_privates = Vec::with_capacity(norm_streams.len());
        for (k, x_norm) in &norm_streams {
            let dot: f32 = x_norm.iter().zip(z_shared.iter()).map(|(&a, &b)| a * b).sum();
            let x_res: Vec<f32> = x_norm
                .iter()
                .zip(z_shared.iter())
                .map(|(&a, &b)| a - dot * b)
                .collect();
            z_privates.push((*k, self.encode_private_from_norm(&x_res)));
        }
        FusionHygieneOutput {
            z_shared,
            z_privates,
            active_gains,
        }
    }
}

/// Deterministic fallback hygienic fusion (`RMSNorm` with `α = 1.0`, L2-normalized output)
/// used when no trained [`HostFusionHygieneCache`] checkpoint is loaded.
pub fn fuse_streams_default(streams: &[&[f32]], dim: usize) -> Vec<f32> {
    let mut fused = vec![0.0f32; dim];
    let mut count = 0usize;
    for s in streams {
        if s.len() != dim || l2_norm(s) <= 1e-8 {
            continue;
        }
        let xn = rms_normalize_slice(s, DEFAULT_RMS_EPS);
        for (dst, &v) in fused.iter_mut().zip(xn.iter()) {
            *dst += v;
        }
        count += 1;
    }
    if count == 0 {
        return vec![0.0f32; dim];
    }
    let inv = 1.0 / (count as f32);
    for v in &mut fused {
        *v *= inv;
    }
    l2_normalize(&fused)
}

/// Computes mean absolute Pearson correlation between columns of `z_shared` (`[N, D]`)
/// and `z_private` (`[N, P]`) for diagnostic reporting (`bench m119`).
pub fn mean_abs_cross_corr(
    z_shared: &[Vec<f32>],
    z_private: &[Vec<f32>],
) -> (f32, f32) {
    let n = z_shared.len().min(z_private.len());
    if n <= 1 {
        return (0.0, 0.0);
    }
    let d = z_shared[0].len();
    let p = z_private[0].len();
    if d == 0 || p == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f32;

    let mut s_mean = vec![0.0f32; d];
    let mut p_mean = vec![0.0f32; p];
    for i in 0..n {
        for (m, &v) in s_mean.iter_mut().zip(z_shared[i].iter()) {
            *m += v;
        }
        for (m, &v) in p_mean.iter_mut().zip(z_private[i].iter()) {
            *m += v;
        }
    }
    for m in &mut s_mean {
        *m /= nf;
    }
    for m in &mut p_mean {
        *m /= nf;
    }

    let mut s_var = vec![0.0f32; d];
    let mut p_var = vec![0.0f32; p];
    for i in 0..n {
        for j in 0..d {
            let dv = z_shared[i][j] - s_mean[j];
            s_var[j] += dv * dv;
        }
        for j in 0..p {
            let dv = z_private[i][j] - p_mean[j];
            p_var[j] += dv * dv;
        }
    }
    let s_std: Vec<f32> = s_var.iter().map(|&v| (v / nf + 1e-8).sqrt()).collect();
    let p_std: Vec<f32> = p_var.iter().map(|&v| (v / nf + 1e-8).sqrt()).collect();

    let mut abs_sum = 0.0f64;
    let mut frob_sq = 0.0f64;
    let mut pairs = 0usize;
    for j in 0..d {
        for k in 0..p {
            let mut cov = 0.0f32;
            for i in 0..n {
                cov += (z_shared[i][j] - s_mean[j]) * (z_private[i][k] - p_mean[k]);
            }
            let corr = (cov / nf) / (s_std[j] * p_std[k]);
            if corr.is_finite() {
                abs_sum += f64::from(corr.abs());
                frob_sq += f64::from(corr * corr);
                pairs += 1;
            }
        }
    }
    if pairs == 0 {
        return (0.0, 0.0);
    }
    ((abs_sum / (pairs as f64)) as f32, frob_sq.sqrt() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamWConfig, GradientsParams};
    use neuroaxis_core::cosine_similarity;

    #[test]
    fn m119_rmsnorm_alpha_equalizes_mismatched_encoder_norms() {
        let base_a: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin()).collect();
        let base_b: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.29).cos()).collect();
        let scaled_a: Vec<f32> = base_a.iter().map(|&v| v * 10.0).collect();

        let naive_base = l2_normalize(
            &base_a
                .iter()
                .zip(base_b.iter())
                .map(|(&a, &b)| a + b)
                .collect::<Vec<_>>(),
        );
        let naive_skew = l2_normalize(
            &scaled_a
                .iter()
                .zip(base_b.iter())
                .map(|(&a, &b)| a + b)
                .collect::<Vec<_>>(),
        );
        let naive_cos = cosine_similarity(&naive_base, &naive_skew);

        let hyg_base = fuse_streams_default(&[&base_a, &base_b], 512);
        let hyg_skew = fuse_streams_default(&[&scaled_a, &base_b], 512);
        let hyg_cos = cosine_similarity(&hyg_base, &hyg_skew);

        assert!(naive_cos < 0.90, "expected naive skew degradation, got {naive_cos}");
        assert!(hyg_cos > 0.9999, "expected RMSNorm invariance, got {hyg_cos}");
    }

    #[test]
    fn m119_branch_dropout_preserves_at_least_one_active_branch() {
        let bs = 64;
        let k = 3;
        let mut present = vec![0.0f32; bs * k];
        for r in 0..bs {
            present[r * k] = 1.0;
            if r % 2 == 0 {
                present[r * k + 1] = 1.0;
            }
            if r % 3 == 0 {
                present[r * k + 2] = 1.0;
            }
        }
        let dropped = sample_branch_dropout_mask(&present, bs, k, 0.85, 42);
        let mut any_dropped = false;
        for r in 0..bs {
            let mut active = 0usize;
            for j in 0..k {
                let d = dropped[r * k + j];
                let p = present[r * k + j];
                if p < 0.5 {
                    assert_eq!(d, 0.0, "absent stream must stay 0");
                } else if d > 0.5 {
                    active += 1;
                } else {
                    any_dropped = true;
                }
            }
            assert!(active >= 1, "row {r} lost all active branches");
        }
        assert!(any_dropped, "dropout should have dropped at least one present stream");
    }

    #[test]
    fn m119_decorrelation_and_sigreg_loss_decreases_and_preserves_private_detail() {
        let dev = Device::default().autodiff();
        let cfg = FusionHygieneConfig {
            dim: 32,
            private_dim: 16,
            hidden_dim: 32,
            num_streams: 2,
            branch_dropout_p: 0.20,
            ..Default::default()
        };
        let mut model = FusionHygieneAdapter::new(&cfg, &dev);
        let mut optim = AdamWConfig::new().init();

        let b = 32usize;
        let mut v_data = Vec::with_capacity(b * cfg.dim);
        let mut t_data = Vec::with_capacity(b * cfg.dim);
        let mut a_data = Vec::with_capacity(b * cfg.dim);
        for i in 0..b {
            for j in 0..cfg.dim {
                let shared = (((i * 7 + j * 3) as f32) * 0.21).sin();
                let priv_v = (((i * 13 + j * 5) as f32) * 0.37).cos();
                let priv_t = (((i * 11 + j * 17) as f32) * 0.19).sin();
                v_data.push(shared + 0.6 * priv_v);
                t_data.push(shared + 0.6 * priv_t);
                a_data.push(shared);
            }
        }
        let s_v = Tensor::<2>::from_data(TensorData::new(v_data, [b, cfg.dim]), &dev);
        let s_t = Tensor::<2>::from_data(TensorData::new(t_data, [b, cfg.dim]), &dev);
        let anchor = l2_normalize_rows(
            Tensor::<2>::from_data(TensorData::new(a_data, [b, cfg.dim]), &dev),
            cfg.dim,
        );
        let present_vec = vec![1.0f32; b * 2];
        let present = Tensor::<2>::from_data(TensorData::new(present_vec.clone(), [b, 2]), &dev);

        let (_, initial) = compute_fusion_hygiene_loss(
            &model,
            &cfg,
            &[Some(s_v.clone()), Some(s_t.clone())],
            &anchor,
            &present,
            &present,
            1,
            &dev,
        )
        .expect("initial loss");

        let mut last = initial;
        for step in 0..35u64 {
            let drop_vec = sample_branch_dropout_mask(&present_vec, b, 2, cfg.branch_dropout_p, step);
            let drop = Tensor::<2>::from_data(TensorData::new(drop_vec, [b, 2]), &dev);
            let (loss, bd) = compute_fusion_hygiene_loss(
                &model,
                &cfg,
                &[Some(s_v.clone()), Some(s_t.clone())],
                &anchor,
                &present,
                &drop,
                step + 2,
                &dev,
            )
            .expect("step loss");
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(2e-2, model, grads);
            last = bd;
        }
        assert!(
            last.total < initial.total,
            "total loss did not decrease: {} -> {}",
            initial.total,
            last.total
        );
        assert!(
            last.private_recon < initial.private_recon,
            "private_recon did not decrease: {} -> {}",
            initial.private_recon,
            last.private_recon
        );
    }

    #[test]
    fn m119_host_cache_matches_burn_module_and_roundtrips_checkpoint() {
        let dev = Device::default();
        let cfg = FusionHygieneConfig {
            dim: 32,
            private_dim: 16,
            hidden_dim: 32,
            num_streams: 3,
            ..Default::default()
        };
        let model = FusionHygieneAdapter::new(&cfg, &dev);
        let tmp_dir = std::env::temp_dir().join(format!("m119_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let ckpt_path = tmp_dir.join(FUSION_HYGIENE_CKPT_BASENAME);
        let meta_path = tmp_dir.join(FUSION_HYGIENE_META_BASENAME);
        model.save_checkpoint(&ckpt_path).expect("save ckpt");
        let meta = model.build_meta(&cfg, 1, 7, 0.5).expect("meta");
        fs::write(&meta_path, serde_json::to_string(&meta).expect("ser")).expect("write meta");

        let cache = HostFusionHygieneCache::load_from_checkpoint(&tmp_dir, &dev)
            .expect("load ok")
            .expect("some cache");
        let v: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31).sin() * 3.0).collect();
        let a: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.17).cos() * 0.2).collect();

        let gpu_fwd = model
            .forward_streams(
                &[
                    Some(Tensor::<2>::from_data(TensorData::new(v.clone(), [1, 32]), &dev)),
                    Some(Tensor::<2>::from_data(TensorData::new(a.clone(), [1, 32]), &dev)),
                    None,
                ],
                None,
                &dev,
            )
            .expect("gpu fwd");
        let gpu_z = gpu_fwd
            .z_shared
            .try_into_data()
            .expect("data")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("vec");
        let cpu_out = cache.fuse_streams(&[(STREAM_VISION, &v), (STREAM_AUDIO, &a)]);
        let cos = cosine_similarity(&gpu_z, &cpu_out.z_shared);
        assert!(cos > 0.9999, "CPU/GPU mismatch: cos={cos}");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn m119_multi_slot_plane1_feeds_core_v3_without_idle_drift() {
        use crate::engine::CognitiveEngine;
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use neuroaxis_core::{SensoryFrame, SensoryInput};
        use neuroaxis_memory::AssociativeMemory;

        let dim = 64usize;
        let dev = Device::default();
        let cfg = WorkspaceConfig::core_v3(dim);
        let make_eng = || {
            let model = WorkspaceModel::new(&cfg, &dev);
            let mem = AssociativeMemory::new(dim);
            CognitiveEngine::new(model, mem, cfg.clone(), dev.clone())
        };

        let s_a: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.19).sin()).collect::<Vec<_>>());
        let s_b: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.37).cos()).collect::<Vec<_>>());
        let base_v: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.11).sin()).collect::<Vec<_>>());

        let mut eng_1 = make_eng();
        eng_1
            .step(SensoryInput::PerceptualFrame(
                SensoryFrame {
                    modality: ModalityId::vision(),
                    embedding: base_v.clone(),
                    raw_features: None,
                    text: None,
                    salience: 1.0,
                    source_summary: None,
                    is_imagination: false,
                    slots: vec![s_a.clone(), s_b.clone()],
                    slot_boxes: Vec::new(),
                },
            ))
            .expect("step 1");
        let z1 = eng_1.cached_slots_flat().to_vec();

        let mut eng_2 = make_eng();
        eng_2
            .step(SensoryInput::PerceptualFrame(
                SensoryFrame {
                    modality: ModalityId::vision(),
                    embedding: base_v,
                    raw_features: None,
                    text: None,
                    salience: 1.0,
                    source_summary: None,
                    is_imagination: false,
                    slots: vec![s_b, s_a],
                    slot_boxes: Vec::new(),
                },
            ))
            .expect("step 2");
        let z2 = eng_2.cached_slots_flat().to_vec();
        let cos = cosine_similarity(&z1, &z2);
        assert!(
            cos < 0.9999,
            "multi-slot Plane-1 ordering/content should affect Core v3 slots (cos={cos})"
        );

        let mut eng_idle = make_eng();
        for _ in 0..5 {
            eng_idle.step(SensoryInput::Idle).expect("idle warmup");
        }
        let prev = eng_idle.cached_slots_flat().to_vec();
        let mut max_delta = 0.0f32;
        for _ in 0..5 {
            eng_idle.step(SensoryInput::Idle).expect("idle");
            let cur = eng_idle.cached_slots_flat();
            for (&a, &b) in prev.iter().zip(cur.iter()) {
                assert!(b.is_finite(), "non-finite idle slot value");
                max_delta = max_delta.max((b - a).abs());
            }
        }
        let max_abs = eng_idle
            .cached_slots_flat()
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs.is_finite() && max_abs < 20.0, "unbounded idle slot: {max_abs}");
        assert!(max_delta < 5.0, "excessive idle drift: {max_delta}");
    }
}
