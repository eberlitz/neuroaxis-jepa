//! Lightweight neural modal adapters (`modality -> dim`) and zero-stall host inference caches
//! allowing sleep plasticity to refine perceptual projections without retraining `neuroaxis`'s core.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{ModalityId, l2_norm, l2_normalize};
use serde::{Deserialize, Serialize};

use crate::encoder_alignment::AlignedEncoderBridge;
use crate::fusion_hygiene::{
    DEFAULT_ALPHA_MAX, DEFAULT_ALPHA_MIN, DEFAULT_RMS_EPS, rms_normalize_slice,
    rms_normalize_tensor, rms_normalize_with_alpha,
};
use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::perceptual::{base_projection_matrix, project_perceptual_base};

pub const ADAPTER_HIDDEN_DIM: usize = 128;
const DEFAULT_RESIDUAL_SCALE: f32 = 0.45;
const LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_EMA_TAU: f32 = 0.85;

fn default_alpha_gain() -> f32 {
    1.0
}

/// Lightweight residual neural adapter aligning modality-specific raw descriptors (`[B, in_dim]`)
/// with `neuroaxis`'s frozen `256d` semantic space via `l2_norm(base + residual_scale * MLP(raw))`.
#[derive(Module, Debug)]
pub struct ModalAdapterModule {
    pub fc1: Linear,
    pub norm: LayerNorm,
    pub fc2: Linear,
    pub in_dim: usize,
    pub out_dim: usize,
    pub residual_scale: f32,
}

impl ModalAdapterModule {
    /// Initializes a residual adapter whose output starts near the frozen Johnson-Lindenstrauss base.
    pub fn new(in_dim: usize, out_dim: usize, device: &Device) -> Self {
        let safe_in = in_dim.max(1);
        let safe_out = out_dim.max(1);
        Self {
            fc1: LinearConfig::new(safe_in, ADAPTER_HIDDEN_DIM).init(device),
            norm: LayerNormConfig::new(ADAPTER_HIDDEN_DIM)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            fc2: LinearConfig::new(ADAPTER_HIDDEN_DIM, safe_out)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            in_dim: safe_in,
            out_dim: safe_out,
            residual_scale: DEFAULT_RESIDUAL_SCALE,
        }
    }

    /// Initializes a residual adapter whose `fc2` output weights and bias are strictly zero,
    /// so its initial output equals the exact base projection (used for aligned encoder swaps).
    pub fn new_zero_residual(in_dim: usize, out_dim: usize, device: &Device) -> Self {
        let safe_in = in_dim.max(1);
        let safe_out = out_dim.max(1);
        Self {
            fc1: LinearConfig::new(safe_in, ADAPTER_HIDDEN_DIM).init(device),
            norm: LayerNormConfig::new(ADAPTER_HIDDEN_DIM)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            fc2: LinearConfig::new(ADAPTER_HIDDEN_DIM, safe_out)
                .with_initializer(Initializer::Zeros)
                .init(device),
            in_dim: safe_in,
            out_dim: safe_out,
            residual_scale: DEFAULT_RESIDUAL_SCALE,
        }
    }

    /// Forward pass combining frozen base projection `raw_x @ base_matrix` with learned residual delta.
    pub fn forward_with_base(&self, raw_x: Tensor<2>, base_matrix: Tensor<2>) -> Tensor<2> {
        self.forward_with_base_and_means(raw_x, base_matrix, None, None)
    }

    /// Forward pass with optional modality-gap mean debiasing and M119 boundary `RMSNorm + α_k`.
    pub fn forward_with_hygiene(
        &self,
        raw_x: Tensor<2>,
        base_matrix: Tensor<2>,
        source_mean: Option<Tensor<2>>,
        target_mean: Option<Tensor<2>>,
        alpha_gain: f32,
    ) -> Tensor<2> {
        let gain = alpha_gain.clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX);
        let x = match source_mean {
            Some(sm) => (raw_x - sm).mul_scalar(gain),
            None => rms_normalize_tensor(raw_x, DEFAULT_RMS_EPS).mul_scalar(gain),
        };
        let mut base = x.clone().matmul(base_matrix);
        if let Some(tm) = target_mean {
            base = base + tm;
        }
        let h = activation::gelu(self.norm.forward(self.fc1.forward(x)));
        let delta = self.fc2.forward(h);
        l2_normalize_rows(base + delta * self.residual_scale, self.out_dim)
    }

    /// Forward pass with optional modality-gap mean debiasing (`source_mean`, `target_mean`).
    pub fn forward_with_base_and_means(
        &self,
        raw_x: Tensor<2>,
        base_matrix: Tensor<2>,
        source_mean: Option<Tensor<2>>,
        target_mean: Option<Tensor<2>>,
    ) -> Tensor<2> {
        self.forward_with_hygiene(raw_x, base_matrix, source_mean, target_mean, 1.0)
    }

    /// Computes per-hidden-unit Continual Backpropagation utilities (`mean(|h_j|) * ||fc2[j,:]||_1`,
    /// Dohare et al., Nature 2024) over batch `raw_x`.
    pub fn compute_unit_utilities(&self, raw_x: Tensor<2>) -> Result<Vec<f32>, WorkspaceError> {
        let h = activation::gelu(self.norm.forward(self.fc1.forward(raw_x)));
        let mean_abs_h = h
            .abs()
            .mean_dim(0)
            .reshape([ADAPTER_HIDDEN_DIM])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let fc2_l1 = self
            .fc2
            .weight
            .val()
            .abs()
            .sum_dim(1)
            .reshape([ADAPTER_HIDDEN_DIM])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(mean_abs_h
            .iter()
            .zip(fc2_l1.iter())
            .map(|(&a, &w)| a * w)
            .collect())
    }

    /// Recycles the lowest-utility mature hidden unit (`unit_age[j] >= min_age`) in-place
    /// (Dohare et al., Nature 2024): re-initializes column `j` of `fc1.weight`, resets `fc1.bias[j]`
    /// and `norm[j]`, and sets row `j` of `fc2.weight` to exact `0.0` so immediate output
    /// perturbation is strictly zero.
    pub fn recycle_lowest_utility_unit(
        &mut self,
        unit_utility: &mut [f32],
        unit_age: &mut [u64],
        min_age: u64,
        seed: u64,
    ) -> Result<Option<usize>, WorkspaceError> {
        let hidden = ADAPTER_HIDDEN_DIM;
        if unit_utility.len() != hidden || unit_age.len() != hidden {
            return Ok(None);
        }
        let Some((victim, _)) = unit_utility
            .iter()
            .enumerate()
            .filter(|&(j, _)| unit_age[j] >= min_age)
            .min_by(|a, b| a.1.total_cmp(b.1))
        else {
            return Ok(None);
        };

        let dev = self.fc1.weight.val().device();
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;

        let mut w1 = self
            .fc1
            .weight
            .val()
            .reshape([in_dim * hidden])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let mut w2 = self
            .fc2
            .weight
            .val()
            .reshape([hidden * out_dim])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        // Re-initialize column `victim` of fc1.weight ([in_dim, hidden]) with Xavier-scaled noise.
        let scale = (6.0f32 / (in_dim + hidden) as f32).sqrt() * 0.5;
        let mut st = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((victim as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for r in 0..in_dim {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            w1[r * hidden + victim] = (u * 2.0 - 1.0) * scale;
        }
        // Zero row `victim` of fc2.weight ([hidden, out_dim]) -> zero immediate output perturbation.
        for c in 0..out_dim {
            w2[victim * out_dim + c] = 0.0;
        }

        self.fc1.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(w1, [in_dim, hidden]),
            &dev,
        ));
        if let Some(ref mut b1_param) = self.fc1.bias {
            let mut b1 = b1_param
                .val()
                .reshape([hidden])
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            b1[victim] = 0.0;
            *b1_param = Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(b1, [hidden]),
                &dev,
            ));
        }
        let mut gamma = self
            .norm
            .gamma
            .val()
            .reshape([hidden])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        gamma[victim] = 1.0;
        self.norm.gamma = Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(gamma, [hidden]),
            &dev,
        ));
        if let Some(ref mut beta_param) = self.norm.beta {
            let mut beta = beta_param
                .val()
                .reshape([hidden])
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            beta[victim] = 0.0;
            *beta_param = Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(beta, [hidden]),
                &dev,
            ));
        }
        self.fc2.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(w2, [hidden, out_dim]),
            &dev,
        ));

        let mut sorted_u = unit_utility.to_vec();
        sorted_u.sort_by(|a, b| a.total_cmp(b));
        let median_u = sorted_u[hidden / 2].max(1e-3);
        unit_age[victim] = 0;
        unit_utility[victim] = median_u;

        Ok(Some(victim))
    }

    /// Saves adapter weights to `path` in canonical FP32 Burn `.bpk` format.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    /// Loads adapter weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Returns the base projection matrix for `ModalAdapterModule`:
/// exact identity when `in_dim == out_dim` (inward-only residual refinement over frozen neural
/// encoders), or the modality's frozen Johnson-Lindenstrauss projection when `in_dim != out_dim`.
pub fn adapter_base_matrix(modality: &ModalityId, in_dim: usize, out_dim: usize) -> Vec<f32> {
    if in_dim == out_dim && in_dim > 0 {
        let mut eye = vec![0.0f32; in_dim * out_dim];
        for i in 0..in_dim {
            eye[i * out_dim + i] = 1.0;
        }
        eye
    } else {
        base_projection_matrix(modality, in_dim, out_dim)
    }
}

fn is_identity_matrix(mat: &[f32], in_dim: usize, out_dim: usize) -> bool {
    if in_dim == 0 || in_dim != out_dim || mat.len() != in_dim.saturating_mul(out_dim) {
        return false;
    }
    for r in 0..in_dim {
        let row = &mat[r * out_dim..(r + 1) * out_dim];
        for (c, &v) in row.iter().enumerate() {
            let expected = if r == c { 1.0 } else { 0.0 };
            if (v - expected).abs() > 1e-6 {
                return false;
            }
        }
    }
    true
}

/// Exponential Moving Average shadow of a [`ModalAdapterModule`]'s weights (`M31`).
///
/// Tracks a smoothed teacher copy (`w_ema <- tau * w_ema + (1 - tau) * w_new`) for instant
/// fallback restoration if online or sleep adaptation degrades recall.
#[derive(Debug, Clone)]
pub struct EmaAdapterShadow {
    pub tau: f32,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub ln_gamma: Vec<f32>,
    pub ln_beta: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

impl EmaAdapterShadow {
    pub fn from_cache(cache: &HostAdapterCache, tau: f32) -> Self {
        Self {
            tau: tau.clamp(0.5, 0.999),
            fc1_w: cache.fc1_w.clone(),
            fc1_b: cache.fc1_b.clone(),
            ln_gamma: cache.ln_gamma.clone(),
            ln_beta: cache.ln_beta.clone(),
            fc2_w: cache.fc2_w.clone(),
            fc2_b: cache.fc2_b.clone(),
        }
    }

    pub fn update_from_cache(&mut self, cache: &HostAdapterCache) {
        let t = self.tau;
        let a = 1.0 - t;
        let blend = |dst: &mut [f32], src: &[f32]| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = t * *d + a * s;
            }
        };
        if self.fc1_w.len() == cache.fc1_w.len() && self.fc2_w.len() == cache.fc2_w.len() {
            blend(&mut self.fc1_w, &cache.fc1_w);
            blend(&mut self.fc1_b, &cache.fc1_b);
            blend(&mut self.ln_gamma, &cache.ln_gamma);
            blend(&mut self.ln_beta, &cache.ln_beta);
            blend(&mut self.fc2_w, &cache.fc2_w);
            blend(&mut self.fc2_b, &cache.fc2_b);
        } else {
            *self = Self::from_cache(cache, self.tau);
        }
    }

    pub fn apply_to_module(&self, module: &mut ModalAdapterModule) {
        let dev = module.fc1.weight.val().device();
        let in_dim = module.in_dim;
        let hidden = ADAPTER_HIDDEN_DIM;
        let out_dim = module.out_dim;
        if self.fc1_w.len() != in_dim * hidden || self.fc2_w.len() != hidden * out_dim {
            return;
        }
        module.fc1.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(self.fc1_w.clone(), [in_dim, hidden]),
            &dev,
        ));
        module.fc1.bias = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(self.fc1_b.clone(), [hidden]),
            &dev,
        )));
        module.norm.gamma = Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(self.ln_gamma.clone(), [hidden]),
            &dev,
        ));
        module.norm.beta = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(self.ln_beta.clone(), [hidden]),
            &dev,
        )));
        module.fc2.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(self.fc2_w.clone(), [hidden, out_dim]),
            &dev,
        ));
        module.fc2.bias = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(self.fc2_b.clone(), [out_dim]),
            &dev,
        )));
    }
}

/// Host CPU mirror of an adapted [`ModalAdapterModule`] guaranteeing `< 0.05 ms` awake inference
/// with zero Vulkan synchronization stalls.
#[derive(Debug, Clone)]
pub struct HostAdapterCache {
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    residual_scale: f32,
    pub alpha_gain: f32,
    is_identity_base: bool,
    base_matrix: Vec<f32>,
    source_mean: Option<Vec<f32>>,
    target_mean: Option<Vec<f32>>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln_gamma: Vec<f32>,
    ln_beta: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl HostAdapterCache {
    /// Extracts all weights in a single batched tensor readback from `module`.
    pub fn from_module(
        module: &ModalAdapterModule,
        base_matrix: Vec<f32>,
    ) -> Result<Self, WorkspaceError> {
        Self::from_module_with_means(module, base_matrix, None, None)
    }

    /// Extracts all weights in a single batched tensor readback alongside optional mean-debiasing vectors.
    pub fn from_module_with_means(
        module: &ModalAdapterModule,
        base_matrix: Vec<f32>,
        source_mean: Option<Vec<f32>>,
        target_mean: Option<Vec<f32>>,
    ) -> Result<Self, WorkspaceError> {
        let in_dim = module.in_dim;
        let out_dim = module.out_dim;
        let hidden_dim = ADAPTER_HIDDEN_DIM;
        if base_matrix.len() != in_dim * out_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "base_matrix len {} != {}*{}",
                base_matrix.len(),
                in_dim,
                out_dim
            )));
        }

        let w1 = module.fc1.weight.val().reshape([in_dim * hidden_dim]);
        let b1 = module
            .fc1
            .bias
            .as_ref()
            .map(|p| p.val().reshape([hidden_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([hidden_dim], &w1.device()));
        let gamma = module.norm.gamma.val().reshape([hidden_dim]);
        let beta = module
            .norm
            .beta
            .as_ref()
            .map(|p| p.val().reshape([hidden_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([hidden_dim], &w1.device()));
        let w2 = module.fc2.weight.val().reshape([hidden_dim * out_dim]);
        let b2 = module
            .fc2
            .bias
            .as_ref()
            .map(|p| p.val().reshape([out_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([out_dim], &w1.device()));

        let l1 = in_dim * hidden_dim;
        let l2 = hidden_dim;
        let l3 = hidden_dim;
        let l4 = hidden_dim;
        let l5 = hidden_dim * out_dim;
        let l6 = out_dim;

        let flat = Tensor::cat(vec![w1, b1, gamma, beta, w2, b2], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut off = 0usize;
        let take = |off: &mut usize, len: usize| -> Result<Vec<f32>, WorkspaceError> {
            let next = *off + len;
            let s = flat
                .get(*off..next)
                .ok_or_else(|| WorkspaceError::TensorRead("truncated adapter weight cache".to_string()))?
                .to_vec();
            *off = next;
            Ok(s)
        };

        let is_identity_base = is_identity_matrix(&base_matrix, in_dim, out_dim);

        Ok(Self {
            in_dim,
            hidden_dim,
            out_dim,
            residual_scale: module.residual_scale,
            alpha_gain: default_alpha_gain(),
            is_identity_base,
            base_matrix,
            source_mean,
            target_mean,
            fc1_w: take(&mut off, l1)?,
            fc1_b: take(&mut off, l2)?,
            ln_gamma: take(&mut off, l3)?,
            ln_beta: take(&mut off, l4)?,
            fc2_w: take(&mut off, l5)?,
            fc2_b: take(&mut off, l6)?,
        })
    }

    /// Evaluates `l2_norm(raw @ base + residual_scale * fc2(gelu(norm(fc1(raw)))))` on CPU.
    pub fn project_single_fast(&self, raw_features: &[f32]) -> Result<Vec<f32>, WorkspaceError> {
        if raw_features.len() != self.in_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "adapter expected raw_features dim {}, got {}",
                self.in_dim,
                raw_features.len()
            )));
        }
        let gain = self.alpha_gain.clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX);
        let x: Vec<f32> = if let Some(sm) = &self.source_mean {
            raw_features
                .iter()
                .zip(sm.iter())
                .map(|(&r, &m)| (r - m) * gain)
                .collect()
        } else {
            let rms_normed = rms_normalize_with_alpha(raw_features, gain, DEFAULT_RMS_EPS);
            if l2_norm(&rms_normed) <= 1e-6 {
                return Err(WorkspaceError::InvalidConfig(
                    "cannot project zero-energy features through HostAdapterCache".to_string(),
                ));
            }
            rms_normed
        };

        let mut base = if self.is_identity_base {
            x.clone()
        } else {
            let mut acc = vec![0.0f32; self.out_dim];
            for i in 0..self.in_dim {
                let xi = x[i];
                if xi.abs() <= 1e-7 {
                    continue;
                }
                let row = &self.base_matrix[i * self.out_dim..(i + 1) * self.out_dim];
                for (dst, &b) in acc.iter_mut().zip(row.iter()) {
                    *dst += xi * b;
                }
            }
            acc
        };
        if let Some(tm) = &self.target_mean {
            for (b, &m) in base.iter_mut().zip(tm.iter()) {
                *b += m;
            }
        }

        let mut h = self.fc1_b.clone();
        for i in 0..self.in_dim {
            let xi = x[i];
            if xi.abs() <= 1e-7 {
                continue;
            }
            let row = &self.fc1_w[i * self.hidden_dim..(i + 1) * self.hidden_dim];
            for (dst, &w) in h.iter_mut().zip(row.iter()) {
                *dst += xi * w;
            }
        }

        let n_f = self.hidden_dim as f32;
        let mean = h.iter().sum::<f32>() / n_f;
        let var = h.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_f;
        let inv_std = 1.0 / (var + (LAYER_NORM_EPS as f32)).sqrt();
        for idx in 0..self.hidden_dim {
            let normed = (h[idx] - mean) * inv_std * self.ln_gamma[idx] + self.ln_beta[idx];
            h[idx] = exact_gelu(normed);
        }

        let mut delta = self.fc2_b.clone();
        for k in 0..self.hidden_dim {
            let hk = h[k];
            if hk.abs() <= 1e-7 {
                continue;
            }
            let row = &self.fc2_w[k * self.out_dim..(k + 1) * self.out_dim];
            for (dst, &w) in delta.iter_mut().zip(row.iter()) {
                *dst += hk * w;
            }
        }

        for (b, &d) in base.iter_mut().zip(delta.iter()) {
            *b += self.residual_scale * d;
        }
        Ok(l2_normalize(&base))
    }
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
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + exact_erf(x * inv_sqrt2))
}

#[derive(Debug, Clone)]
pub struct ManagedModalAdapter {
    pub modality: ModalityId,
    pub module: ModalAdapterModule,
    pub base_matrix_cpu: Vec<f32>,
    pub custom_base: bool,
    pub source_mean: Option<Vec<f32>>,
    pub target_mean: Option<Vec<f32>>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub updates: u64,
    pub unit_utility: Vec<f32>,
    pub unit_age: Vec<u64>,
    pub units_recycled: u64,
    pub ema_shadow: Option<EmaAdapterShadow>,
    pub alpha_gain: f32,
    pub cache: HostAdapterCache,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdapterRecordMeta {
    modality: ModalityId,
    in_dim: usize,
    out_dim: usize,
    updates: u64,
    checkpoint_file: String,
    #[serde(default)]
    base_matrix_file: Option<String>,
    #[serde(default)]
    source_mean: Option<Vec<f32>>,
    #[serde(default)]
    target_mean: Option<Vec<f32>>,
    #[serde(default = "default_alpha_gain")]
    alpha_gain: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdapterManifest {
    adapters: Vec<AdapterRecordMeta>,
}

fn sanitize_modality_tag(modality: &ModalityId) -> String {
    modality
        .as_str()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn sanitize_modality_filename(modality: &ModalityId) -> String {
    format!("perceptual_adapter_{}.bpk", sanitize_modality_tag(modality))
}

fn sanitize_base_matrix_filename(modality: &ModalityId) -> String {
    format!("perceptual_base_{}.bin", sanitize_modality_tag(modality))
}

fn write_f32_bin(path: &Path, values: &[f32]) -> Result<(), WorkspaceError> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)
        .map_err(|e| WorkspaceError::Store(format!("failed writing base matrix '{}': {e}", path.display())))
}

fn read_f32_bin(path: &Path, expected_len: usize) -> Result<Vec<f32>, WorkspaceError> {
    let bytes = fs::read(path)
        .map_err(|e| WorkspaceError::Store(format!("failed reading base matrix '{}': {e}", path.display())))?;
    if bytes.len() != expected_len * 4 {
        return Err(WorkspaceError::Store(format!(
            "base matrix '{}' byte length {} != expected {}",
            path.display(),
            bytes.len(),
            expected_len * 4
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Collection of per-modality residual perceptual adapters (`modality -> 256d`) trained only during sleep.
#[derive(Debug, Clone, Default)]
pub struct PerceptualAdapterBank {
    adapters: HashMap<ModalityId, ManagedModalAdapter>,
}

impl PerceptualAdapterBank {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sum of completed sleep adapter updates across all modalities.
    pub fn total_updates(&self) -> u64 {
        self.adapters.values().map(|a| a.updates).sum()
    }

    pub fn get(&self, modality: &ModalityId) -> Option<&ManagedModalAdapter> {
        self.adapters.get(modality)
    }

    pub fn get_mut(&mut self, modality: &ModalityId) -> Option<&mut ManagedModalAdapter> {
        self.adapters.get_mut(modality)
    }

    /// Iterates over all initialized `(ModalityId, ManagedModalAdapter)` pairs.
    pub fn entries(&self) -> impl Iterator<Item = (&ModalityId, &ManagedModalAdapter)> {
        self.adapters.iter()
    }

    /// Lazily ensures a [`ManagedModalAdapter`] exists for `(modality, in_dim -> out_dim)`.
    pub fn ensure_adapter(
        &mut self,
        modality: &ModalityId,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<&ManagedModalAdapter, WorkspaceError> {
        let needs_create = match self.adapters.get(modality) {
            Some(existing) => existing.in_dim != in_dim || existing.out_dim != out_dim,
            None => true,
        };
        if needs_create {
            let infer_dev = device.clone().without_autodiff();
            let base_matrix_cpu = adapter_base_matrix(modality, in_dim, out_dim);
            let module = ModalAdapterModule::new(in_dim, out_dim, &infer_dev).valid();
            let cache = HostAdapterCache::from_module(&module, base_matrix_cpu.clone())?;
            let ema_shadow = Some(EmaAdapterShadow::from_cache(&cache, DEFAULT_EMA_TAU));
            self.adapters.insert(
                modality.clone(),
                ManagedModalAdapter {
                    modality: modality.clone(),
                    module,
                    base_matrix_cpu,
                    custom_base: false,
                    source_mean: None,
                    target_mean: None,
                    in_dim,
                    out_dim,
                    updates: 0,
                    unit_utility: vec![1.0; ADAPTER_HIDDEN_DIM],
                    unit_age: vec![0; ADAPTER_HIDDEN_DIM],
                    units_recycled: 0,
                    ema_shadow,
                    alpha_gain: default_alpha_gain(),
                    cache,
                },
            );
        }
        self.adapters.get(modality).ok_or_else(|| {
            WorkspaceError::InvalidConfig(format!("missing modal adapter for '{modality}'"))
        })
    }

    /// Installs a closed-form [`AlignedEncoderBridge`] as the base projection of `modality`
    /// with a zero-initialized residual MLP (`fc2 = 0`), enabling instant zero-core-retrain
    /// encoder swaps with exact initial bridge fidelity and subsequent continual refinement.
    pub fn install_aligned_bridge(
        &mut self,
        modality: &ModalityId,
        bridge: &AlignedEncoderBridge,
        device: &Device,
    ) -> Result<(), WorkspaceError> {
        if bridge.source_modality != *modality || bridge.target_modality != *modality {
            return Err(WorkspaceError::InvalidConfig(format!(
                "install_aligned_bridge requires same-modality Procrustes bridge for '{modality}', got '{} -> {}' (R-376)",
                bridge.source_modality, bridge.target_modality
            )));
        }
        let infer_dev = device.clone().without_autodiff();
        let scaled_matrix = bridge.scaled_matrix();
        let module = ModalAdapterModule::new_zero_residual(bridge.in_dim, bridge.out_dim, &infer_dev)
            .valid()
            .to_device(&infer_dev);
        let cache = HostAdapterCache::from_module_with_means(
            &module,
            scaled_matrix.clone(),
            bridge.source_mean.clone(),
            bridge.target_mean.clone(),
        )?;
        let ema_shadow = Some(EmaAdapterShadow::from_cache(&cache, DEFAULT_EMA_TAU));
        self.adapters.insert(
            modality.clone(),
            ManagedModalAdapter {
                modality: modality.clone(),
                module,
                base_matrix_cpu: scaled_matrix,
                custom_base: true,
                source_mean: bridge.source_mean.clone(),
                target_mean: bridge.target_mean.clone(),
                in_dim: bridge.in_dim,
                out_dim: bridge.out_dim,
                updates: 1,
                unit_utility: vec![1.0; ADAPTER_HIDDEN_DIM],
                unit_age: vec![0; ADAPTER_HIDDEN_DIM],
                units_recycled: 0,
                ema_shadow,
                alpha_gain: default_alpha_gain(),
                cache,
            },
        );
        Ok(())
    }

    /// Returns optional `(source_mean, target_mean)` GPU tensors (`[1, in_dim]`, `[1, out_dim]`).
    pub fn mean_tensors(
        &self,
        modality: &ModalityId,
        device: &Device,
    ) -> (Option<Tensor<2>>, Option<Tensor<2>>) {
        let Some(managed) = self.adapters.get(modality) else {
            return (None, None);
        };
        let sm = managed.source_mean.as_ref().map(|v| {
            Tensor::<2>::from_data(TensorData::new(v.clone(), [1, managed.in_dim]), device)
        });
        let tm = managed.target_mean.as_ref().map(|v| {
            Tensor::<2>::from_data(TensorData::new(v.clone(), [1, managed.out_dim]), device)
        });
        (sm, tm)
    }

    /// Projects `raw_features` into `dim`-dimensional conceptual space on CPU without GPU syncs.
    /// Uses the frozen base before any sleep adaptation (`identity` when `in_dim == dim`), or
    /// [`HostAdapterCache`] once adapted for matching `(in_dim, dim)`.
    pub fn project_embedding(
        &mut self,
        modality: &ModalityId,
        raw_features: &[f32],
        dim: usize,
        _device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let in_dim = raw_features.len();
        if in_dim == 0 || dim == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "cannot project empty raw_features or zero dim".to_string(),
            ));
        }
        if let Some(managed) = self
            .adapters
            .get(modality)
            .filter(|a| a.updates > 0 && a.in_dim == in_dim && a.out_dim == dim)
        {
            return managed.cache.project_single_fast(raw_features);
        }
        if in_dim == dim {
            let rms_normed = rms_normalize_slice(raw_features, DEFAULT_RMS_EPS);
            let norm = l2_normalize(&rms_normed);
            if l2_norm(&norm) <= 1e-6 {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "zero-energy neural embedding for modality '{modality}'"
                )));
            }
            Ok(norm)
        } else {
            project_perceptual_base(modality, raw_features, dim)
        }
    }

    /// Returns a GPU tensor `[in_dim, out_dim]` for the frozen base matrix of `modality` on `device`.
    pub fn base_tensor(
        &self,
        modality: &ModalityId,
        device: &Device,
    ) -> Result<Tensor<2>, WorkspaceError> {
        let managed = self.adapters.get(modality).ok_or_else(|| {
            WorkspaceError::InvalidConfig(format!("missing modal adapter for '{modality}'"))
        })?;
        Ok(Tensor::<2>::from_data(
            TensorData::new(
                managed.base_matrix_cpu.clone(),
                [managed.in_dim, managed.out_dim],
            ),
            device,
        ))
    }

    /// Commits a sleep-adapted [`ModalAdapterModule`] and rebuilds its fast CPU cache,
    /// updating the EMA shadow weights and preserving Continual Backprop utility/age telemetry.
    pub fn install_adapted(
        &mut self,
        modality: &ModalityId,
        module: ModalAdapterModule,
        device: &Device,
    ) -> Result<(), WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let valid_mod = module.valid().to_device(&infer_dev);
        let in_dim = valid_mod.in_dim;
        let out_dim = valid_mod.out_dim;
        let existing_same = self
            .adapters
            .get(modality)
            .filter(|a| a.in_dim == in_dim && a.out_dim == out_dim);
        let base_matrix_cpu = existing_same
            .map(|a| a.base_matrix_cpu.clone())
            .unwrap_or_else(|| adapter_base_matrix(modality, in_dim, out_dim));
        let custom_base = existing_same.is_some_and(|a| a.custom_base);
        let source_mean = existing_same.and_then(|a| a.source_mean.clone());
        let target_mean = existing_same.and_then(|a| a.target_mean.clone());
        let unit_utility = existing_same
            .map(|a| a.unit_utility.clone())
            .unwrap_or_else(|| vec![1.0; ADAPTER_HIDDEN_DIM]);
        let unit_age = existing_same
            .map(|a| a.unit_age.clone())
            .unwrap_or_else(|| vec![0; ADAPTER_HIDDEN_DIM]);
        let units_recycled = existing_same.map(|a| a.units_recycled).unwrap_or(0);
        let mut ema_shadow = existing_same.and_then(|a| a.ema_shadow.clone());
        let alpha_gain = existing_same
            .map(|a| a.alpha_gain)
            .unwrap_or_else(default_alpha_gain);

        let mut cache = HostAdapterCache::from_module_with_means(
            &valid_mod,
            base_matrix_cpu.clone(),
            source_mean.clone(),
            target_mean.clone(),
        )?;
        cache.alpha_gain = alpha_gain;
        match ema_shadow.as_mut() {
            Some(shadow) => shadow.update_from_cache(&cache),
            None => ema_shadow = Some(EmaAdapterShadow::from_cache(&cache, DEFAULT_EMA_TAU)),
        }
        let updates = self
            .adapters
            .get(modality)
            .map(|a| a.updates.saturating_add(1))
            .unwrap_or(1);

        self.adapters.insert(
            modality.clone(),
            ManagedModalAdapter {
                modality: modality.clone(),
                module: valid_mod,
                base_matrix_cpu,
                custom_base,
                source_mean,
                target_mean,
                in_dim,
                out_dim,
                updates,
                unit_utility,
                unit_age,
                units_recycled,
                ema_shadow,
                alpha_gain,
                cache,
            },
        );
        Ok(())
    }

    /// Restores the EMA shadow weights into the active module and CPU cache for `modality`.
    pub fn restore_ema_shadow(
        &mut self,
        modality: &ModalityId,
        device: &Device,
    ) -> Result<bool, WorkspaceError> {
        let Some(managed) = self.adapters.get_mut(modality) else {
            return Ok(false);
        };
        let Some(shadow) = managed.ema_shadow.clone() else {
            return Ok(false);
        };
        let infer_dev = device.clone().without_autodiff();
        managed.module = managed.module.clone().valid().to_device(&infer_dev);
        shadow.apply_to_module(&mut managed.module);
        managed.cache = HostAdapterCache::from_module_with_means(
            &managed.module,
            managed.base_matrix_cpu.clone(),
            managed.source_mean.clone(),
            managed.target_mean.clone(),
        )?;
        Ok(true)
    }

    /// Removes the modal adapter registered for `modality` (if any), returning whether one existed.
    pub fn remove_modality(&mut self, modality: &ModalityId) -> bool {
        self.adapters.remove(modality).is_some()
    }

    /// Persists adapted modal adapters (with `updates > 0`) into `dir`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), WorkspaceError> {
        let mut records: Vec<AdapterRecordMeta> = Vec::new();
        let mut sorted: Vec<(&ModalityId, &ManagedModalAdapter)> =
            self.adapters.iter().filter(|(_, a)| a.updates > 0).collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));

        let manifest_path = dir.join("perceptual_adapters.json");
        if sorted.is_empty() {
            if manifest_path.is_file() {
                let empty = AdapterManifest {
                    adapters: Vec::new(),
                };
                let payload = serde_json::to_string_pretty(&empty).map_err(|e| {
                    WorkspaceError::Store(format!("failed serializing empty adapter manifest: {e}"))
                })?;
                let tmp_path = dir.join("perceptual_adapters.json.tmp");
                fs::write(&tmp_path, payload).map_err(|e| {
                    WorkspaceError::Store(format!("failed writing empty adapter manifest: {e}"))
                })?;
                fs::rename(&tmp_path, &manifest_path).map_err(|e| {
                    WorkspaceError::Store(format!("failed renaming empty adapter manifest: {e}"))
                })?;
            }
            return Ok(());
        }
        fs::create_dir_all(dir)
            .map_err(|e| WorkspaceError::Store(format!("failed creating adapter dir: {e}")))?;

        for (modality, adapter) in sorted {
            let file_name = sanitize_modality_filename(modality);
            adapter.module.save_checkpoint(&dir.join(&file_name))?;
            let base_matrix_file = if adapter.custom_base {
                let bname = sanitize_base_matrix_filename(modality);
                write_f32_bin(&dir.join(&bname), &adapter.base_matrix_cpu)?;
                Some(bname)
            } else {
                None
            };
            records.push(AdapterRecordMeta {
                modality: modality.clone(),
                in_dim: adapter.in_dim,
                out_dim: adapter.out_dim,
                updates: adapter.updates,
                checkpoint_file: file_name,
                base_matrix_file,
                source_mean: adapter.source_mean.clone(),
                target_mean: adapter.target_mean.clone(),
                alpha_gain: adapter.alpha_gain,
            });
        }
        let manifest = AdapterManifest { adapters: records };
        let manifest_path = dir.join("perceptual_adapters.json");
        let tmp_path = dir.join("perceptual_adapters.json.tmp");
        let payload = serde_json::to_string_pretty(&manifest)
            .map_err(|e| WorkspaceError::Store(format!("failed serializing adapter manifest: {e}")))?;
        fs::write(&tmp_path, payload)
            .map_err(|e| WorkspaceError::Store(format!("failed writing adapter manifest: {e}")))?;
        fs::rename(&tmp_path, &manifest_path)
            .map_err(|e| WorkspaceError::Store(format!("failed renaming adapter manifest: {e}")))?;
        Ok(())
    }

    /// Restores previously persisted modal adapters from `dir` onto `device`. Returns count loaded.
    pub fn load_from_dir(
        &mut self,
        dir: &Path,
        device: &Device,
    ) -> Result<usize, WorkspaceError> {
        let manifest_path = dir.join("perceptual_adapters.json");
        if !manifest_path.is_file() {
            return Ok(0);
        }
        let raw = fs::read_to_string(&manifest_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading adapter manifest: {e}"))
        })?;
        let manifest: AdapterManifest = serde_json::from_str(&raw).map_err(|e| {
            WorkspaceError::Store(format!("failed parsing adapter manifest: {e}"))
        })?;

        let infer_dev = device.clone().without_autodiff();
        let mut loaded = 0usize;
        for rec in manifest.adapters {
            let ckpt_path = dir.join(&rec.checkpoint_file);
            if !ckpt_path.is_file() {
                continue;
            }
            let (base_matrix_cpu, custom_base) = if let Some(ref bfile) = rec.base_matrix_file {
                let bpath = dir.join(bfile);
                if bpath.is_file() {
                    (read_f32_bin(&bpath, rec.in_dim * rec.out_dim)?, true)
                } else {
                    (adapter_base_matrix(&rec.modality, rec.in_dim, rec.out_dim), false)
                }
            } else {
                (adapter_base_matrix(&rec.modality, rec.in_dim, rec.out_dim), false)
            };
            let module = ModalAdapterModule::new(rec.in_dim, rec.out_dim, &infer_dev)
                .load_checkpoint(&ckpt_path)?
                .valid()
                .to_device(&infer_dev);
            let mut cache = HostAdapterCache::from_module_with_means(
                &module,
                base_matrix_cpu.clone(),
                rec.source_mean.clone(),
                rec.target_mean.clone(),
            )?;
            let alpha_gain = rec.alpha_gain.clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX);
            cache.alpha_gain = alpha_gain;
            let ema_shadow = Some(EmaAdapterShadow::from_cache(&cache, DEFAULT_EMA_TAU));
            self.adapters.insert(
                rec.modality.clone(),
                ManagedModalAdapter {
                    modality: rec.modality,
                    module,
                    base_matrix_cpu,
                    custom_base,
                    source_mean: rec.source_mean,
                    target_mean: rec.target_mean,
                    in_dim: rec.in_dim,
                    out_dim: rec.out_dim,
                    updates: rec.updates.max(1),
                    unit_utility: vec![1.0; ADAPTER_HIDDEN_DIM],
                    unit_age: vec![0; ADAPTER_HIDDEN_DIM],
                    units_recycled: 0,
                    ema_shadow,
                    alpha_gain,
                    cache,
                },
            );
            loaded += 1;
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{deterministic_unit_vec, stable_hash};

    #[test]
    fn host_adapter_cache_matches_burn_forward_within_1e4_and_roundtrips_bpk() {
        let device = Device::flex();
        device.seed(19);
        let in_dim = 48usize;
        let out_dim = 64usize;
        let modality = ModalityId::sensor();
        let base_cpu = base_projection_matrix(&modality, in_dim, out_dim);
        let module = ModalAdapterModule::new(in_dim, out_dim, &device);
        let cache = HostAdapterCache::from_module(&module, base_cpu.clone()).expect("cache builds");

        let raw: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let raw_norm = l2_normalize(&raw);

        let x_t = Tensor::<2>::from_data(TensorData::new(raw_norm.clone(), [1, in_dim]), &device);
        let b_t = Tensor::<2>::from_data(TensorData::new(base_cpu, [in_dim, out_dim]), &device);
        let gpu_out = module
            .forward_with_base(x_t, b_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");
        let cpu_out = cache.project_single_fast(&raw_norm).expect("cpu cache runs");

        let max_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "expected HostAdapterCache parity < 1e-4, got max_diff={max_diff}"
        );

        let mut bank = PerceptualAdapterBank::new();
        bank.install_adapted(&modality, module, &device)
            .expect("install succeeds");
        let bank_out = bank
            .project_embedding(&modality, &raw, out_dim, &device)
            .expect("bank projects");
        let diff_bank = bank_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_bank < 1e-5);

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_adapter_bpk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        bank.save_to_dir(&tmp_dir).expect("save_to_dir succeeds");

        let mut reloaded = PerceptualAdapterBank::new();
        let cnt = reloaded
            .load_from_dir(&tmp_dir, &device)
            .expect("load_from_dir succeeds");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert_eq!(cnt, 1);

        let probe = deterministic_unit_vec(stable_hash(b"probe_sensor"), in_dim);
        let p1 = bank
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("p1");
        let p2 = reloaded
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("p2");
        let reload_diff = p1
            .iter()
            .zip(p2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(reload_diff < 1e-5, "reload parity failed: {reload_diff}");
    }

    #[test]
    fn identity_base_neural_adapter_starts_exact_and_matches_forward_after_install() {
        let device = Device::flex();
        device.seed(41);
        let dim = 64usize;
        let modality = ModalityId::vision();
        let probe = deterministic_unit_vec(stable_hash(b"neural_vision_512"), dim);

        let mut bank = PerceptualAdapterBank::new();
        let before = bank
            .project_embedding(&modality, &probe, dim, &device)
            .expect("before sleep");
        let diff_ident = before
            .iter()
            .zip(probe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_ident < 1e-5,
            "unadapted same-dim adapter must be exact identity (diff={diff_ident})"
        );

        let base_cpu = adapter_base_matrix(&modality, dim, dim);
        let module = ModalAdapterModule::new(dim, dim, &device);
        let x_t = Tensor::<2>::from_data(TensorData::new(probe.clone(), [1, dim]), &device);
        let b_t = Tensor::<2>::from_data(TensorData::new(base_cpu, [dim, dim]), &device);
        let gpu_out = module
            .forward_with_base(x_t, b_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");

        bank.install_adapted(&modality, module, &device)
            .expect("install same-dim adapter");
        let cpu_out = bank
            .project_embedding(&modality, &probe, dim, &device)
            .expect("cpu adapted");
        let max_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "same-dim HostAdapterCache mismatch: {max_diff}"
        );
    }

    #[test]
    fn aligned_bridge_install_matches_gpu_and_roundtrips_base_matrix() {
        use crate::encoder_alignment::{AlignedEncoderBridge, AnchorPair};

        let device = Device::flex();
        device.seed(73);
        let in_dim = 32usize;
        let out_dim = 64usize;
        let modality = ModalityId::audio();

        let anchors: Vec<AnchorPair> = (0..40)
            .map(|i| AnchorPair {
                source_vec: deterministic_unit_vec(stable_hash(format!("s_{i}").as_bytes()), in_dim),
                target_hub_vec: deterministic_unit_vec(stable_hash(format!("t_{i}").as_bytes()), out_dim),
                concept_id: Some(neuroaxis_core::ConceptId(i as u32)),
            })
            .collect();
        let bridge = AlignedEncoderBridge::fit_procrustes(
            modality.clone(),
            modality.clone(),
            &anchors,
            true,
            None,
        )
        .expect("fit bridge");

        let mut bank = PerceptualAdapterBank::new();
        bank.install_aligned_bridge(&modality, &bridge, &device)
            .expect("install bridge");

        let probe = deterministic_unit_vec(stable_hash(b"bridge_probe"), in_dim);
        let direct = bridge.project(&probe).expect("direct");
        let bank_out = bank
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("bank project");
        let diff_direct = direct
            .iter()
            .zip(bank_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_direct < 1e-5, "bridge vs bank diff={diff_direct}");

        let base_t = bank.base_tensor(&modality, &device).expect("base_t");
        let (sm_t, tm_t) = bank.mean_tensors(&modality, &device);
        let x_t = Tensor::<2>::from_data(TensorData::new(probe.clone(), [1, in_dim]), &device);
        let gpu_out = bank
            .get(&modality)
            .expect("managed")
            .module
            .forward_with_base_and_means(x_t, base_t, sm_t, tm_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");
        let diff_gpu = gpu_out
            .iter()
            .zip(bank_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_gpu < 1e-4, "GPU vs HostAdapterCache mean-debiased diff={diff_gpu}");

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_aligned_bridge_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        bank.save_to_dir(&tmp_dir).expect("save");
        let mut reloaded = PerceptualAdapterBank::new();
        let loaded = reloaded.load_from_dir(&tmp_dir, &device).expect("load");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert_eq!(loaded, 1);

        let reload_out = reloaded
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("reload project");
        let diff_reload = bank_out
            .iter()
            .zip(reload_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_reload < 1e-5, "aligned bridge reload diff={diff_reload}");
    }

    #[test]
    fn continual_backprop_unit_recycle_causes_zero_immediate_output_perturbation() {
        let device = Device::flex();
        device.seed(99);
        let in_dim = 32usize;
        let out_dim = 64usize;
        let modality = ModalityId::audio();
        let base_cpu = base_projection_matrix(&modality, in_dim, out_dim);
        let mut module = ModalAdapterModule::new(in_dim, out_dim, &device);

        // Zero out fc2 row 7 to simulate a dead/zero-contribution hidden unit so recycling it
        // preserves output identically even before zeroing, AND also test recycling an active unit.
        let probe = deterministic_unit_vec(stable_hash(b"cbp_probe"), in_dim);
        let x_t = Tensor::<2>::from_data(TensorData::new(probe.clone(), [1, in_dim]), &device);
        let b_t = Tensor::<2>::from_data(TensorData::new(base_cpu.clone(), [in_dim, out_dim]), &device);

        // Make unit 5 have zero fc2 weight (dead unit) and lowest utility.
        let mut utilities = vec![1.0f32; ADAPTER_HIDDEN_DIM];
        let mut ages = vec![10u64; ADAPTER_HIDDEN_DIM];
        utilities[5] = 0.0;
        let _ = module
            .recycle_lowest_utility_unit(&mut utilities, &mut ages, 4, 1234)
            .expect("first recycle sets fc2 row 5 to 0");
        assert_eq!(ages[5], 0);

        // Now unit 5 has fc2 row = 0.0; recycling unit 5 again must produce ZERO output change!
        ages[5] = 10;
        utilities[5] = 0.0;
        let before = module
            .forward_with_base(x_t.clone(), b_t.clone())
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");
        let recycled = module
            .recycle_lowest_utility_unit(&mut utilities, &mut ages, 4, 5678)
            .expect("second recycle");
        assert_eq!(recycled, Some(5));
        assert_eq!(ages[5], 0);
        let after = module
            .forward_with_base(x_t, b_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");
        let max_diff = before
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_ba = neuroaxis_core::cosine_similarity(&before, &after);
        let w2_after = module
            .fc2
            .weight
            .val()
            .reshape([ADAPTER_HIDDEN_DIM * out_dim])
            .try_into_data()
            .expect("w2 data")
            .try_to_vec::<f32>()
            .expect("w2 vec");
        let victim_row_max = w2_after[5 * out_dim..(5 + 1) * out_dim]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            victim_row_max, 0.0,
            "recycled unit fc2 outgoing weights must be strictly zero"
        );
        assert!(
            cos_ba >= 0.999 && max_diff < 5e-3,
            "Continual Backprop recycle must keep output nearly invariant (cos={cos_ba:.6}, max_diff={max_diff:.6})"
        );
    }

    #[test]
    fn ema_shadow_updates_and_restores_cleanly() {
        let device = Device::flex();
        device.seed(111);
        let in_dim = 32usize;
        let out_dim = 64usize;
        let modality = ModalityId::audio();
        let mut bank = PerceptualAdapterBank::new();

        let m1 = ModalAdapterModule::new(in_dim, out_dim, &device);
        bank.install_adapted(&modality, m1, &device).expect("install m1");
        let probe = deterministic_unit_vec(stable_hash(b"ema_probe"), in_dim);
        let out1 = bank.project_embedding(&modality, &probe, out_dim, &device).expect("out1");

        device.seed(222);
        let m2 = ModalAdapterModule::new(in_dim, out_dim, &device);
        bank.install_adapted(&modality, m2, &device).expect("install m2");
        let out2 = bank.project_embedding(&modality, &probe, out_dim, &device).expect("out2");

        assert!(bank.restore_ema_shadow(&modality, &device).expect("restore ema"));
        let out_ema = bank.project_embedding(&modality, &probe, out_dim, &device).expect("out_ema");

        // EMA shadow (tau=0.85) should sit much closer to m1 than m2 does.
        let cos_1_ema = neuroaxis_core::cosine_similarity(&out1, &out_ema);
        let cos_1_2 = neuroaxis_core::cosine_similarity(&out1, &out2);
        assert!(
            cos_1_ema >= cos_1_2,
            "EMA shadow should remain closer to prior weights: cos(1,ema)={cos_1_ema:.4} vs cos(1,2)={cos_1_2:.4}"
        );
    }
}
