//! M117 (`AUDIO-6`): Dual-stream environmental audio encoder (`HTS-AT-Tiny`, `R-274`,
//! trained with multi-label SigLIP + `BYOL-A` `R-273` view-invariance + `SIGReg` on
//! ESC-50-safe permissive `FSD50K`) and lightweight deterministic VAD / spectral-entropy gate.
//!
//! Keeps frozen `audio_encoder_512d.bpk` (`BcResNet`, Encoder A) untouched for speech while
//! routing environmental / overlapping audio through the dedicated Encoder B tower without
//! interference (Invariant 1: zero hardcoded vocabularies; Invariant 6: no retrocompat shims).

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig2d,
};
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::prelude::*;
use burn::tensor::{DType, Tensor, TensorData, activation};
use neuroaxis_core::{DEFAULT_CONCEPT_DIM, cosine_similarity, l2_normalize};
use neuroaxis_grounding::init_fp32_master_adamw;
use serde::{Deserialize, Serialize};

use crate::WorkspaceError;
use crate::neural_encoders::{
    AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES, waveform_to_log_mel_40x64,
};
use crate::perceptual::read_wav_mono;
use crate::world_model::compute_sigreg_loss;

/// Default filename for the environmental audio encoder checkpoint (`Encoder B`).
pub const AUDIO_ENV_CKPT_BASENAME: &str = "audio_env_encoder";

/// Default number of tokens after the 3-stage Conv2D stem on `[B, 1, 40, 64]` (`10 × 16`).
pub const HTS_AT_TOKEN_COUNT: usize = 160;

/// Default hidden dimension for `HTS-AT-Tiny` (`~8.1M` params).
pub const HTS_AT_D_MODEL: usize = 384;

/// Number of attention heads in each `HTS-AT-Tiny` block.
pub const HTS_AT_N_HEADS: usize = 6;

/// Number of Pre-LN Transformer blocks in `HTS-AT-Tiny`.
pub const HTS_AT_N_LAYERS: usize = 4;

/// Feed-forward expansion width in each `HTS-AT-Tiny` block.
pub const HTS_AT_D_FF: usize = 1536;

/// Helper for `Tensor` L2 normalization along the last dimension (`dim = 1`).
fn l2_normalize_rows(x: Tensor<2>) -> Tensor<2> {
    let norm = x
        .clone()
        .cast(DType::F32)
        .square()
        .sum_dim(1)
        .clamp_min(1e-8)
        .sqrt()
        .cast(x.dtype());
    x / norm
}

/// Deterministic SplitMix64 PRNG helper.
#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn shuffle_indices(indices: &mut [usize], rng: &mut u64) {
    for i in (1..indices.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        indices.swap(i, j);
    }
}

/// Pre-LN Multi-Head Self-Attention block for `HTS-AT-Tiny`.
#[derive(Module, Debug)]
struct HtsAtBlock {
    ln1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl HtsAtBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        let head_dim = d_model / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            ln1: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            ln2: LayerNormConfig::new(d_model).init(device),
            fc1: LinearConfig::new(d_model, d_ff).init(device),
            fc2: LinearConfig::new(d_ff, d_model).init(device),
            n_heads,
            head_dim,
            scale,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, seq, d] = x.dims();
        let h = self.ln1.forward(x.clone());
        let qkv = self.qkv.forward(h);
        let q = qkv
            .clone()
            .slice([0..b, 0..seq, 0..d])
            .reshape([b, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = qkv
            .clone()
            .slice([0..b, 0..seq, d..(2 * d)])
            .reshape([b, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..seq, (2 * d)..(3 * d)])
            .reshape([b, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let attn = q.matmul(k.swap_dims(2, 3)) * self.scale;
        let attn = activation::softmax(attn, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, seq, d]);
        let x = x + self.out_proj.forward(ctx);

        let h2 = self.ln2.forward(x.clone());
        let ff = self.fc2.forward(activation::gelu(self.fc1.forward(h2)));
        x + ff
    }
}

/// Compact `HTS-AT-Tiny` environmental audio tower (`R-274`, `~8.1M` params).
///
/// Maps `[B, 1, 40, 64]` log-mel spectrograms via a 3-stage Conv2D patch stem to
/// `10 × 16 = 160` time-frequency tokens, processes them through 4 Pre-LN Transformer
/// blocks, and pools with a Token-Semantic Attention head into the shared `512d` hub.
#[derive(Module, Debug)]
pub struct EnvironmentalAudioEncoder {
    stem_c1: Conv2d,
    stem_gn1: GroupNorm,
    stem_c2: Conv2d,
    stem_gn2: GroupNorm,
    stem_c3: Conv2d,
    stem_gn3: GroupNorm,
    pos_emb: Param<Tensor<3>>,
    blocks: Vec<HtsAtBlock>,
    ln_final: LayerNorm,
    attn_pool: Linear,
    proj: Linear,
    dim: usize,
}

impl EnvironmentalAudioEncoder {
    /// Creates a new randomly initialized `HTS-AT-Tiny` environmental encoder.
    pub fn new(dim: usize, device: &Device) -> Self {
        let d_model = HTS_AT_D_MODEL;
        let blocks = (0..HTS_AT_N_LAYERS)
            .map(|_| HtsAtBlock::new(d_model, HTS_AT_N_HEADS, HTS_AT_D_FF, device))
            .collect();
        let pos_emb = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([1, HTS_AT_TOKEN_COUNT, d_model], device);
        Self {
            stem_c1: Conv2dConfig::new([1, 64], [3, 3])
                .with_stride([1, 1])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem_gn1: GroupNormConfig::new(8, 64).init(device),
            stem_c2: Conv2dConfig::new([64, 192], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem_gn2: GroupNormConfig::new(16, 192).init(device),
            stem_c3: Conv2dConfig::new([192, d_model], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem_gn3: GroupNormConfig::new(16, d_model).init(device),
            pos_emb,
            blocks,
            ln_final: LayerNormConfig::new(d_model).init(device),
            attn_pool: LinearConfig::new(d_model, 1).init(device),
            proj: LinearConfig::new(d_model, dim).init(device),
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns total number of trainable scalar parameters (`~8.1M`).
    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Forward returning `(z_unit, raw_z)` of shape `[B, dim]`.
    pub fn forward_all(&self, spectrograms: Tensor<4>) -> (Tensor<2>, Tensor<2>) {
        let x = activation::gelu(self.stem_gn1.forward(self.stem_c1.forward(spectrograms)));
        let x = activation::gelu(self.stem_gn2.forward(self.stem_c2.forward(x)));
        let x = activation::gelu(self.stem_gn3.forward(self.stem_c3.forward(x)));
        let [b, c, f, t] = x.dims();
        let seq = f * t;
        let mut h = x.reshape([b, c, seq]).swap_dims(1, 2); // [B, 160, 384]
        h = h + self.pos_emb.val();
        for blk in &self.blocks {
            h = blk.forward(h);
        }
        let h = self.ln_final.forward(h);

        // Token-Semantic Attention Pooling (`R-274`) + mean-pool residual
        let weights = activation::softmax(self.attn_pool.forward(h.clone()), 1); // [B, 160, 1]
        let attn_pooled = (h.clone() * weights).sum_dim(1).reshape([b, c]);
        let mean_pooled = h.mean_dim(1).reshape([b, c]);
        let pooled = (attn_pooled + mean_pooled) * 0.5;
        let raw_z = self.proj.forward(pooled);
        let z_unit = l2_normalize_rows(raw_z.clone());
        (z_unit, raw_z)
    }

    pub fn forward(&self, spectrograms: Tensor<4>) -> Tensor<2> {
        self.forward_all(spectrograms).0
    }

    /// Encodes a flat `[batch_n, 1, 40, 64]` tensor on an already-validated inference model.
    pub fn forward_mel_valid(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let expected_len = batch_n * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        if flat_mel.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} Mel floats for batch_n={batch_n}, got {}",
                flat_mel.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(
                flat_mel.to_vec(),
                [batch_n, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES],
            ),
            infer_device,
        );
        self.forward(t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
    }

    pub fn encode_mel_batch(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let infer_device = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_device);
        valid.forward_mel_valid(flat_mel, batch_n, &infer_device)
    }

    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let mel = waveform_to_log_mel_40x64(samples, sample_rate);
        self.encode_mel_batch(&mel, 1, device)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Number of deterministic acoustic features consumed by the learned 2-head logistic gate.
pub const AUDIO_GATE_FEATURE_DIM: usize = 12;

/// Calibratable thresholds and optional learned 2-head logistic weights for the dual-stream gate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioStreamGateConfig {
    /// Minimum `speech_activity` to mark the speech stream (Encoder A) active.
    pub speech_threshold: f32,
    /// Minimum `env_activity` to mark the environmental stream (Encoder B) active.
    pub env_threshold: f32,
    /// Minimum pure-speech margin (`speech_activity - env_activity`) to bypass Encoder B
    /// completely (`env_weight = 0.0`, preserving frozen Encoder A bit-for-bit).
    pub pure_speech_margin: f32,
    /// Fusion weight on Encoder B when `env_active` and `!speech_active` (pure environmental).
    pub env_only_weight: f32,
    /// Fusion weight on Encoder B when both streams are active (simultaneous overlap).
    pub overlap_env_weight: f32,
    /// Optional learned logistic speech head (`[w0..w11, bias]`, feature standardization folded in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_head: Option<Vec<f32>>,
    /// Optional learned logistic environmental head (`[w0..w11, bias]`, feature standardization folded in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env_head: Option<Vec<f32>>,
}

impl Default for AudioStreamGateConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.42,
            env_threshold: 0.35,
            pure_speech_margin: 0.14,
            env_only_weight: 0.80,
            overlap_env_weight: 0.50,
            speech_head: None,
            env_head: None,
        }
    }
}

/// Extracts 12 deterministic CPU acoustic features from a z-normalized `[40, 64]` log-mel.
pub fn extract_audio_gate_features(mel_40x64: &[f32]) -> [f32; AUDIO_GATE_FEATURE_DIM] {
    let n_mels = AUDIO_MEL_BANDS;
    let n_frames = AUDIO_TIME_FRAMES;
    if mel_40x64.len() != n_mels * n_frames {
        return [0.0; AUDIO_GATE_FEATURE_DIM];
    }
    let ln_mels = (n_mels as f32).ln().max(1e-6);
    let mut e_low = 0.0_f32;
    let mut e_form = 0.0_f32;
    let mut e_sib = 0.0_f32;
    let mut e_high = 0.0_f32;
    let mut e_tot = 0.0_f32;

    let mut entropies = Vec::with_capacity(n_frames);
    let mut frame_speech = [0.0_f32; AUDIO_TIME_FRAMES];
    let mut frame_total = [0.0_f32; AUDIO_TIME_FRAMES];
    let mut active_frames = 0usize;
    let mut quarter_e = [0.0_f32; 4];
    let mut band_sum = [0.0_f32; AUDIO_MEL_BANDS];
    let mut flux_sum = 0.0_f32;
    let mut flux_max = 0.0_f32;

    for t in 0..n_frames {
        let mut sum_p = 0.0_f32;
        let mut sum_sp = 0.0_f32;
        let mut frame_z_sum = 0.0_f32;
        let mut col = [0.0_f32; AUDIO_MEL_BANDS];
        let mut flux_t = 0.0_f32;
        for m in 0..n_mels {
            let raw = mel_40x64[m * n_frames + t];
            frame_z_sum += raw;
            band_sum[m] += raw;
            if t > 0 {
                flux_t += (raw - mel_40x64[m * n_frames + (t - 1)]).abs();
            }
            let p = raw.clamp(-4.0, 6.0).exp();
            col[m] = p;
            sum_p += p;
            if m < 4 {
                e_low += p;
            } else if m < 18 {
                e_form += p;
            } else if m < 30 {
                e_sib += p;
            } else {
                e_high += p;
            }
            if (4..28).contains(&m) {
                sum_sp += p;
            }
        }
        if t > 0 {
            let fn_t = flux_t / (n_mels as f32);
            flux_sum += fn_t;
            if fn_t > flux_max {
                flux_max = fn_t;
            }
        }
        if frame_z_sum / (n_mels as f32) > 0.0 {
            active_frames += 1;
        }
        frame_speech[t] = sum_sp;
        frame_total[t] = sum_p;
        quarter_e[t / (n_frames / 4)] += sum_p;
        e_tot += sum_p;
        if sum_p > 1e-6 {
            let inv = 1.0 / sum_p;
            let mut h = 0.0_f32;
            for &p in &col {
                let q = p * inv;
                if q > 1e-9 {
                    h -= q * q.ln();
                }
            }
            entropies.push((h / ln_mels).clamp(0.0, 1.0));
        }
    }

    let inv_tot = 1.0 / e_tot.max(1e-6);
    let h_mean = if entropies.is_empty() {
        0.5
    } else {
        entropies.iter().sum::<f32>() / (entropies.len() as f32)
    };
    let h_var = if entropies.is_empty() {
        0.0
    } else {
        entropies
            .iter()
            .map(|&h| {
                let d = h - h_mean;
                d * d
            })
            .sum::<f32>()
            / (entropies.len() as f32)
    };
    let h_std = h_var.sqrt();

    let mean_fs = frame_speech.iter().sum::<f32>() / (n_frames as f32);
    let var_fs = frame_speech
        .iter()
        .map(|&v| {
            let d = v - mean_fs;
            d * d
        })
        .sum::<f32>()
        / (n_frames as f32);
    let syllabic_cv = (var_fs.sqrt() / (mean_fs + 1e-6)).clamp(0.0, 3.0) / 1.5;

    let flux_mean = flux_sum / ((n_frames - 1).max(1) as f32);
    let active_frame_frac = (active_frames as f32) / (n_frames as f32);

    let q_norm: [f32; 4] = [
        quarter_e[0] * inv_tot,
        quarter_e[1] * inv_tot,
        quarter_e[2] * inv_tot,
        quarter_e[3] * inv_tot,
    ];
    let q_mean = 0.25_f32;
    let q_std = (q_norm
        .iter()
        .map(|&q| {
            let d = q - q_mean;
            d * d
        })
        .sum::<f32>()
        / 4.0)
        .sqrt();

    let mut band_means: [f32; AUDIO_MEL_BANDS] = [0.0; AUDIO_MEL_BANDS];
    for m in 0..n_mels {
        band_means[m] = band_sum[m] / (n_frames as f32);
    }
    band_means.sort_by(|a, b| a.total_cmp(b));
    let median = 0.5 * (band_means[n_mels / 2 - 1] + band_means[n_mels / 2]);
    let band_peakiness = ((band_means[n_mels - 1] - median) / 4.0).clamp(0.0, 3.0);

    let _ = frame_total;
    [
        (e_low * inv_tot).clamp(0.0, 1.0),
        (e_form * inv_tot).clamp(0.0, 1.0),
        (e_sib * inv_tot).clamp(0.0, 1.0),
        (e_high * inv_tot).clamp(0.0, 1.0),
        h_mean,
        h_std,
        syllabic_cv,
        flux_mean.clamp(0.0, 3.0),
        flux_max.clamp(0.0, 5.0),
        active_frame_frac,
        q_std.clamp(0.0, 1.0),
        band_peakiness,
    ]
}

fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn eval_logistic_head(head: &[f32], feat: &[f32; AUDIO_GATE_FEATURE_DIM]) -> f32 {
    let mut z = head[AUDIO_GATE_FEATURE_DIM];
    for j in 0..AUDIO_GATE_FEATURE_DIM {
        z += head[j] * feat[j];
    }
    sigmoid_f32(z)
}

/// Fits a class-balanced L2-regularized binary logistic regression on standardized features
/// and folds `(mean, std)` back into a 13-element `[w0..w11, bias]` vector.
fn fit_logistic_head(
    x_std: &[[f32; AUDIO_GATE_FEATURE_DIM]],
    y: &[f32],
    mean: &[f32; AUDIO_GATE_FEATURE_DIM],
    std: &[f32; AUDIO_GATE_FEATURE_DIM],
) -> Vec<f32> {
    let n = x_std.len();
    let pos_count = y.iter().filter(|&&v| v > 0.5).count().max(1) as f32;
    let neg_count = y.iter().filter(|&&v| v <= 0.5).count().max(1) as f32;
    let w_pos = (n as f32) / (2.0 * pos_count);
    let w_neg = (n as f32) / (2.0 * neg_count);

    let mut w = [0.0_f32; AUDIO_GATE_FEATURE_DIM];
    let mut b = 0.0_f32;
    let lr = 0.3_f32;
    let l2 = 1e-3_f32;
    let inv_n = 1.0 / (n.max(1) as f32);

    for _ in 0..500 {
        let mut grad_w = [0.0_f32; AUDIO_GATE_FEATURE_DIM];
        let mut grad_b = 0.0_f32;
        for (xi, &yi) in x_std.iter().zip(y.iter()) {
            let mut z = b;
            for j in 0..AUDIO_GATE_FEATURE_DIM {
                z += w[j] * xi[j];
            }
            let sw = if yi > 0.5 { w_pos } else { w_neg };
            let err = (sigmoid_f32(z) - yi) * sw;
            grad_b += err;
            for j in 0..AUDIO_GATE_FEATURE_DIM {
                grad_w[j] += err * xi[j];
            }
        }
        b -= lr * grad_b * inv_n;
        for j in 0..AUDIO_GATE_FEATURE_DIM {
            w[j] -= lr * (grad_w[j] * inv_n + l2 * w[j]);
        }
    }

    // Fold standardization back into raw feature space.
    let mut out = vec![0.0_f32; AUDIO_GATE_FEATURE_DIM + 1];
    let mut b_raw = b;
    for j in 0..AUDIO_GATE_FEATURE_DIM {
        let wj = w[j] / std[j];
        out[j] = wj;
        b_raw -= wj * mean[j];
    }
    out[AUDIO_GATE_FEATURE_DIM] = b_raw;
    out
}

/// Metadata persisted next to `audio_env_encoder_512d.bpk` (`audio_env_encoder_512d.meta.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioEnvEncoderMeta {
    pub param_count: usize,
    pub dim: usize,
    pub gate: AudioStreamGateConfig,
    pub best_val_top1: f32,
    pub best_val_top5: f32,
    pub fsd50k_train_clips: usize,
    pub fsd50k_val_clips: usize,
    pub shared_esc50_ids: usize,
    pub permissive_only: bool,
}

impl AudioEnvEncoderMeta {
    pub fn meta_path_for_ckpt(ckpt_path: &Path) -> std::path::PathBuf {
        ckpt_path.with_extension("meta.json")
    }

    pub fn load_for_ckpt(ckpt_path: &Path) -> Option<Self> {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        let text = fs::read_to_string(meta_path).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub fn save_for_ckpt(&self, ckpt_path: &Path) -> Result<(), WorkspaceError> {
        let meta_path = Self::meta_path_for_ckpt(ckpt_path);
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| WorkspaceError::InvalidConfig(format!("serialize meta failed: {e}")))?;
        fs::write(&meta_path, text).map_err(|e| {
            WorkspaceError::InvalidConfig(format!("write '{}' failed: {e}", meta_path.display()))
        })
    }
}

/// Output of the deterministic VAD / spectral-entropy gate for a single `40×64` log-mel clip.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioGateDecision {
    pub speech_activity: f32,
    pub env_activity: f32,
    pub spectral_entropy: f32,
    pub speech_band_ratio: f32,
    pub syllabic_mod: f32,
    pub speech_active: bool,
    pub env_active: bool,
    pub speech_weight: f32,
    pub env_weight: f32,
}

/// Dual-stream audio representation exposing both stream-specific embeddings and the gated hub vector.
#[derive(Debug, Clone)]
pub struct DualStreamAudioOutput {
    pub fused_embedding: Vec<f32>,
    pub speech_embedding: Option<Vec<f32>>,
    pub env_embedding: Option<Vec<f32>>,
    pub gate: AudioGateDecision,
}

impl DualStreamAudioOutput {
    /// Returns grounded per-stream Plane-1 slots (`M119`) for live `JEPA-2` ingestion.
    ///
    /// When both Encoder A (speech) and Encoder B (environmental) are present:
    /// - Both active (overlap): `[l2_normalize(speech), l2_normalize(env)]`.
    /// - Env only: `[l2_normalize(env)]`.
    /// - Speech only: `[l2_normalize(speech)]`.
    ///
    /// Single-stream fallback returns an empty `Vec` (covered by `frame.embedding`).
    pub fn plane1_slots(&self) -> Vec<Vec<f32>> {
        match (self.speech_embedding.as_deref(), self.env_embedding.as_deref()) {
            (Some(s), Some(e)) => {
                if self.gate.speech_active && self.gate.env_active {
                    vec![l2_normalize(s), l2_normalize(e)]
                } else if self.gate.env_active {
                    vec![l2_normalize(e)]
                } else {
                    vec![l2_normalize(s)]
                }
            }
            _ => Vec::new(),
        }
    }
}

/// Deterministic DSP VAD / spectral-entropy gate routing `40×64` log-mel spectrograms between
/// Encoder A (frozen speech `BcResNet`) and Encoder B (environmental `HTS-AT-Tiny`).
#[derive(Debug, Clone, Default)]
pub struct AudioStreamGate {
    pub config: AudioStreamGateConfig,
}

impl AudioStreamGate {
    pub fn new(config: AudioStreamGateConfig) -> Self {
        Self { config }
    }

    /// Evaluates VAD / spectral-entropy features on a single `40×64` z-normalized log-mel spectrogram.
    pub fn decide(&self, mel_40x64: &[f32]) -> AudioGateDecision {
        let n_mels = AUDIO_MEL_BANDS;
        let n_frames = AUDIO_TIME_FRAMES;
        if mel_40x64.len() != n_mels * n_frames {
            return AudioGateDecision {
                speech_activity: 0.5,
                env_activity: 0.5,
                spectral_entropy: 0.5,
                speech_band_ratio: 0.5,
                syllabic_mod: 0.5,
                speech_active: true,
                env_active: true,
                speech_weight: 0.5,
                env_weight: 0.5,
            };
        }

        // Convert z-normalized log-mel back to strictly positive pseudo-power via exp(clamp(x)).
        let ln_mels = (n_mels as f32).ln().max(1e-6);
        let mut entropy_sum = 0.0_f32;
        let mut speech_energy_total = 0.0_f32;
        let mut full_energy_total = 0.0_f32;
        let mut active_frames = 0usize;
        let mut frame_speech = vec![0.0_f32; n_frames];
        let mut frame_total = vec![0.0_f32; n_frames];

        for t in 0..n_frames {
            let mut sum_p = 0.0_f32;
            let mut sum_sp = 0.0_f32;
            let mut col = [0.0_f32; AUDIO_MEL_BANDS];
            for (m, col_m) in col.iter_mut().enumerate().take(n_mels) {
                let v = mel_40x64[m * n_frames + t].clamp(-4.0, 6.0);
                let p = v.exp();
                *col_m = p;
                sum_p += p;
                // Mel bands 4..28 cover speech fundamentals through sibilants (s, sh, f, ch).
                if (4..28).contains(&m) {
                    sum_sp += p;
                }
            }
            frame_speech[t] = sum_sp;
            frame_total[t] = sum_p;
            full_energy_total += sum_p;
            speech_energy_total += sum_sp;
            if sum_p > 1e-6 {
                let mut h = 0.0_f32;
                let inv = 1.0 / sum_p;
                for &p in &col {
                    let q = p * inv;
                    if q > 1e-9 {
                        h -= q * q.ln();
                    }
                }
                entropy_sum += (h / ln_mels).clamp(0.0, 1.0);
                active_frames += 1;
            }
        }

        let spectral_entropy = if active_frames > 0 {
            entropy_sum / (active_frames as f32)
        } else {
            0.5
        };
        let speech_band_ratio = (speech_energy_total / full_energy_total.max(1e-6)).clamp(0.0, 1.0);

        // Temporal syllabic modulation in speech band (CV of frame-level speech energy).
        let mean_fs = frame_speech.iter().sum::<f32>() / (n_frames as f32);
        let var_fs = frame_speech
            .iter()
            .map(|&v| {
                let d = v - mean_fs;
                d * d
            })
            .sum::<f32>()
            / (n_frames as f32);
        let cv_speech = (var_fs.sqrt() / (mean_fs + 1e-6)).clamp(0.0, 3.0);
        let syllabic_mod = (cv_speech / 1.5).clamp(0.0, 1.0);

        // High-frequency / sub-bass environmental spread outside bands 4..28.
        let extreme_band_ratio = (1.0 - speech_band_ratio).clamp(0.0, 1.0);

        // Background-fill / sustained energy floor: environmental beds fill most frames,
        // whereas isolated 1s spoken words are surrounded by low-energy silence frames.
        let mean_ft = frame_total.iter().sum::<f32>() / (n_frames as f32);
        let filled_frames = frame_total
            .iter()
            .filter(|&&ft| ft > 0.15 * mean_ft)
            .count();
        let bg_fill = (filled_frames as f32 / (n_frames as f32)).clamp(0.0, 1.0);

        // Combine cues into bounded [0, 1] stream activity scores.
        // Speech favors mid-band concentration + syllabic modulation + moderate entropy.
        let mid_focus = ((speech_band_ratio - 0.30) / 0.55).clamp(0.0, 1.0);
        let speech_entropy_fit = (1.0 - (spectral_entropy - 0.58).abs() * 1.8).clamp(0.0, 1.0);
        let speech_activity =
            (0.45 * mid_focus + 0.35 * syllabic_mod + 0.20 * speech_entropy_fit).clamp(0.0, 1.0);

        // Environmental sounds cover broader/extreme bands, broadband or tonal entropy,
        // or sustained background fill across frames.
        let env_spread = ((extreme_band_ratio - 0.12) / 0.50).clamp(0.0, 1.0);
        let env_entropy = ((spectral_entropy - 0.62) / 0.35)
            .clamp(0.0, 1.0)
            .max(((0.42 - spectral_entropy) / 0.32).clamp(0.0, 1.0));
        let env_activity =
            (0.48 * env_spread + 0.30 * env_entropy + 0.22 * bg_fill).clamp(0.0, 1.0);

        let cfg = &self.config;
        if let (Some(sh), Some(eh)) = (cfg.speech_head.as_deref(), cfg.env_head.as_deref()) {
            if sh.len() == AUDIO_GATE_FEATURE_DIM + 1 && eh.len() == AUDIO_GATE_FEATURE_DIM + 1 {
                let feats = extract_audio_gate_features(mel_40x64);
                let sp_prob = eval_logistic_head(sh, &feats);
                let env_prob = eval_logistic_head(eh, &feats);
                let s_act = sp_prob >= cfg.speech_threshold;
                let e_act = env_prob >= cfg.env_threshold;
                let (speech_active, env_active, speech_weight, env_weight) = match (s_act, e_act) {
                    (true, false) => (true, false, 1.0, 0.0),
                    (true, true) => {
                        let ew = cfg.overlap_env_weight.clamp(0.0, 1.0);
                        (true, true, 1.0 - ew, ew)
                    }
                    (false, true) => {
                        let ew = cfg.env_only_weight.clamp(0.0, 1.0);
                        (false, true, 1.0 - ew, ew)
                    }
                    (false, false) => (true, false, 1.0, 0.0),
                };
                return AudioGateDecision {
                    speech_activity: sp_prob,
                    env_activity: env_prob,
                    spectral_entropy: feats[4],
                    speech_band_ratio: (feats[1] + feats[2]).clamp(0.0, 1.0),
                    syllabic_mod: feats[6].clamp(0.0, 1.0),
                    speech_active,
                    env_active,
                    speech_weight,
                    env_weight,
                };
            }
        }

        let pure_speech = speech_activity >= cfg.speech_threshold
            && (speech_activity - env_activity) >= cfg.pure_speech_margin
            && env_activity < cfg.env_threshold;

        let (speech_active, env_active, speech_weight, env_weight) = if pure_speech {
            (true, false, 1.0, 0.0)
        } else {
            let s_act = speech_activity >= cfg.speech_threshold;
            let e_act = env_activity >= cfg.env_threshold || !s_act;
            match (s_act, e_act) {
                (true, true) => {
                    let ew = cfg.overlap_env_weight.clamp(0.0, 1.0);
                    (true, true, 1.0 - ew, ew)
                }
                (false, true) => {
                    let ew = cfg.env_only_weight.clamp(0.0, 1.0);
                    (false, true, 1.0 - ew, ew)
                }
                (true, false) => (true, false, 1.0, 0.0),
                (false, false) => (true, true, 0.5, 0.5),
            }
        };

        AudioGateDecision {
            speech_activity,
            env_activity,
            spectral_entropy,
            speech_band_ratio,
            syllabic_mod,
            speech_active,
            env_active,
            speech_weight,
            env_weight,
        }
    }

    /// Calibrates a 12-feature learned 2-head binary logistic gate on train-only
    /// speech, environmental, and synthetic 0 dB overlap log-mels.
    ///
    /// Prioritizes pure-speech bypass (`env_weight == 0.0` on `>= 98%` of speech train clips)
    /// and overlap detection (`speech_active && env_active` on `>= 88%` of 0 dB mixes).
    pub fn calibrate(
        speech_train_mels: &[Vec<f32>],
        env_train_mels: &[Vec<f32>],
        overlap_mix_mels: &[Vec<f32>],
    ) -> AudioStreamGateConfig {
        let default_gate = Self::default();
        if speech_train_mels.is_empty() || env_train_mels.is_empty() {
            return default_gate.config;
        }

        let sp_feats: Vec<[f32; AUDIO_GATE_FEATURE_DIM]> = speech_train_mels
            .iter()
            .map(|m| extract_audio_gate_features(m))
            .collect();
        let env_feats: Vec<[f32; AUDIO_GATE_FEATURE_DIM]> = env_train_mels
            .iter()
            .map(|m| extract_audio_gate_features(m))
            .collect();
        let ov_feats: Vec<[f32; AUDIO_GATE_FEATURE_DIM]> = overlap_mix_mels
            .iter()
            .map(|m| extract_audio_gate_features(m))
            .collect();

        let total_n = sp_feats.len() + env_feats.len() + ov_feats.len();
        let mut x_raw = Vec::with_capacity(total_n);
        let mut y_sp = Vec::with_capacity(total_n);
        let mut y_env = Vec::with_capacity(total_n);
        for f in &sp_feats {
            x_raw.push(*f);
            y_sp.push(1.0);
            y_env.push(0.0);
        }
        for f in &env_feats {
            x_raw.push(*f);
            y_sp.push(0.0);
            y_env.push(1.0);
        }
        for f in &ov_feats {
            x_raw.push(*f);
            y_sp.push(1.0);
            y_env.push(1.0);
        }

        let mut mean = [0.0_f32; AUDIO_GATE_FEATURE_DIM];
        let inv_n = 1.0 / (total_n.max(1) as f32);
        for row in &x_raw {
            for j in 0..AUDIO_GATE_FEATURE_DIM {
                mean[j] += row[j];
            }
        }
        for m in &mut mean {
            *m *= inv_n;
        }
        let mut std = [0.0_f32; AUDIO_GATE_FEATURE_DIM];
        for row in &x_raw {
            for j in 0..AUDIO_GATE_FEATURE_DIM {
                let d = row[j] - mean[j];
                std[j] += d * d;
            }
        }
        for s in &mut std {
            *s = (*s * inv_n).sqrt().max(1e-4);
        }
        let x_std: Vec<[f32; AUDIO_GATE_FEATURE_DIM]> = x_raw
            .iter()
            .map(|row| {
                let mut r = [0.0_f32; AUDIO_GATE_FEATURE_DIM];
                for j in 0..AUDIO_GATE_FEATURE_DIM {
                    r[j] = (row[j] - mean[j]) / std[j];
                }
                r
            })
            .collect();

        let speech_head = fit_logistic_head(&x_std, &y_sp, &mean, &std);
        let env_head = fit_logistic_head(&x_std, &y_env, &mean, &std);

        let sp_probs: Vec<(f32, f32)> = sp_feats
            .iter()
            .map(|f| (eval_logistic_head(&speech_head, f), eval_logistic_head(&env_head, f)))
            .collect();
        let env_probs: Vec<(f32, f32)> = env_feats
            .iter()
            .map(|f| (eval_logistic_head(&speech_head, f), eval_logistic_head(&env_head, f)))
            .collect();
        let ov_probs: Vec<(f32, f32)> = ov_feats
            .iter()
            .map(|f| (eval_logistic_head(&speech_head, f), eval_logistic_head(&env_head, f)))
            .collect();

        let sp_n = sp_probs.len() as f32;
        let env_n = env_probs.len() as f32;
        let ov_n = ov_probs.len().max(1) as f32;

        let mut best_feasible: Option<(f32, f32, f32)> = None;
        let mut best_fallback: Option<(f32, f32, f32)> = None;

        for s_i in 0..=40 {
            let sp_th = 0.10 + (s_i as f32) * 0.02;
            for e_i in 0..=40 {
                let en_th = 0.10 + (e_i as f32) * 0.02;
                let sp_bypass = sp_probs
                    .iter()
                    .filter(|&&(_p_sp, p_env)| p_env < en_th)
                    .count() as f32
                    / sp_n;
                let env_act = env_probs
                    .iter()
                    .filter(|&&(_p_sp, p_env)| p_env >= en_th)
                    .count() as f32
                    / env_n;
                let env_pure = env_probs
                    .iter()
                    .filter(|&&(p_sp, p_env)| p_sp < sp_th && p_env >= en_th)
                    .count() as f32
                    / env_n;
                let ov_both = if ov_probs.is_empty() {
                    env_act
                } else {
                    ov_probs
                        .iter()
                        .filter(|&&(p_sp, p_env)| p_sp >= sp_th && p_env >= en_th)
                        .count() as f32
                        / ov_n
                };
                // Tiny margin-centering tie-breaker so ties pick thresholds near 0.50
                // instead of hugging the 0.10 grid floor.
                let center_tie = -0.005 * (sp_th - 0.5).abs() - 0.005 * (en_th - 0.5).abs();
                if sp_bypass >= 0.990 && ov_both >= 0.82 && env_pure >= 0.40 {
                    let score = 2.0 * env_pure + env_act + ov_both + sp_bypass + center_tie;
                    if best_feasible.is_none_or(|(bs, _, _)| score > bs) {
                        best_feasible = Some((score, sp_th, en_th));
                    }
                } else {
                    let score = 8.0 * sp_bypass.min(0.995)
                        + 4.0 * ov_both.min(0.85)
                        + 1.5 * env_pure
                        + env_act
                        + center_tie;
                    if best_fallback.is_none_or(|(bs, _, _)| score > bs) {
                        best_fallback = Some((score, sp_th, en_th));
                    }
                }
            }
        }

        let (_, speech_threshold, env_threshold) = best_feasible
            .or(best_fallback)
            .unwrap_or((0.0, 0.5, 0.5));

        AudioStreamGateConfig {
            speech_threshold,
            env_threshold,
            pure_speech_margin: 0.0,
            env_only_weight: 1.0,
            overlap_env_weight: 0.45,
            speech_head: Some(speech_head),
            env_head: Some(env_head),
        }
    }

    /// Fuses optional Encoder A (speech) and Encoder B (environmental) vectors according to `gate`.
    /// When `gate.env_weight == 0.0`, returns Encoder A verbatim (zero regression on pure speech).
    /// When blending both streams, applies `M119` `RMSNorm` to each stream prior to weighting.
    pub fn fuse(
        &self,
        speech_emb: Option<&[f32]>,
        env_emb: Option<&[f32]>,
        gate: AudioGateDecision,
    ) -> Vec<f32> {
        match (speech_emb, env_emb) {
            (Some(s), Some(e)) if s.len() == e.len() => {
                if gate.env_weight <= 1e-6 {
                    s.to_vec()
                } else if gate.speech_weight <= 1e-6 {
                    e.to_vec()
                } else {
                    let s_norm = crate::fusion_hygiene::rms_normalize_slice(s, 1e-6);
                    let e_norm = crate::fusion_hygiene::rms_normalize_slice(e, 1e-6);
                    let mixed: Vec<f32> = s_norm
                        .iter()
                        .zip(e_norm.iter())
                        .map(|(&sv, &ev)| gate.speech_weight * sv + gate.env_weight * ev)
                        .collect();
                    l2_normalize(&mixed)
                }
            }
            (Some(s), _) => s.to_vec(),
            (None, Some(e)) => e.to_vec(),
            (None, None) => Vec::new(),
        }
    }
}

/// Mixes two z-normalized `[40, 64]` log-mel spectrograms at ~0 dB in the pseudo-power domain
/// and re-normalizes per clip (matching `waveform_to_log_mel_40x64` scale).
pub fn mix_log_mels_0db(mel_a: &[f32], mel_b: &[f32]) -> Vec<f32> {
    let n = mel_a.len().min(mel_b.len());
    if n == 0 {
        return Vec::new();
    }
    let mut mixed = Vec::with_capacity(n);
    for i in 0..n {
        let pa = mel_a[i].clamp(-4.0, 6.0).exp();
        let pb = mel_b[i].clamp(-4.0, 6.0).exp();
        mixed.push((pa + pb).max(1e-9).ln());
    }
    let mean = mixed.iter().sum::<f32>() / (n as f32);
    let var = mixed
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (n as f32);
    let std = var.sqrt().max(1e-5);
    for v in &mut mixed {
        *v = (*v - mean) / std;
    }
    mixed
}

/// A labeled FSD50K sample with precomputed `40×64` log-mel and multi-label class indices.
#[derive(Debug, Clone)]
pub struct Fsd50kLabeledSample {
    pub freesound_id: String,
    pub mel_40x64: Vec<f32>,
    pub class_indices: Vec<usize>,
}

/// Binary cache header for fast FSD50K log-mel reloads.
const FSD50K_MEL_CACHE_MAGIC: &[u8; 8] = b"NFSDMEL1";

/// Loads ESC-50-safe permissive FSD50K clips with multi-label indices, backed by an optional
/// flat binary cache (`data/cache/fsd50k_permissive_mels_40x64.bin`).
pub fn load_fsd50k_labeled_mels(
    audio_dir: &Path,
    entries: &[neuroaxis_ingest::Fsd50kClipEntry],
    vocab: &[String],
    max_clips: usize,
    cache_path: Option<&Path>,
) -> Result<Vec<Fsd50kLabeledSample>, WorkspaceError> {
    use std::collections::HashMap;
    let vocab_map: HashMap<&str, usize> = vocab
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mel_len = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;

    let mut cached: HashMap<String, Vec<f32>> = HashMap::new();
    if let Some(cp) = cache_path {
        if cp.is_file() {
            if let Ok(file) = File::open(cp) {
                let mut rdr = BufReader::new(file);
                let mut magic = [0u8; 8];
                if rdr.read_exact(&mut magic).is_ok() && &magic == FSD50K_MEL_CACHE_MAGIC {
                    let mut count_buf = [0u8; 4];
                    if rdr.read_exact(&mut count_buf).is_ok() {
                        let count = u32::from_le_bytes(count_buf) as usize;
                        cached.reserve(count);
                        for _ in 0..count {
                            let mut id_len_buf = [0u8; 2];
                            if rdr.read_exact(&mut id_len_buf).is_err() {
                                break;
                            }
                            let id_len = u16::from_le_bytes(id_len_buf) as usize;
                            let mut id_bytes = vec![0u8; id_len];
                            if rdr.read_exact(&mut id_bytes).is_err() {
                                break;
                            }
                            let Ok(id) = String::from_utf8(id_bytes) else {
                                break;
                            };
                            let mut mel_bytes = vec![0u8; mel_len * 4];
                            if rdr.read_exact(&mut mel_bytes).is_err() {
                                break;
                            }
                            let mel: Vec<f32> = mel_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|b| f32::from_le_bytes(*b))
                                .collect();
                            cached.insert(id, mel);
                        }
                    }
                }
            }
        }
    }

    let limit = if max_clips == 0 {
        entries.len()
    } else {
        max_clips.min(entries.len())
    };
    let mut samples = Vec::with_capacity(limit);
    let mut cache_dirty = false;

    for entry in entries.iter().take(limit) {
        let mut class_indices: Vec<usize> = entry
            .labels
            .iter()
            .filter_map(|l| vocab_map.get(l.as_str()).copied())
            .collect();
        class_indices.sort_unstable();
        class_indices.dedup();
        if class_indices.is_empty() {
            continue;
        }
        let mel = if let Some(m) = cached.get(&entry.freesound_id) {
            m.clone()
        } else {
            let wav_path = audio_dir.join(format!("{}.wav", entry.freesound_id));
            if !wav_path.exists() {
                continue;
            }
            let Ok((pcm, sr)) = read_wav_mono(&wav_path) else {
                continue;
            };
            if pcm.is_empty() {
                continue;
            }
            let m = waveform_to_log_mel_40x64(&pcm, sr);
            if cache_path.is_some() {
                cached.insert(entry.freesound_id.clone(), m.clone());
                cache_dirty = true;
            }
            m
        };
        samples.push(Fsd50kLabeledSample {
            freesound_id: entry.freesound_id.clone(),
            mel_40x64: mel,
            class_indices,
        });
    }

    if cache_dirty {
        if let Some(cp) = cache_path {
            if let Some(parent) = cp.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(file) = File::create(cp) {
                let mut w = BufWriter::new(file);
                let _ = w.write_all(FSD50K_MEL_CACHE_MAGIC);
                let _ = w.write_all(&(cached.len() as u32).to_le_bytes());
                for (id, mel) in &cached {
                    let ib = id.as_bytes();
                    if ib.len() > u16::MAX as usize || mel.len() != mel_len {
                        continue;
                    }
                    let _ = w.write_all(&(ib.len() as u16).to_le_bytes());
                    let _ = w.write_all(ib);
                    for &v in mel {
                        let _ = w.write_all(&v.to_le_bytes());
                    }
                }
                let _ = w.flush();
            }
        }
    }

    Ok(samples)
}

/// Lightweight SpecAugment + time-roll + gain jitter for `BYOL-A` (`R-273`) views.
fn augment_mel_byol_view(src: &[f32], rng: &mut u64) -> Vec<f32> {
    let n_mels = AUDIO_MEL_BANDS;
    let n_frames = AUDIO_TIME_FRAMES;
    let mut out = vec![0.0_f32; n_mels * n_frames];
    let shift = ((next_u64(rng) as usize) % 17) as isize - 8;
    let gain = 0.80 + 0.40 * rand_f32(rng);
    let bias = (rand_f32(rng) - 0.5) * 0.12;
    for m in 0..n_mels {
        for t in 0..n_frames {
            let st = (t as isize - shift).rem_euclid(n_frames as isize) as usize;
            out[m * n_frames + t] = src[m * n_frames + st] * gain + bias;
        }
    }
    // Mild frequency mask
    if rand_f32(rng) < 0.75 {
        let f_w = 1 + (next_u64(rng) as usize) % 5;
        let f_0 = (next_u64(rng) as usize) % n_mels.saturating_sub(f_w).max(1);
        for m in f_0..(f_0 + f_w).min(n_mels) {
            for t in 0..n_frames {
                out[m * n_frames + t] = 0.0;
            }
        }
    }
    // Mild time mask
    if rand_f32(rng) < 0.75 {
        let t_w = 2 + (next_u64(rng) as usize) % 9;
        let t_0 = (next_u64(rng) as usize) % n_frames.saturating_sub(t_w).max(1);
        for m in 0..n_mels {
            for t in t_0..(t_0 + t_w).min(n_frames) {
                out[m * n_frames + t] = 0.0;
            }
        }
    }
    out
}

/// Configuration for training `EnvironmentalAudioEncoder` (`M117`).
#[derive(Debug, Clone)]
pub struct EnvAudioTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub siglip_weight: f32,
    pub centroid_weight: f32,
    pub byol_weight: f32,
    pub sigreg_weight: f32,
    pub seed: u64,
    /// Optional path to persist the best-scoring checkpoint immediately after each improving epoch.
    pub save_best_path: Option<std::path::PathBuf>,
    /// Optional train-only speech log-mels mixed at 0 dB into environmental training views
    /// to harden Encoder B against simultaneous speech overlap.
    pub overlap_speech_mels: Vec<Vec<f32>>,
    /// Probability of applying 0 dB speech-overlap mixing to a training sample when
    /// `overlap_speech_mels` is non-empty.
    pub overlap_speech_prob: f32,
    /// Optional cap on the number of class prototypes used when scoring `val_samples`
    /// (e.g. score `FSD50K val` strictly against the first 200 FSD50K classes when calibrating
    /// with extra classes appended).
    pub eval_class_limit: Option<usize>,
    /// When true, return the final cosine-annealed epoch instead of early-stopping on `val_top1`.
    pub keep_final_epoch: bool,
}

impl Default for EnvAudioTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 35,
            batch_size: 128,
            max_lr: 5e-4,
            min_lr: 2e-5,
            weight_decay: 1e-2,
            siglip_weight: 1.0,
            centroid_weight: 0.6,
            byol_weight: 0.25,
            sigreg_weight: 0.05,
            seed: 0x0117_a0d1_0001_2026,
            save_best_path: None,
            overlap_speech_mels: Vec::new(),
            overlap_speech_prob: 0.25,
            eval_class_limit: None,
            keep_final_epoch: false,
        }
    }
}

/// Per-epoch telemetry for `EnvironmentalAudioEncoder` training.
#[derive(Debug, Clone)]
pub struct EnvAudioEpochReport {
    pub epoch: usize,
    pub total_loss: f32,
    pub siglip_loss: f32,
    pub centroid_loss: f32,
    pub byol_loss: f32,
    pub sigreg_loss: f32,
    pub val_top1: f32,
    pub val_top5: f32,
    pub val_cos: f32,
    pub lr: f64,
    pub elapsed_secs: f64,
}

/// Evaluates an `EnvironmentalAudioEncoder` on multi-label FSD50K val samples:
/// a prediction is Top-k correct if its k highest-cosine vocabulary prototypes contain
/// at least one ground-truth label for the clip.
pub fn evaluate_fsd50k_multilabel(
    model: &EnvironmentalAudioEncoder,
    samples: &[Fsd50kLabeledSample],
    class_embs: &[Vec<f32>],
    device: &Device,
) -> Result<(f32, f32, f32), WorkspaceError> {
    if samples.is_empty() || class_embs.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;

    let mut top1 = 0usize;
    let mut top5 = 0usize;
    let mut cos_sum = 0.0_f32;
    let mut total = 0usize;

    for chunk in samples.chunks(128) {
        let mut flat = Vec::with_capacity(chunk.len() * mel_stride);
        for s in chunk {
            flat.extend_from_slice(&s.mel_40x64);
        }
        let embs = valid.forward_mel_valid(&flat, chunk.len(), &infer_device)?;
        for (i, sample) in chunk.iter().enumerate() {
            if sample.class_indices.is_empty() {
                continue;
            }
            let z = &embs[i * dim..(i + 1) * dim];
            let mut best_pos_cos = f32::NEG_INFINITY;
            for &cls in &sample.class_indices {
                if let Some(ce) = class_embs.get(cls) {
                    let c = cosine_similarity(z, ce);
                    if c > best_pos_cos {
                        best_pos_cos = c;
                    }
                }
            }
            if !best_pos_cos.is_finite() {
                continue;
            }
            let higher = class_embs
                .iter()
                .filter(|ce| cosine_similarity(z, ce) > best_pos_cos + 1e-6)
                .count();
            if higher == 0 {
                top1 += 1;
            }
            if higher < 5 {
                top5 += 1;
            }
            cos_sum += best_pos_cos;
            total += 1;
        }
    }
    let n = total.max(1) as f32;
    Ok((top1 as f32 / n, top5 as f32 / n, cos_sum / n))
}

/// Trains `EnvironmentalAudioEncoder` (`HTS-AT-Tiny`) on ESC-50-safe permissive FSD50K using:
/// 1. Multi-label positive-weighted pairwise **SigLIP** BCE against frozen `grounding_512d.bpk` prototypes.
/// 2. Multi-label semantic centroid cosine alignment.
/// 3. **`BYOL-A` (`R-273`)** symmetric stop-grad view-invariance.
/// 4. Isotropic **`SIGReg`** (`LeJEPA`).
pub fn train_environmental_audio_encoder(
    model: EnvironmentalAudioEncoder,
    train_samples: &[Fsd50kLabeledSample],
    val_samples: &[Fsd50kLabeledSample],
    class_embs: &[Vec<f32>],
    cfg: &EnvAudioTrainConfig,
    train_device: &Device,
    mut on_epoch: impl FnMut(&EnvAudioEpochReport),
) -> Result<(EnvironmentalAudioEncoder, Vec<EnvAudioEpochReport>), WorkspaceError> {
    if train_samples.len() < 4 || class_embs.is_empty() || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_environmental_audio_encoder requires non-empty train_samples, class_embs, and epochs > 0"
                .to_string(),
        ));
    }
    let dim = model.dim();
    let num_classes = class_embs.len();
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    let bs = cfg.batch_size.max(4).min(train_samples.len());
    let mut model = model.to_device(train_device).train();
    let mut opt = init_fp32_master_adamw(
        cfg.weight_decay,
        Some(GradientClippingConfig::Norm(1.0)),
    );

    let mut c_flat = Vec::with_capacity(num_classes * dim);
    for emb in class_embs {
        c_flat.extend_from_slice(&l2_normalize(emb));
    }
    let class_matrix_t =
        Tensor::<2>::from_data(TensorData::new(c_flat, [num_classes, dim]), train_device)
            .transpose()
            .cast(DType::F32);

    // Positive weight for sparse multi-label SigLIP BCE (typical clip has ~2-3 / 200 active labels).
    let avg_pos = train_samples
        .iter()
        .map(|s| s.class_indices.len() as f32)
        .sum::<f32>()
        / (train_samples.len() as f32);
    let pos_weight = ((num_classes as f32 - avg_pos).max(1.0) / avg_pos.max(1.0))
        .sqrt()
        .clamp(2.0, 12.0);
    let tau = 14.0_f32;
    let logit_bias = -2.5_f32;

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng = cfg.seed;
    let mut step_counter = 0u64;
    let mut best_score = -1.0_f32;
    let mut best_model: Option<EnvironmentalAudioEncoder> = None;
    let mut reports = Vec::with_capacity(cfg.epochs);

    for epoch in 0..cfg.epochs {
        let t0 = Instant::now();
        shuffle_indices(&mut order, &mut rng);

        let lr = if cfg.epochs > 4 && epoch < 2 {
            cfg.min_lr + (cfg.max_lr - cfg.min_lr) * ((epoch + 1) as f64 / 2.0)
        } else {
            let decay_epochs = cfg.epochs.saturating_sub(2).max(1);
            let prog = if decay_epochs <= 1 {
                1.0
            } else {
                (epoch.saturating_sub(2) as f64) / ((decay_epochs - 1) as f64)
            };
            cfg.min_lr
                + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };

        let mut total_sum = 0.0_f32;
        let mut siglip_sum = 0.0_f32;
        let mut cent_sum = 0.0_f32;
        let mut byol_sum = 0.0_f32;
        let mut sigreg_sum = 0.0_f32;
        let mut steps = 0usize;

        for batch_idx in order.chunks(bs) {
            if batch_idx.len() < 4 {
                continue;
            }
            let b = batch_idx.len();
            let mut mel1_flat = Vec::with_capacity(b * mel_stride);
            let mut mel2_flat = Vec::with_capacity(b * mel_stride);
            let mut y_multi = vec![0.0_f32; b * num_classes];
            let mut cent_flat = vec![0.0_f32; b * dim];

            for (row, &idx_a) in batch_idx.iter().enumerate() {
                let sa = &train_samples[idx_a];
                let mut v1 = augment_mel_byol_view(&sa.mel_40x64, &mut rng);
                let mut v2 = augment_mel_byol_view(&sa.mel_40x64, &mut rng);
                if rand_f32(&mut rng) < 0.5 {
                    // Intra-domain Mixup across FSD50K clips
                    let idx_b = batch_idx[(next_u64(&mut rng) as usize) % b];
                    let sb = &train_samples[idx_b];
                    let lam = 0.35 + 0.55 * rand_f32(&mut rng);
                    let one_m = 1.0 - lam;
                    for (dst, &src) in v1.iter_mut().zip(sb.mel_40x64.iter()) {
                        *dst = lam * *dst + one_m * src;
                    }
                    let sb_v2 = augment_mel_byol_view(&sb.mel_40x64, &mut rng);
                    for (dst, &src) in v2.iter_mut().zip(sb_v2.iter()) {
                        *dst = lam * *dst + one_m * src;
                    }
                    for &c in &sa.class_indices {
                        y_multi[row * num_classes + c] += lam;
                    }
                    for &c in &sb.class_indices {
                        y_multi[row * num_classes + c] += one_m;
                    }
                } else {
                    for &c in &sa.class_indices {
                        y_multi[row * num_classes + c] = 1.0;
                    }
                }
                // Build L2-normalized semantic centroid target for this clip.
                let row_y = &mut y_multi[row * num_classes..(row + 1) * num_classes];
                let mut c_vec = &mut cent_flat[row * dim..(row + 1) * dim];
                for (c, w) in row_y.iter_mut().enumerate() {
                    if *w > 1.0 {
                        *w = 1.0;
                    }
                    if *w > 0.0 {
                        let emb = &class_embs[c];
                        for (dst, &ev) in c_vec.iter_mut().zip(emb.iter()) {
                            *dst += *w * ev;
                        }
                    }
                }
                let norm = c_vec
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6);
                for dst in c_vec.iter_mut() {
                    *dst /= norm;
                }
                let _ = &mut c_vec;

                if !cfg.overlap_speech_mels.is_empty()
                    && rand_f32(&mut rng) < cfg.overlap_speech_prob
                {
                    // Mix environmental views with a random train-only speech clip at 0 dB while
                    // keeping only the environmental target (teaches speech-overlap invariance).
                    let sp_idx = (next_u64(&mut rng) as usize) % cfg.overlap_speech_mels.len();
                    let sp_mel = &cfg.overlap_speech_mels[sp_idx];
                    v1 = mix_log_mels_0db(&v1, sp_mel);
                    v2 = mix_log_mels_0db(&v2, sp_mel);
                }

                mel1_flat.extend_from_slice(&v1);
                mel2_flat.extend_from_slice(&v2);
            }

            let m1 = Tensor::<4>::from_data(
                TensorData::new(mel1_flat, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                train_device,
            );
            let m2 = Tensor::<4>::from_data(
                TensorData::new(mel2_flat, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                train_device,
            );
            let y_t =
                Tensor::<2>::from_data(TensorData::new(y_multi, [b, num_classes]), train_device)
                    .cast(DType::F32);
            let cent_t =
                Tensor::<2>::from_data(TensorData::new(cent_flat, [b, dim]), train_device)
                    .cast(DType::F32);

            let (z1, raw1) = model.forward_all(m1);
            let (z2, _) = model.forward_all(m2);
            let z1_f = z1.cast(DType::F32);
            let z2_f = z2.cast(DType::F32);

            // 1. Multi-label positive-weighted SigLIP BCE loss in FP32
            let logits = z1_f.clone().matmul(class_matrix_t.clone()) * tau + logit_bias;
            let p = activation::sigmoid(logits).clamp(1e-6, 1.0 - 1e-6);
            let pos_term = y_t.clone() * p.clone().log() * (-pos_weight);
            let neg_term = (Tensor::<2>::ones([b, num_classes], train_device).cast(DType::F32) - y_t)
                * (Tensor::<2>::ones([b, num_classes], train_device).cast(DType::F32) - p).log()
                * (-1.0_f32);
            let siglip_loss = (pos_term + neg_term).mean();

            // 2. Semantic centroid cosine alignment
            let cent_cos = (z1_f.clone() * cent_t).sum_dim(1).mean();
            let cent_loss = (Tensor::<1>::ones([1], train_device).cast(DType::F32) - cent_cos).mean();

            // 3. BYOL-A symmetric stop-gradient view invariance
            let byol_12 = (z1_f.clone() * z2_f.clone().detach()).sum_dim(1).mean();
            let byol_21 = (z2_f * z1_f.detach()).sum_dim(1).mean();
            let byol_loss = (Tensor::<1>::ones([1], train_device).cast(DType::F32)
                - (byol_12 + byol_21) * 0.5)
                .mean();

            // 4. Isotropic SIGReg regularizer on raw latents (native training dtype so
            // projection matrix and `raw1` match under mixed precision `F16`/`BF16`).
            step_counter += 1;
            let sigreg_loss =
                compute_sigreg_loss(raw1, 32, cfg.seed.wrapping_add(step_counter)).cast(DType::F32);

            let loss = siglip_loss.clone() * cfg.siglip_weight
                + cent_loss.clone() * cfg.centroid_weight
                + byol_loss.clone() * cfg.byol_weight
                + sigreg_loss.clone() * cfg.sigreg_weight;

            let total_v = loss
                .clone()
                .try_into_data()
                .ok()
                .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN);
            if !total_v.is_finite() {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "non-finite loss ({total_v}) at epoch {} step {}",
                    epoch + 1,
                    steps + 1
                )));
            }

            let grads = loss.backward();
            let grads = burn::optim::GradientsParams::from_grads(grads, &model);
            model = opt.step(lr, model, grads);

            let read_scalar = |t: Tensor<1>| -> f32 {
                t.try_into_data()
                    .ok()
                    .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0)
            };
            total_sum += total_v;
            siglip_sum += read_scalar(siglip_loss);
            cent_sum += read_scalar(cent_loss);
            byol_sum += read_scalar(byol_loss);
            sigreg_sum += read_scalar(sigreg_loss);
            steps += 1;
        }

        let inv_steps = 1.0 / (steps.max(1) as f32);
        let (val_top1, val_top5, val_cos) = if !val_samples.is_empty() {
            let val_slice = &val_samples[..val_samples.len().min(600)];
            let eval_classes = &class_embs[..cfg
                .eval_class_limit
                .unwrap_or(class_embs.len())
                .min(class_embs.len())];
            evaluate_fsd50k_multilabel(&model, val_slice, eval_classes, train_device)?
        } else {
            (0.0, 0.0, 0.0)
        };
        let score = val_top1 + 0.25 * val_top5;
        if cfg.keep_final_epoch || score >= best_score {
            if score >= best_score {
                best_score = score;
            }
            let valid_snap = model.clone().valid();
            if let Some(ref p) = cfg.save_best_path {
                let _ = valid_snap.save_checkpoint(p);
            }
            best_model = Some(valid_snap);
        }
        let report = EnvAudioEpochReport {
            epoch: epoch + 1,
            total_loss: total_sum * inv_steps,
            siglip_loss: siglip_sum * inv_steps,
            centroid_loss: cent_sum * inv_steps,
            byol_loss: byol_sum * inv_steps,
            sigreg_loss: sigreg_sum * inv_steps,
            val_top1,
            val_top5,
            val_cos,
            lr,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    let winner = if cfg.keep_final_epoch {
        model.valid()
    } else {
        best_model.unwrap_or_else(|| model.valid())
    }
    .to_device(&train_device.clone().without_autodiff());
    Ok((winner, reports))
}

/// Convenience helper returning `DEFAULT_CONCEPT_DIM` for callers needing the default hub dim.
#[allow(dead_code)]
pub fn default_env_audio_dim() -> usize {
    DEFAULT_CONCEPT_DIM
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_encoders::AUDIO_TARGET_SR;

    fn make_sine_wave(freq_hz: f32, dur_secs: f32, amp: f32) -> Vec<f32> {
        let n = (AUDIO_TARGET_SR as f32 * dur_secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / AUDIO_TARGET_SR as f32;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
            })
            .collect()
    }

    fn make_speech_like_wave() -> Vec<f32> {
        let n = AUDIO_TARGET_SR;
        (0..n)
            .map(|i| {
                let t = i as f32 / AUDIO_TARGET_SR as f32;
                // 4 Hz syllabic envelope centered on speech formants (500, 1200, 2200 Hz)
                let env = (2.0 * std::f32::consts::PI * 4.0 * t).sin().max(0.0).powi(2);
                let carrier = 0.55 * (2.0 * std::f32::consts::PI * 500.0 * t).sin()
                    + 0.30 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 2200.0 * t).sin();
                env * carrier
            })
            .collect()
    }

    fn make_broadband_noise_wave(seed: u64) -> Vec<f32> {
        let mut rng = seed;
        let n = AUDIO_TARGET_SR;
        (0..n)
            .map(|i| {
                // High-frequency crisp transient + broadband hiss (like glass breaking / rain)
                let white = (rand_f32(&mut rng) - 0.5) * 2.0;
                let t = i as f32 / AUDIO_TARGET_SR as f32;
                let ring = 0.6 * (2.0 * std::f32::consts::PI * 5200.0 * t).sin();
                (0.7 * white + ring) * 0.5
            })
            .collect()
    }

    #[test]
    fn m117_hts_at_tiny_forward_and_bpk_roundtrip() {
        let device = Device::default();
        let dim = 64usize;
        let enc = EnvironmentalAudioEncoder::new(dim, &device);
        let params = enc.param_count();
        assert!(
            (7_000_000..=10_000_000).contains(&params),
            "expected ~8.1M params, got {params}"
        );

        let mel = vec![0.1_f32; 2 * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
        let out = enc.encode_mel_batch(&mel, 2, &device).unwrap();
        assert_eq!(out.len(), 2 * dim);
        let n0: f32 = out[..dim].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n0 - 1.0).abs() < 1e-3, "expected unit norm, got {n0}");

        let tmp = std::env::temp_dir().join("neuroaxis_m117_hts_at_roundtrip.bpk");
        enc.save_checkpoint(&tmp).unwrap();
        let loaded = EnvironmentalAudioEncoder::new(dim, &device)
            .load_checkpoint(&tmp)
            .unwrap();
        let out2 = loaded.encode_mel_batch(&mel, 2, &device).unwrap();
        let max_diff = out
            .iter()
            .zip(out2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-4, "roundtrip mismatch max_diff={max_diff}");
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn m117_vad_spectral_entropy_gate_separates_speech_env_and_overlap() {
        let gate = AudioStreamGate::default();
        let speech_mel = waveform_to_log_mel_40x64(&make_speech_like_wave(), AUDIO_TARGET_SR);
        let env_mel = waveform_to_log_mel_40x64(&make_broadband_noise_wave(42), AUDIO_TARGET_SR);
        let siren_mel = waveform_to_log_mel_40x64(&make_sine_wave(4800.0, 1.0, 0.8), AUDIO_TARGET_SR);

        let d_sp = gate.decide(&speech_mel);
        let d_env = gate.decide(&env_mel);
        let d_sir = gate.decide(&siren_mel);

        assert!(
            d_sp.speech_activity > d_env.speech_activity,
            "expected speech_activity higher on speech ({}) than broadband noise ({})",
            d_sp.speech_activity,
            d_env.speech_activity
        );
        assert!(
            d_env.env_activity > d_sp.env_activity,
            "expected env_activity higher on broadband noise ({}) than speech ({})",
            d_env.env_activity,
            d_sp.env_activity
        );
        assert!(d_sp.speech_active);
        assert!(d_env.env_active);
        assert!(d_sir.env_active);

        // Pure-speech gate bypasses Encoder B verbatim when env_weight == 0.
        let a = vec![1.0_f32, 0.0, 0.0];
        let b = vec![0.0_f32, 1.0, 0.0];
        let pure_gate = AudioGateDecision {
            speech_weight: 1.0,
            env_weight: 0.0,
            ..d_sp
        };
        assert_eq!(gate.fuse(Some(&a), Some(&b), pure_gate), a);
    }

    #[test]
    fn p0a_audio_gate_calibrate_and_rmsnorm_fuse() {
        let speech_mels: Vec<Vec<f32>> = (0..12)
            .map(|_| waveform_to_log_mel_40x64(&make_speech_like_wave(), AUDIO_TARGET_SR))
            .collect();
        let env_mels: Vec<Vec<f32>> = (0..12)
            .map(|i| waveform_to_log_mel_40x64(&make_broadband_noise_wave(40 + i), AUDIO_TARGET_SR))
            .collect();
        let overlap_mels: Vec<Vec<f32>> = speech_mels
            .iter()
            .zip(env_mels.iter())
            .map(|(s, e)| mix_log_mels_0db(s, e))
            .collect();

        let cfg = AudioStreamGate::calibrate(&speech_mels, &env_mels, &overlap_mels);
        let gate = AudioStreamGate::new(cfg);

        let sp_bypass = speech_mels
            .iter()
            .filter(|m| gate.decide(m).env_weight <= 1e-6)
            .count() as f32
            / (speech_mels.len() as f32);
        let env_act = env_mels
            .iter()
            .filter(|m| gate.decide(m).env_active)
            .count() as f32
            / (env_mels.len() as f32);
        let ov_both = overlap_mels
            .iter()
            .filter(|m| {
                let d = gate.decide(m);
                d.speech_active && d.env_active
            })
            .count() as f32
            / (overlap_mels.len() as f32);

        assert!(sp_bypass >= 0.98, "expected sp_bypass >= 0.98, got {sp_bypass}");
        assert!(env_act >= 0.85, "expected env_act >= 0.85, got {env_act}");
        assert!(ov_both >= 0.85, "expected ov_both >= 0.85, got {ov_both}");

        // RMSNorm scale-skew invariance on blended fusion.
        let a = vec![0.3_f32, -0.5, 0.7, 0.1];
        let b = vec![-0.2_f32, 0.8, 0.2, -0.4];
        let b_scaled: Vec<f32> = b.iter().map(|v| v * 10.0).collect();
        let blend_gate = AudioGateDecision {
            speech_activity: 0.6,
            env_activity: 0.6,
            spectral_entropy: 0.6,
            speech_band_ratio: 0.5,
            syllabic_mod: 0.5,
            speech_active: true,
            env_active: true,
            speech_weight: 0.7,
            env_weight: 0.3,
        };
        let f1 = gate.fuse(Some(&a), Some(&b), blend_gate);
        let f2 = gate.fuse(Some(&a), Some(&b_scaled), blend_gate);
        let max_diff = f1
            .iter()
            .zip(f2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "expected RMSNorm scale invariance, max_diff={max_diff}");
    }

    #[test]
    fn m117_env_encoder_training_step_decreases_loss_and_stays_finite() {
        let device = Device::default().autodiff();
        let dim = 32usize;
        let enc = EnvironmentalAudioEncoder::new(dim, &device);
        let class_embs: Vec<Vec<f32>> = (0..4)
            .map(|c| {
                let mut v = vec![0.0_f32; dim];
                v[c * 4] = 1.0;
                v
            })
            .collect();
        let train_samples: Vec<Fsd50kLabeledSample> = (0..8)
            .map(|i| {
                let c = i % 4;
                let mut mel = vec![-0.2_f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
                for t in 0..AUDIO_TIME_FRAMES {
                    mel[(c * 8 + 2) * AUDIO_TIME_FRAMES + t] = 2.0;
                }
                Fsd50kLabeledSample {
                    freesound_id: format!("syn_{i}"),
                    mel_40x64: mel,
                    class_indices: vec![c],
                }
            })
            .collect();
        let cfg = EnvAudioTrainConfig {
            epochs: 5,
            batch_size: 8,
            max_lr: 3e-4,
            min_lr: 5e-5,
            ..EnvAudioTrainConfig::default()
        };
        let mut reports = Vec::new();
        let (_trained, _) = train_environmental_audio_encoder(
            enc,
            &train_samples,
            &train_samples[..4],
            &class_embs,
            &cfg,
            &device,
            |r| reports.push(r.clone()),
        )
        .unwrap();
        assert_eq!(reports.len(), 5);
        for r in &reports {
            assert!(r.total_loss.is_finite());
        }
        assert!(
            reports[4].total_loss < reports[0].total_loss,
            "expected loss to decrease: ep1={}, ep5={}",
            reports[0].total_loss,
            reports[4].total_loss
        );
    }

    #[test]
    fn m124_audio_gate_calibrate_prevents_speech_threshold_floor_collapse() {
        let mk_speech = |seed: usize| -> Vec<f32> {
            let mut m = vec![-1.0_f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
            for t in 16..48 {
                let amp = if (t / 4) % 2 == 0 { 2.5 } else { 0.3 };
                for band in 8..22 {
                    m[band * AUDIO_TIME_FRAMES + t] = amp + ((seed + band + t) % 3) as f32 * 0.05;
                }
            }
            m
        };
        let mk_env = |seed: usize| -> Vec<f32> {
            let mut m = vec![0.0_f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
            for t in 0..AUDIO_TIME_FRAMES {
                for band in 0..AUDIO_MEL_BANDS {
                    if !(6..=28).contains(&band) {
                        m[band * AUDIO_TIME_FRAMES + t] = 2.4 + ((seed + band) % 3) as f32 * 0.05;
                    } else {
                        m[band * AUDIO_TIME_FRAMES + t] = -0.8;
                    }
                }
            }
            m
        };
        let sp: Vec<Vec<f32>> = (0..24).map(mk_speech).collect();
        let env: Vec<Vec<f32>> = (0..24).map(mk_env).collect();
        let ov: Vec<Vec<f32>> = (0..24).map(|i| mix_log_mels_0db(&sp[i], &env[i])).collect();
        let cfg = AudioStreamGate::calibrate(&sp, &env, &ov);
        assert!(
            cfg.speech_threshold > 0.15,
            "speech_threshold collapsed to floor: {}",
            cfg.speech_threshold
        );
        assert!(
            cfg.overlap_env_weight >= 0.40,
            "expected raised overlap_env_weight, got {}",
            cfg.overlap_env_weight
        );
        let gate = AudioStreamGate::new(cfg);
        let env_pure = env
            .iter()
            .filter(|m| {
                let d = gate.decide(m);
                d.env_active && !d.speech_active
            })
            .count() as f32
            / env.len() as f32;
        assert!(env_pure >= 0.65, "env_pure too low: {env_pure}");
    }
}
