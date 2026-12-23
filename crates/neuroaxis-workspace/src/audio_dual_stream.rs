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

/// Calibratable thresholds for the deterministic VAD / spectral-entropy dual-stream gate.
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
}

impl Default for AudioStreamGateConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.42,
            env_threshold: 0.35,
            pure_speech_margin: 0.14,
            env_only_weight: 0.80,
            overlap_env_weight: 0.50,
        }
    }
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
                if (4..24).contains(&m) {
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

        // High-frequency / sub-bass environmental spread.
        let extreme_band_ratio = (1.0 - speech_band_ratio).clamp(0.0, 1.0);

        // Frame-level burstiness (impulsive events like glass breaking / clapping / dog bark).
        let mean_ft = frame_total.iter().sum::<f32>() / (n_frames as f32);
        let max_ft = frame_total.iter().copied().fold(0.0_f32, f32::max);
        let crest = ((max_ft / (mean_ft + 1e-6)) - 1.0).clamp(0.0, 6.0) / 6.0;

        // Combine cues into bounded [0, 1] stream activity scores.
        // Speech favors mid-band concentration + syllabic modulation + moderate entropy.
        let mid_focus = ((speech_band_ratio - 0.30) / 0.55).clamp(0.0, 1.0);
        let speech_entropy_fit = (1.0 - (spectral_entropy - 0.58).abs() * 1.8).clamp(0.0, 1.0);
        let speech_activity =
            (0.45 * mid_focus + 0.35 * syllabic_mod + 0.20 * speech_entropy_fit).clamp(0.0, 1.0);

        // Environmental sounds cover broader bands, higher or very low entropy, or sharp bursts.
        let env_spread = ((extreme_band_ratio - 0.12) / 0.50).clamp(0.0, 1.0);
        let env_entropy = ((spectral_entropy - 0.62) / 0.35).clamp(0.0, 1.0)
            .max(((0.42 - spectral_entropy) / 0.32).clamp(0.0, 1.0));
        let env_activity =
            (0.48 * env_spread + 0.30 * env_entropy + 0.22 * crest).clamp(0.0, 1.0);

        let cfg = &self.config;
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

    /// Fuses optional Encoder A (speech) and Encoder B (environmental) vectors according to `gate`.
    /// When `gate.env_weight == 0.0`, returns Encoder A verbatim (zero regression on pure speech).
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
                    let mixed: Vec<f32> = s
                        .iter()
                        .zip(e.iter())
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
            evaluate_fsd50k_multilabel(&model, val_slice, class_embs, train_device)?
        } else {
            (0.0, 0.0, 0.0)
        };
        let score = val_top1 + 0.25 * val_top5;
        if score >= best_score {
            best_score = score;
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

    let winner = best_model
        .unwrap_or_else(|| model.valid())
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
}
