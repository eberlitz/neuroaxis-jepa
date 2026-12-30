//! Detached non-speech sound imagination renderer (`M93`, `AUDIO-5`).
//!
//! Audio twin of `M66` (`ImaginationRenderer`): a detached Rectified-Flow / OT-CFM
//! log-mel spectrogram decoder conditioned directly on `16 × 512d` Core v3 slots
//! plus optional Plane-3 `AcousticDetailEntry.fine_log_mel` (`384d`, zero text or
//! phonemes). Generated `128 × 40` Vocos log-mel chunks are vocoded through the
//! frozen `VoiceVocosModel` + `istft_16khz`, with `16`-frame prefix-mel conditioning
//! and raised-cosine overlap-add across multi-step `z_0 → … → z_K` sequences.
//!
//! Provenance quarantine (`M67`): every frame emitted by [`SoundImaginationRoutedDecoder`]
//! is tagged `is_imagination = true` and runs strictly outside `JEPA-2` / `AudioEncoder` /
//! `VoiceVocosModel` autodiff graphs.

use std::f32::consts::PI;
use std::path::Path;

use burn::module::Param;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    DEFAULT_CONCEPT_DIM, DecoderChannelKind, DecoderId, ModalityId, RoutedOutputPacket,
    SensoryFrame, l2_normalize,
};
use neuroaxis_grounding::save_module_checkpoint_fp32;
use serde::{Deserialize, Serialize};

use crate::audio_spatial::{
    ACOUSTIC_DETAIL_MEL_BANDS, ACOUSTIC_DETAIL_TIME_FRAMES, extract_fine_log_mel_24x16,
};
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::neural_encoders::AUDIO_TARGET_SR;
use crate::neural_voice::{
    VOICE_HOP_SIZE, VOICE_MEL_BANDS, VocosConvNeXtBlock, VoiceVocosModel, istft_16khz,
    next_standard_normal, sinusoidal_flow_t, stft_features_16khz,
};
use crate::output_pipeline::RoutedDecoder;

/// Number of Global Workspace slots (`Core v3` default).
pub const SOUND_IMAG_SLOTS: usize = 16;
/// Number of Vocos mel frames per imagination chunk (`1.28 s` @ `16 kHz`, `10 ms` hop).
pub const SOUND_IMAG_MEL_FRAMES: usize = 128;
/// Prefix mel frames carried between consecutive chunks (`160 ms` overlap).
pub const SOUND_IMAG_PREFIX_FRAMES: usize = 16;
/// Dimension of Plane-3 `AcousticDetailEntry.fine_log_mel` (`24 × 16 = 384`).
pub const SOUND_IMAG_DETAIL_DIM: usize = ACOUSTIC_DETAIL_MEL_BANDS * ACOUSTIC_DETAIL_TIME_FRAMES;
/// Default sway/Euler ODE integration steps for sampling.
pub const SOUND_IMAG_DEFAULT_STEPS: usize = 12;
/// Exact 16 kHz PCM sample count corresponding to `SOUND_IMAG_MEL_FRAMES` STFT frames.
pub const SOUND_IMAG_CHUNK_PCM_SAMPLES: usize =
    (SOUND_IMAG_MEL_FRAMES - 1) * VOICE_HOP_SIZE + 512;
/// Overlap sample count corresponding to `SOUND_IMAG_PREFIX_FRAMES` hop steps.
pub const SOUND_IMAG_OVERLAP_PCM_SAMPLES: usize = SOUND_IMAG_PREFIX_FRAMES * VOICE_HOP_SIZE;
/// Standard deviation of the Gaussian base noise `x_0` (matches `VoiceCfmModel`).
pub const SOUND_IMAG_NOISE_STD: f32 = 0.667;

/// Architecture hyperparameters for [`SoundImaginationRenderer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoundImaginationConfig {
    pub latent_dim: usize,
    pub num_slots: usize,
    pub mel_bands: usize,
    pub detail_dim: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
}

impl Default for SoundImaginationConfig {
    fn default() -> Self {
        Self {
            latent_dim: DEFAULT_CONCEPT_DIM,
            num_slots: SOUND_IMAG_SLOTS,
            mel_bands: VOICE_MEL_BANDS,
            detail_dim: SOUND_IMAG_DETAIL_DIM,
            d_model: 384,
            d_ff: 1024,
            n_layers: 8,
        }
    }
}

impl SoundImaginationConfig {
    pub fn tiny_for_test() -> Self {
        Self {
            latent_dim: DEFAULT_CONCEPT_DIM,
            num_slots: SOUND_IMAG_SLOTS,
            mel_bands: VOICE_MEL_BANDS,
            detail_dim: SOUND_IMAG_DETAIL_DIM,
            d_model: 64,
            d_ff: 128,
            n_layers: 2,
        }
    }
}

fn default_sound_mel_mode() -> String {
    "speech_legacy".to_string()
}

fn default_sound_vocoder() -> String {
    "voice_vocos".to_string()
}

fn default_mel_norm_std() -> f32 {
    1.0
}

fn default_sound_cfg_scale() -> f32 {
    1.5
}

/// Sidecar metadata for [`SoundImaginationRenderer`] (`sound_imagination_512d.meta.json`, `M142-1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundImaginationMeta {
    #[serde(default)]
    pub dim: usize,
    #[serde(default)]
    pub audio_encoder: String,
    #[serde(default)]
    pub audio_encoder_label: String,
    #[serde(default = "default_sound_mel_mode")]
    pub mel_mode: String,
    #[serde(default = "default_sound_vocoder")]
    pub vocoder: String,
    #[serde(default)]
    pub mel_norm_mean: f32,
    #[serde(default = "default_mel_norm_std")]
    pub mel_norm_std: f32,
    #[serde(default)]
    pub normalize_detail: bool,
    #[serde(default = "default_sound_cfg_scale")]
    pub default_cfg_scale: f32,
}

impl SoundImaginationMeta {
    pub fn load_for_ckpt(ckpt_path: &Path) -> Option<Self> {
        let meta_path = ckpt_path.with_extension("meta.json");
        let raw = std::fs::read_to_string(meta_path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    pub fn is_sound_gl16(&self) -> bool {
        self.vocoder == "gl16" || self.mel_mode == "sound_scaled_50_7900"
    }
}

/// Per-clip zero-mean unit-variance normalization for acoustic detail conditioning vectors (`M142-1`).
pub fn z_normalize_vec(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let n = v.len() as f32;
    let mean = v.iter().sum::<f32>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var.sqrt() + 1e-5);
    v.iter().map(|x| (x - mean) * inv_std).collect()
}

/// Tiles a single `latent_dim` summary vector into `[num_slots * latent_dim]` when
/// multi-slot Core v3 activations are not available.
pub fn slots_from_summary(z: &[f32], num_slots: usize) -> Vec<f32> {
    let n = num_slots.max(1);
    let mut out = Vec::with_capacity(n * z.len());
    for _ in 0..n {
        out.extend_from_slice(z);
    }
    out
}

/// Normalizes a flattened slot slice to exact `[num_slots * latent_dim]`.
pub fn normalize_slots_flat(slots: &[f32], num_slots: usize, latent_dim: usize) -> Vec<f32> {
    let expected = num_slots * latent_dim;
    if slots.len() == expected {
        return slots.to_vec();
    }
    if slots.len() == latent_dim {
        return slots_from_summary(slots, num_slots);
    }
    let mut out = vec![0.0f32; expected];
    let copy_len = slots.len().min(expected);
    out[..copy_len].copy_from_slice(&slots[..copy_len]);
    out
}

/// Computes `128 × 40` Vocos log-mel (`[-10.0, 5.0]`, non-z-scored) from a `16 kHz` PCM window.
pub fn pcm_16k_to_vocos_mel(pcm: &[f32], t_frames: usize) -> Vec<f32> {
    let (_, _, _, mut mel, n_frames) = stft_features_16khz(pcm, t_frames);
    let expected = t_frames * VOICE_MEL_BANDS;
    if n_frames < t_frames {
        mel.resize(expected, -10.0);
    } else if mel.len() > expected {
        mel.truncate(expected);
    }
    mel
}

/// Converts mono `16 kHz` PCM into `[t_frames, 40]` unclipped `50–7900 Hz` environmental log-mel (`M142-1`).
pub fn pcm_16k_to_sound_vocos_mel(pcm: &[f32], t_frames: usize) -> Vec<f32> {
    let (_, _, _, mut mel, n_frames) =
        crate::neural_voice::stft_sound_features_16khz(pcm, t_frames);
    let expected = t_frames * VOICE_MEL_BANDS;
    if n_frames < t_frames {
        mel.resize(expected, -13.8155);
    } else if mel.len() > expected {
        mel.truncate(expected);
    }
    mel
}

/// Selects the highest-RMS `window_len`-sample window inside `samples` (at `16 kHz`).
pub fn select_active_pcm_window(samples: &[f32], window_len: usize) -> (usize, Vec<f32>) {
    if samples.len() <= window_len {
        let mut out = vec![0.0f32; window_len];
        out[..samples.len()].copy_from_slice(samples);
        return (0, out);
    }
    let stride = (VOICE_HOP_SIZE * 8).max(1);
    let mut best_start = 0usize;
    let mut best_energy = -1.0f32;
    let mut start = 0usize;
    while start + window_len <= samples.len() {
        let energy: f32 = samples[start..start + window_len]
            .iter()
            .map(|&s| s * s)
            .sum();
        if energy > best_energy {
            best_energy = energy;
            best_start = start;
        }
        start += stride;
    }
    (best_start, samples[best_start..best_start + window_len].to_vec())
}

/// Extracts a `24 × 16` Plane-3 fine log-mel patch for a `16 kHz` PCM window.
pub fn pcm_16k_to_detail_patch(pcm: &[f32]) -> Vec<f32> {
    extract_fine_log_mel_24x16(pcm, AUDIO_TARGET_SR)
}

/// Detached Rectified-Flow / OT-CFM spectrogram decoder (`M93`, `AUDIO-5`).
///
/// Input per mel frame: `[x_t (40), prefix_mel (40), prefix_mask (1)] = 81`.
/// Conditioning: `16 × 512d` Core v3 slots (attended by temporal queries + global mean pool)
/// and optional Plane-3 `384d` `fine_log_mel` detail bypass. Zero text, zero phonemes.
#[derive(Module, Debug)]
pub struct SoundImaginationRenderer {
    slot_proj: Linear,
    slot_pos: Param<Tensor<2>>,
    slot_global_proj: Linear,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    detail_proj: Linear,
    detail_gate_proj: Linear,
    x_in_proj: Linear,
    time_pos_proj: Linear,
    t_fc1: Linear,
    t_fc2: Linear,
    flow_blocks: Vec<VocosConvNeXtBlock>,
    flow_norm: LayerNorm,
    vel_head: Linear,
    latent_dim: usize,
    num_slots: usize,
    mel_bands: usize,
    detail_dim: usize,
    d_model: usize,
}

impl SoundImaginationRenderer {
    pub fn new(cfg: &SoundImaginationConfig, device: &Device) -> Self {
        let mut flow_blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let kernel = if i % 2 == 0 { 5 } else { 7 };
            flow_blocks.push(VocosConvNeXtBlock::new(cfg.d_model, cfg.d_ff, kernel, device));
        }
        let mut sp_rng = 0x5107_9301u64;
        let sp_vals: Vec<f32> = (0..(cfg.num_slots * cfg.d_model))
            .map(|_| next_standard_normal(&mut sp_rng) * 0.02)
            .collect();
        let slot_pos_data = Tensor::<2>::from_data(
            TensorData::new(sp_vals, [cfg.num_slots, cfg.d_model]),
            device,
        );
        Self {
            slot_proj: LinearConfig::new(cfg.latent_dim, cfg.d_model).init(device),
            slot_pos: Param::from_tensor(slot_pos_data),
            slot_global_proj: LinearConfig::new(cfg.latent_dim, cfg.d_model).init(device),
            q_proj: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            k_proj: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            v_proj: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            attn_out: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            attn_norm: LayerNormConfig::new(cfg.d_model).init(device),
            detail_proj: LinearConfig::new(cfg.detail_dim, cfg.d_model).init(device),
            detail_gate_proj: LinearConfig::new(1, cfg.d_model).init(device),
            x_in_proj: LinearConfig::new(cfg.mel_bands * 2 + 1, cfg.d_model).init(device),
            time_pos_proj: LinearConfig::new(64, cfg.d_model).init(device),
            t_fc1: LinearConfig::new(64, cfg.d_model).init(device),
            t_fc2: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            flow_blocks,
            flow_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vel_head: LinearConfig::new(cfg.d_model, cfg.mel_bands).init(device),
            latent_dim: cfg.latent_dim,
            num_slots: cfg.num_slots,
            mel_bands: cfg.mel_bands,
            detail_dim: cfg.detail_dim,
            d_model: cfg.d_model,
        }
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn mel_bands(&self) -> usize {
        self.mel_bands
    }

    pub fn detail_dim(&self) -> usize {
        self.detail_dim
    }

    /// Predicts the Rectified-Flow velocity `v(x_t, t | slots, detail, prefix_mel)` of shape `[B, T, 40]`.
    ///
    /// Shapes:
    /// - `x_t`: `[B, T, 40]`
    /// - `prefix_mel`: `[B, T, 40]` (zeros outside prefix region)
    /// - `prefix_mask`: `[B, T, 1]` (`1.0` on prefix frames, `0.0` elsewhere)
    /// - `slots`: `[B, S, 512]`
    /// - `detail`: `[B, 384]`
    /// - `detail_present`: `[B, 1]` (`1.0` when Plane-3 detail is active, `0.0` otherwise)
    /// - `cond_keep`: `[B, 1]` (`1.0` conditional, `0.0` unconditional for CFG dropout)
    /// - `t_vals`: length `B` in `[0, 1]`
    #[allow(clippy::too_many_arguments)]
    pub fn predict_velocity(
        &self,
        x_t: Tensor<3>,
        prefix_mel: Tensor<3>,
        prefix_mask: Tensor<3>,
        slots: Tensor<3>,
        detail: Tensor<2>,
        detail_present: Tensor<2>,
        cond_keep: Tensor<2>,
        t_vals: &[f32],
    ) -> Tensor<3> {
        let [b, t_len, _f] = x_t.dims();
        let [_bs, s_len, _d] = slots.dims();
        let device = x_t.device();

        // Build per-frame input `[x_t, prefix_mel, prefix_mask]` -> `[B, T, d_model]`.
        let x_cat = Tensor::cat(vec![x_t, prefix_mel, prefix_mask], 2);
        let x_emb = self.x_in_proj.forward(x_cat);

        // Sinusoidal temporal positional embedding for mel frames.
        let pos_vals: Vec<f32> = (0..t_len)
            .map(|i| i as f32 / (t_len.max(1) as f32))
            .collect();
        let pos_sin = sinusoidal_flow_t(&pos_vals, 64);
        let pos_t = Tensor::<2>::from_data(TensorData::new(pos_sin, [t_len, 64]), &device);
        let pos_emb = self
            .time_pos_proj
            .forward(pos_t)
            .reshape([1, t_len, self.d_model]);

        // Flow-time embedding `[B, 1, d_model]`.
        let t_sin = sinusoidal_flow_t(t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .t_fc2
            .forward(activation::gelu(self.t_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);

        // Encode `16 × 512d` slots + learnable slot position + CFG keep mask.
        let slot_pos = self.slot_pos.val().reshape([1, s_len, self.d_model]);
        let s_tok = self.slot_proj.forward(slots.clone()) + slot_pos;
        let slot_mean = slots.mean_dim(1).reshape([b, self.latent_dim]);
        let keep_3d = cond_keep.clone().reshape([b, 1, 1]);
        let global_s = self.slot_global_proj.forward(slot_mean) * cond_keep.clone();

        // Optional Plane-3 acoustic detail conditioning (`[B, d_model]`), decoupled from slot CFG mask (`M142-1`).
        let detail_emb = self.detail_proj.forward(detail)
            * activation::sigmoid(self.detail_gate_proj.forward(detail_present.clone()))
            * detail_present;

        let cond_global = (global_s + detail_emb).reshape([b, 1, self.d_model]);

        // Single-block scaled dot-product cross-attention: mel frames query Core v3 slots.
        let q_in = self.attn_norm.forward(x_emb.clone() + pos_emb.clone() + t_emb.clone());
        let q = self.q_proj.forward(q_in); // [B, T, D]
        let k = self.k_proj.forward(s_tok.clone()); // [B, S, D]
        let v = self.v_proj.forward(s_tok); // [B, S, D]
        let scale = 1.0 / (self.d_model.max(1) as f32).sqrt();
        let attn_logits = q.matmul(k.swap_dims(1, 2)).mul_scalar(scale); // [B, T, S]
        let attn_w = activation::softmax(attn_logits, 2);
        let ctx = self.attn_out.forward(attn_w.matmul(v)) * keep_3d;

        let mut h = x_emb + pos_emb + t_emb + cond_global + ctx;
        for blk in &self.flow_blocks {
            h = blk.forward(h);
        }
        self.vel_head.forward(self.flow_norm.forward(h))
    }

    /// Computes OT-CFM / Rectified-Flow velocity MSE loss on a training batch.
    ///
    /// Transition frames right after an active prefix (`prefix_frames..prefix_frames+16`)
    /// receive `1.5×` weighting to encourage seamless continuation.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_batch_loss(
        &self,
        mel_target: &[f32],      // [B, T, 40]
        prefix_mel: &[f32],      // [B, T, 40]
        prefix_mask: &[f32],     // [B, T]
        slots_flat: &[f32],      // [B, S, 512]
        detail_flat: &[f32],     // [B, 384]
        detail_present: &[f32],  // [B]
        cond_keep: &[f32],       // [B]
        batch_n: usize,
        t_frames: usize,
        seed: u64,
        device: &Device,
    ) -> Tensor<1> {
        self.cfm_batch_loss_with_noise_std(
            mel_target,
            prefix_mel,
            prefix_mask,
            slots_flat,
            detail_flat,
            detail_present,
            cond_keep,
            batch_n,
            t_frames,
            seed,
            SOUND_IMAG_NOISE_STD,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cfm_batch_loss_with_noise_std(
        &self,
        mel_target: &[f32],      // [B, T, 40]
        prefix_mel: &[f32],      // [B, T, 40]
        prefix_mask: &[f32],     // [B, T]
        slots_flat: &[f32],      // [B, S, 512]
        detail_flat: &[f32],     // [B, 384]
        detail_present: &[f32],  // [B]
        cond_keep: &[f32],       // [B]
        batch_n: usize,
        t_frames: usize,
        seed: u64,
        noise_std: f32,
        device: &Device,
    ) -> Tensor<1> {
        let mut rng = seed ^ 0xA93C_512D;
        let n_mel = batch_n * t_frames * self.mel_bands;
        let mut x0_vec = Vec::with_capacity(n_mel);
        let mut xt_vec = Vec::with_capacity(n_mel);
        let mut v_star_vec = Vec::with_capacity(n_mel);
        let mut w_vec = Vec::with_capacity(n_mel);
        let mut t_vals = Vec::with_capacity(batch_n);

        for bi in 0..batch_n {
            // Uniform t ∈ [0, 1] (matches M66 D-072 singularity-free Rectified Flow).
            let u = ((rng.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32) / ((1u32 << 24) as f32);
            rng = rng.wrapping_add(0x6C62_272E_07BB_0142);
            let t = u.clamp(0.0, 1.0);
            t_vals.push(t);

            let has_prefix = prefix_mask[bi * t_frames] > 0.5;
            for ti in 0..t_frames {
                let frame_w = if has_prefix
                    && (SOUND_IMAG_PREFIX_FRAMES..SOUND_IMAG_PREFIX_FRAMES * 2).contains(&ti)
                {
                    1.5f32
                } else {
                    1.0f32
                };
                for f in 0..self.mel_bands {
                    let idx = (bi * t_frames + ti) * self.mel_bands + f;
                    let x0 = next_standard_normal(&mut rng) * noise_std;
                    let x1 = mel_target[idx];
                    x0_vec.push(x0);
                    xt_vec.push((1.0 - t) * x0 + t * x1);
                    v_star_vec.push(x1 - x0);
                    w_vec.push(frame_w);
                }
            }
        }
        let _ = x0_vec;

        let x_t = Tensor::<3>::from_data(
            TensorData::new(xt_vec, [batch_n, t_frames, self.mel_bands]),
            device,
        );
        let p_mel = Tensor::<3>::from_data(
            TensorData::new(prefix_mel.to_vec(), [batch_n, t_frames, self.mel_bands]),
            device,
        );
        let p_mask = Tensor::<3>::from_data(
            TensorData::new(prefix_mask.to_vec(), [batch_n, t_frames, 1]),
            device,
        );
        let slots_t = Tensor::<3>::from_data(
            TensorData::new(slots_flat.to_vec(), [batch_n, self.num_slots, self.latent_dim]),
            device,
        );
        let detail_t = Tensor::<2>::from_data(
            TensorData::new(detail_flat.to_vec(), [batch_n, self.detail_dim]),
            device,
        );
        let dp_t = Tensor::<2>::from_data(
            TensorData::new(detail_present.to_vec(), [batch_n, 1]),
            device,
        );
        let ck_t = Tensor::<2>::from_data(
            TensorData::new(cond_keep.to_vec(), [batch_n, 1]),
            device,
        );
        let v_star = Tensor::<3>::from_data(
            TensorData::new(v_star_vec, [batch_n, t_frames, self.mel_bands]),
            device,
        );
        let w_t = Tensor::<3>::from_data(
            TensorData::new(w_vec, [batch_n, t_frames, self.mel_bands]),
            device,
        );

        let v_pred = self
            .predict_velocity(x_t, p_mel, p_mask, slots_t, detail_t, dp_t, ck_t, &t_vals)
            .cast(burn::tensor::FloatDType::F32);
        let diff = v_pred - v_star.cast(burn::tensor::FloatDType::F32);
        let sq_err = diff.square() * w_t.cast(burn::tensor::FloatDType::F32);
        sq_err.mean().reshape([1])
    }

    /// Generates a `[t_frames × mel_bands]` Vocos log-mel spectrogram via Euler/sway ODE integration.
    /// Runs strictly under `without_autodiff()` (detached from any upstream graph).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_mel(
        &self,
        slots_flat: &[f32],
        detail_opt: Option<&[f32]>,
        prefix_mel_opt: Option<&[f32]>,
        t_frames: usize,
        n_steps: usize,
        cfg_scale: f32,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        self.sample_mel_with_norm(
            slots_flat,
            detail_opt,
            prefix_mel_opt,
            t_frames,
            n_steps,
            cfg_scale,
            seed,
            0.0,
            1.0,
            -10.0,
            5.0,
            SOUND_IMAG_NOISE_STD,
            device,
        )
    }

    /// Generates a `[t_frames × mel_bands]` log-mel spectrogram with target standardization,
    /// decoupled detail CFG (`effective_cfg = 1.0` when `detail_opt.is_some()`), and configurable bounds (`M142-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_mel_with_norm(
        &self,
        slots_flat: &[f32],
        detail_opt: Option<&[f32]>,
        prefix_mel_opt: Option<&[f32]>,
        t_frames: usize,
        n_steps: usize,
        cfg_scale: f32,
        seed: u64,
        mel_mean: f32,
        mel_std: f32,
        clamp_lo: f32,
        clamp_hi: f32,
        noise_std: f32,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let valid_model = self.clone().valid().to_device(&infer_dev);
        let t_len = t_frames.clamp(SOUND_IMAG_PREFIX_FRAMES * 2, 256);
        let safe_std = mel_std.max(1e-4);

        let norm_slots = normalize_slots_flat(slots_flat, self.num_slots, self.latent_dim);
        let slots_t = Tensor::<3>::from_data(
            TensorData::new(norm_slots, [1, self.num_slots, self.latent_dim]),
            &infer_dev,
        );

        let mut detail_vec = vec![0.0f32; self.detail_dim];
        let dp_val = if let Some(det) = detail_opt {
            let n = det.len().min(self.detail_dim);
            detail_vec[..n].copy_from_slice(&det[..n]);
            1.0f32
        } else {
            0.0f32
        };
        let detail_t = Tensor::<2>::from_data(TensorData::new(detail_vec, [1, self.detail_dim]), &infer_dev);
        let dp_t = Tensor::<2>::from_data(TensorData::new(vec![dp_val], [1, 1]), &infer_dev);

        let mut p_mel_vec = vec![0.0f32; t_len * self.mel_bands];
        let mut p_mask_vec = vec![0.0f32; t_len];
        if let Some(pref) = prefix_mel_opt {
            let avail_frames = (pref.len() / self.mel_bands).min(SOUND_IMAG_PREFIX_FRAMES).min(t_len);
            let copy_len = avail_frames * self.mel_bands;
            for (dst, &src) in p_mel_vec[..copy_len].iter_mut().zip(&pref[..copy_len]) {
                *dst = (src - mel_mean) / safe_std;
            }
            for m in p_mask_vec.iter_mut().take(avail_frames) {
                *m = 1.0;
            }
        }
        let p_mel_t = Tensor::<3>::from_data(
            TensorData::new(p_mel_vec, [1, t_len, self.mel_bands]),
            &infer_dev,
        );
        let p_mask_t = Tensor::<3>::from_data(TensorData::new(p_mask_vec, [1, t_len, 1]), &infer_dev);

        let mut rng = seed ^ 0x93F1_50AD;
        let noise: Vec<f32> = (0..(t_len * self.mel_bands))
            .map(|_| next_standard_normal(&mut rng) * noise_std)
            .collect();
        let mut x = Tensor::<3>::from_data(
            TensorData::new(noise, [1, t_len, self.mel_bands]),
            &infer_dev,
        );

        let keep_one = Tensor::<2>::from_data(TensorData::new(vec![1.0f32], [1, 1]), &infer_dev);
        let keep_zero = Tensor::<2>::from_data(TensorData::new(vec![0.0f32], [1, 1]), &infer_dev);
        // `predict_velocity` decouples `detail_emb` from `cond_keep`, so `cfg_scale` guides
        // strictly along the semantic `slots` direction `v(slots, det) - v(0, det)`.
        let effective_cfg = cfg_scale;
        let use_cfg = (effective_cfg - 1.0).abs() > 1e-4;

        let steps = n_steps.clamp(2, 32);
        let s_sway = -0.5f32;
        let sway = |u: f32| -> f32 { (u + s_sway * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0) };

        for k in 0..steps {
            let t0 = sway(k as f32 / steps as f32);
            let t1 = sway((k + 1) as f32 / steps as f32);
            let dt = (t1 - t0).max(1e-4);
            let v_cond = valid_model.predict_velocity(
                x.clone(),
                p_mel_t.clone(),
                p_mask_t.clone(),
                slots_t.clone(),
                detail_t.clone(),
                dp_t.clone(),
                keep_one.clone(),
                &[t0],
            );
            let v = if use_cfg {
                let v_uncond = valid_model.predict_velocity(
                    x.clone(),
                    p_mel_t.clone(),
                    p_mask_t.clone(),
                    slots_t.clone(),
                    detail_t.clone(),
                    dp_t.clone(),
                    keep_zero.clone(),
                    &[t0],
                );
                v_uncond.clone() + (v_cond - v_uncond).mul_scalar(effective_cfg)
            } else {
                v_cond
            };
            x = x + v.mul_scalar(dt);
        }

        let mut out = x
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for v in &mut out {
            let denorm = *v * safe_std + mel_mean;
            *v = if denorm.is_finite() {
                denorm.clamp(clamp_lo, clamp_hi)
            } else {
                clamp_lo
            };
        }
        Ok(out)
    }

    /// Generates a multi-step `z_0 → … → z_K` sound sequence using `16`-frame prefix-mel
    /// conditioning and raised-cosine overlap-add in both mel and 16 kHz PCM domains.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sequence_overlap_add(
        &self,
        slots_seq: &[Vec<f32>],
        detail_seq: &[Option<Vec<f32>>],
        vocos: &VoiceVocosModel,
        steps: usize,
        cfg_scale: f32,
        seed: u64,
        device: &Device,
    ) -> Result<SoundImaginationSequence, WorkspaceError> {
        let k = slots_seq.len();
        if k == 0 {
            return Ok(SoundImaginationSequence {
                pcm: Vec::new(),
                mel: Vec::new(),
                chunk_mels: Vec::new(),
                chunk_pcms: Vec::new(),
                boundary_pcm_indices: Vec::new(),
                boundary_mel_frames: Vec::new(),
            });
        }

        let mut chunk_mels = Vec::with_capacity(k);
        let mut chunk_pcms = Vec::with_capacity(k);
        let mut prev_tail_mel: Option<Vec<f32>> = None;

        for (i, slots) in slots_seq.iter().enumerate() {
            let det = detail_seq.get(i).and_then(|o| o.as_deref());
            let mel = self.sample_mel(
                slots,
                det,
                prev_tail_mel.as_deref(),
                SOUND_IMAG_MEL_FRAMES,
                steps,
                cfg_scale,
                seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)),
                device,
            )?;
            // Extract trailing `SOUND_IMAG_PREFIX_FRAMES` as prefix for chunk `i + 1`.
            let tail_start = (SOUND_IMAG_MEL_FRAMES - SOUND_IMAG_PREFIX_FRAMES) * self.mel_bands;
            prev_tail_mel = Some(mel[tail_start..].to_vec());
            let pcm = vocode_mel_to_pcm(vocos, &mel, SOUND_IMAG_MEL_FRAMES, device)?;
            chunk_mels.push(mel);
            chunk_pcms.push(pcm);
        }

        let (mel, boundary_mel_frames) = crossfade_mel_chunks(&chunk_mels, self.mel_bands, SOUND_IMAG_PREFIX_FRAMES);
        let (pcm, boundary_pcm_indices) = crossfade_pcm_chunks(&chunk_pcms, SOUND_IMAG_OVERLAP_PCM_SAMPLES);

        Ok(SoundImaginationSequence {
            pcm,
            mel,
            chunk_mels,
            chunk_pcms,
            boundary_pcm_indices,
            boundary_mel_frames,
        })
    }

    /// Multi-step overlap-add sequence synthesis using standardized unclipped sound mel +
    /// Richardson-Lucy + 16-iter Fast Griffin-Lim (`M142-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_sequence_overlap_add_gl16(
        &self,
        slots_seq: &[Vec<f32>],
        detail_seq: &[Option<Vec<f32>>],
        steps: usize,
        cfg_scale: f32,
        seed: u64,
        mel_mean: f32,
        mel_std: f32,
        device: &Device,
    ) -> Result<SoundImaginationSequence, WorkspaceError> {
        let k = slots_seq.len();
        if k == 0 {
            return Ok(SoundImaginationSequence {
                pcm: Vec::new(),
                mel: Vec::new(),
                chunk_mels: Vec::new(),
                chunk_pcms: Vec::new(),
                boundary_pcm_indices: Vec::new(),
                boundary_mel_frames: Vec::new(),
            });
        }
        let mut chunk_mels = Vec::with_capacity(k);
        let mut chunk_pcms = Vec::with_capacity(k);
        let mut prev_tail_mel: Option<Vec<f32>> = None;

        for (i, slots) in slots_seq.iter().enumerate() {
            let det = detail_seq.get(i).and_then(|o| o.as_deref());
            let chunk_seed = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9));
            let mel = self.sample_mel_with_norm(
                slots,
                det,
                prev_tail_mel.as_deref(),
                SOUND_IMAG_MEL_FRAMES,
                steps,
                cfg_scale,
                chunk_seed,
                mel_mean,
                mel_std,
                -14.0,
                5.0,
                1.0,
                device,
            )?;
            let tail_start = (SOUND_IMAG_MEL_FRAMES - SOUND_IMAG_PREFIX_FRAMES) * self.mel_bands;
            prev_tail_mel = Some(mel[tail_start..].to_vec());
            let pcm = crate::neural_voice::vocode_sound_mel_gl16(
                &mel,
                SOUND_IMAG_MEL_FRAMES,
                chunk_seed,
            );
            chunk_mels.push(mel);
            chunk_pcms.push(pcm);
        }

        let (mel, boundary_mel_frames) =
            crossfade_mel_chunks(&chunk_mels, self.mel_bands, SOUND_IMAG_PREFIX_FRAMES);
        let (pcm, boundary_pcm_indices) =
            crossfade_pcm_chunks(&chunk_pcms, SOUND_IMAG_OVERLAP_PCM_SAMPLES);

        Ok(SoundImaginationSequence {
            pcm,
            mel,
            chunk_mels,
            chunk_pcms,
            boundary_pcm_indices,
            boundary_mel_frames,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path)
            .map_err(|e| WorkspaceError::Store(format!("save sound imagination '{}': {e}", path.display())))
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path)
            .map_err(|e| WorkspaceError::Store(format!("load sound imagination '{}': {e}", path.display())))
    }
}

/// Output of [`SoundImaginationRenderer::render_sequence_overlap_add`].
#[derive(Debug, Clone)]
pub struct SoundImaginationSequence {
    pub pcm: Vec<f32>,
    pub mel: Vec<f32>,
    pub chunk_mels: Vec<Vec<f32>>,
    pub chunk_pcms: Vec<Vec<f32>>,
    pub boundary_pcm_indices: Vec<usize>,
    pub boundary_mel_frames: Vec<usize>,
}

/// Seam / click discontinuity measurements across multi-step chunk boundaries.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct SeamMetrics {
    pub max_boundary_jump: f32,
    pub p99_interior_jump: f32,
    /// `max_boundary_jump / p99_interior_jump` (`<= 1.5` means no audible click).
    pub boundary_click_ratio: f32,
    pub mean_boundary_mel_l1: f32,
    pub mean_interior_mel_l1: f32,
    /// `mean_boundary_mel_l1 / mean_interior_mel_l1`.
    pub boundary_mel_flux_ratio: f32,
}

/// Vocodes a `[t_frames × 40]` Vocos log-mel spectrogram through the frozen `VoiceVocosModel`
/// + `istft_16khz` strictly under `without_autodiff()`.
pub fn vocode_mel_to_pcm(
    vocos: &VoiceVocosModel,
    mel: &[f32],
    t_frames: usize,
    device: &Device,
) -> Result<Vec<f32>, WorkspaceError> {
    let infer_dev = device.clone().without_autodiff();
    let expected = t_frames * VOICE_MEL_BANDS;
    let mut padded = vec![-10.0f32; expected];
    let n = mel.len().min(expected);
    padded[..n].copy_from_slice(&mel[..n]);

    let mel_t = Tensor::<3>::from_data(TensorData::new(padded, [1, t_frames, VOICE_MEL_BANDS]), &infer_dev);
    let valid_vocos = vocos.clone().valid().to_device(&infer_dev);
    let (log_mag_t, cos_t, sin_t) = valid_vocos.forward(mel_t);
    let log_mag = log_mag_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let cos_p = cos_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let sin_p = sin_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    Ok(istft_16khz(&log_mag, &cos_p, &sin_p, t_frames))
}

/// Runs `VoiceVocosModel` to predict `(log_mag, cos_p, sin_p)` and refines phase via 16-iter
/// Fast Griffin-Lim (`M142-1`) to eliminate broadband Hann OLA cancellation.
pub fn vocode_mel_to_pcm_gl16(
    vocos: &VoiceVocosModel,
    mel: &[f32],
    t_frames: usize,
    seed: u64,
    device: &Device,
) -> Result<Vec<f32>, WorkspaceError> {
    let infer_dev = device.clone().without_autodiff();
    let expected = t_frames * VOICE_MEL_BANDS;
    let mut padded = vec![-10.0f32; expected];
    let n = mel.len().min(expected);
    padded[..n].copy_from_slice(&mel[..n]);

    let mel_t = Tensor::<3>::from_data(TensorData::new(padded, [1, t_frames, VOICE_MEL_BANDS]), &infer_dev);
    let valid_vocos = vocos.clone().valid().to_device(&infer_dev);
    let (log_mag_t, cos_t, sin_t) = valid_vocos.forward(mel_t);
    let log_mag = log_mag_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let cos_p = cos_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let sin_p = sin_t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let mag: Vec<f32> = log_mag
        .iter()
        .map(|v| v.clamp(-10.0, 6.0).exp())
        .collect();
    Ok(crate::neural_voice::fast_griffin_lim_16khz(
        &mag,
        Some((&cos_p, &sin_p)),
        t_frames,
        16,
        seed,
    ))
}

/// Crossfades overlapping mel chunks using a raised-cosine window.
pub fn crossfade_mel_chunks(
    chunks: &[Vec<f32>],
    mel_bands: usize,
    overlap_frames: usize,
) -> (Vec<f32>, Vec<usize>) {
    if chunks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut out = chunks[0].clone();
    let mut boundaries = Vec::with_capacity(chunks.len().saturating_sub(1));
    for chunk in &chunks[1..] {
        let out_frames = out.len() / mel_bands;
        let cur_frames = chunk.len() / mel_bands;
        let ov = overlap_frames.min(out_frames).min(cur_frames);
        let ov_start_frame = out_frames - ov;
        boundaries.push(ov_start_frame + ov / 2);
        for f in 0..ov {
            let alpha = 0.5 * (1.0 - (PI * (f as f32 + 0.5) / (ov.max(1) as f32)).cos());
            let dst_base = (ov_start_frame + f) * mel_bands;
            let src_base = f * mel_bands;
            for b in 0..mel_bands {
                out[dst_base + b] = out[dst_base + b] * (1.0 - alpha) + chunk[src_base + b] * alpha;
            }
        }
        out.extend_from_slice(&chunk[ov * mel_bands..]);
    }
    (out, boundaries)
}

/// Crossfades overlapping 16 kHz PCM chunks using a raised-cosine window.
pub fn crossfade_pcm_chunks(chunks: &[Vec<f32>], overlap_samples: usize) -> (Vec<f32>, Vec<usize>) {
    if chunks.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut out = chunks[0].clone();
    let mut boundaries = Vec::with_capacity(chunks.len().saturating_sub(1));
    for chunk in &chunks[1..] {
        let ov = overlap_samples.min(out.len()).min(chunk.len());
        let ov_start = out.len() - ov;
        boundaries.push(ov_start + ov / 2);
        for i in 0..ov {
            let alpha = 0.5 * (1.0 - (PI * (i as f32 + 0.5) / (ov.max(1) as f32)).cos());
            out[ov_start + i] = out[ov_start + i] * (1.0 - alpha) + chunk[i] * alpha;
        }
        out.extend_from_slice(&chunk[ov..]);
    }
    (out, boundaries)
}

/// Computes PCM click ratio and mel flux ratio across chunk boundaries.
pub fn compute_seam_metrics(
    pcm: &[f32],
    boundary_pcm_indices: &[usize],
    mel: &[f32],
    mel_bands: usize,
    boundary_mel_frames: &[usize],
) -> SeamMetrics {
    let mut max_boundary_jump = 0.0f32;
    let mut interior_jumps = Vec::new();
    let guard = 64usize;

    if pcm.len() >= 2 {
        for i in 1..pcm.len() {
            let jump = (pcm[i] - pcm[i - 1]).abs();
            let near_boundary = boundary_pcm_indices
                .iter()
                .any(|&b| i >= b.saturating_sub(guard) && i <= b.saturating_add(guard));
            if near_boundary {
                if jump > max_boundary_jump {
                    max_boundary_jump = jump;
                }
            } else {
                interior_jumps.push(jump);
            }
        }
    }
    interior_jumps.sort_by(|a, b| a.total_cmp(b));
    let p99_interior_jump = if interior_jumps.is_empty() {
        1e-5
    } else {
        let idx = ((interior_jumps.len() - 1) * 99) / 100;
        interior_jumps[idx].max(1e-5)
    };
    let boundary_click_ratio = max_boundary_jump / p99_interior_jump;

    let t_frames = mel.len().checked_div(mel_bands).unwrap_or(0);
    let mut b_flux_sum = 0.0f32;
    let mut b_flux_n = 0usize;
    let mut i_flux_sum = 0.0f32;
    let mut i_flux_n = 0usize;
    for t in 1..t_frames {
        let mut l1 = 0.0f32;
        for f in 0..mel_bands {
            l1 += (mel[t * mel_bands + f] - mel[(t - 1) * mel_bands + f]).abs();
        }
        l1 /= mel_bands.max(1) as f32;
        let is_boundary = boundary_mel_frames
            .iter()
            .any(|&b| t >= b.saturating_sub(1) && t <= b.saturating_add(1));
        if is_boundary {
            b_flux_sum += l1;
            b_flux_n += 1;
        } else {
            i_flux_sum += l1;
            i_flux_n += 1;
        }
    }
    let mean_boundary_mel_l1 = if b_flux_n > 0 {
        b_flux_sum / b_flux_n as f32
    } else {
        0.0
    };
    let mean_interior_mel_l1 = if i_flux_n > 0 {
        (i_flux_sum / i_flux_n as f32).max(1e-5)
    } else {
        1e-5
    };
    let boundary_mel_flux_ratio = mean_boundary_mel_l1 / mean_interior_mel_l1;

    SeamMetrics {
        max_boundary_jump,
        p99_interior_jump,
        boundary_click_ratio,
        mean_boundary_mel_l1,
        mean_interior_mel_l1,
        boundary_mel_flux_ratio,
    }
}

/// [`RoutedDecoder`] exposing [`SoundImaginationRenderer`] + frozen [`VoiceVocosModel`]
/// through `DecoderRegistry`. Every emitted [`SensoryFrame`] is explicitly tagged
/// `is_imagination = true` (`M67`) and carries zero text/phonemes.
pub struct SoundImaginationRoutedDecoder {
    id: DecoderId,
    channel: DecoderChannelKind,
    renderer: SoundImaginationRenderer,
    vocos: Option<VoiceVocosModel>,
    audio_encoder: Option<crate::multimodal_monitor::AudioMonitorEncoder>,
    monitor: Option<crate::multimodal_monitor::MultimodalSelfMonitor>,
    meta: Option<SoundImaginationMeta>,
    device: Device,
    steps: usize,
    cfg_scale: f32,
    pub last_rendered_frame: Option<SensoryFrame>,
    pub last_rendered_pcm: Option<Vec<f32>>,
    pub last_monitor_cycle_cosine: Option<f32>,
    pub total_accepted_renders: u64,
    pub total_rejected_renders: u64,
}

impl SoundImaginationRoutedDecoder {
    pub fn new(
        id: impl Into<String>,
        renderer: SoundImaginationRenderer,
        vocos: Option<VoiceVocosModel>,
        device: Device,
    ) -> Self {
        Self {
            id: DecoderId(id.into()),
            channel: DecoderChannelKind::SoundImagination,
            renderer,
            vocos,
            audio_encoder: None,
            monitor: None,
            meta: None,
            device,
            steps: SOUND_IMAG_DEFAULT_STEPS,
            cfg_scale: 1.5,
            last_rendered_frame: None,
            last_rendered_pcm: None,
            last_monitor_cycle_cosine: None,
            total_accepted_renders: 0,
            total_rejected_renders: 0,
        }
    }

    pub fn with_meta(mut self, meta: Option<SoundImaginationMeta>) -> Self {
        if let Some(ref m) = meta {
            self.cfg_scale = m.default_cfg_scale.max(1.0);
        }
        self.meta = meta;
        self
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps.clamp(2, 32);
        self
    }

    pub fn with_cfg_scale(mut self, cfg_scale: f32) -> Self {
        self.cfg_scale = cfg_scale.max(1.0);
        self
    }

    /// Attaches an M113 [`MultimodalSelfMonitor`] + frozen `NeuralAudioEncoder` to gate
    /// emitted audio imagination clips on signal health and cycle consistency (`R-241`).
    pub fn with_self_monitor(
        mut self,
        audio_encoder: impl Into<crate::multimodal_monitor::AudioMonitorEncoder>,
        monitor: crate::multimodal_monitor::MultimodalSelfMonitor,
    ) -> Self {
        self.audio_encoder = Some(audio_encoder.into());
        self.monitor = Some(monitor);
        self
    }

    pub fn audio_monitor_encoder_label(&self) -> Option<&'static str> {
        self.audio_encoder.as_ref().map(|e| e.label())
    }
}

impl RoutedDecoder for SoundImaginationRoutedDecoder {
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
        let slots = normalize_slots_flat(
            engine.cached_slots_flat(),
            self.renderer.num_slots(),
            self.renderer.latent_dim(),
        );
        let detail_raw = engine
            .acoustic_detail_bank()
            .retrieve(z, 1)
            .into_iter()
            .find(|(cos, entry)| *cos >= 0.70 && entry.fine_log_mel.len() == SOUND_IMAG_DETAIL_DIM)
            .map(|(_, entry)| entry.fine_log_mel.as_slice());
        let detail_norm = detail_raw.and_then(|d| {
            self.meta
                .as_ref()
                .is_some_and(|m| m.normalize_detail)
                .then(|| z_normalize_vec(d))
        });
        let detail_opt = detail_norm.as_deref().or(detail_raw);
        let gl16_meta = self.meta.as_ref().filter(|m| m.is_sound_gl16());

        let render_once = |seed: u64| -> Option<Vec<f32>> {
            if let Some(m) = gl16_meta {
                let mel = self
                    .renderer
                    .sample_mel_with_norm(
                        &slots,
                        detail_opt,
                        None,
                        SOUND_IMAG_MEL_FRAMES,
                        self.steps,
                        self.cfg_scale,
                        seed,
                        m.mel_norm_mean,
                        m.mel_norm_std,
                        -14.0,
                        5.0,
                        1.0,
                        &self.device,
                    )
                    .ok()?;
                Some(crate::neural_voice::vocode_sound_mel_gl16(
                    &mel,
                    SOUND_IMAG_MEL_FRAMES,
                    seed,
                ))
            } else {
                let vocos = self.vocos.as_ref()?;
                let mel = self
                    .renderer
                    .sample_mel(
                        &slots,
                        detail_opt,
                        None,
                        SOUND_IMAG_MEL_FRAMES,
                        self.steps,
                        self.cfg_scale,
                        seed,
                        &self.device,
                    )
                    .ok()?;
                vocode_mel_to_pcm(vocos, &mel, SOUND_IMAG_MEL_FRAMES, &self.device).ok()
            }
        };

        let accepted_pcm: Option<Vec<f32>> =
            if let (Some(audio_enc), Some(monitor)) = (&self.audio_encoder, &self.monitor) {
                let dec = monitor.monitor_audio(
                    z,
                    packet.thought.epoch,
                    audio_enc,
                    &self.device,
                    render_once,
                );
                if let Some(((pcm, _z_re), sc)) = dec.winner {
                    self.last_monitor_cycle_cosine = Some(sc.cycle_cosine);
                    self.total_accepted_renders = self.total_accepted_renders.saturating_add(1);
                    Some(pcm)
                } else {
                    self.total_rejected_renders = self.total_rejected_renders.saturating_add(1);
                    None
                }
            } else {
                render_once(packet.thought.epoch).inspect(|_| {
                    self.total_accepted_renders = self.total_accepted_renders.saturating_add(1);
                })
            };

        if let Some(pcm) = accepted_pcm {
            self.last_rendered_pcm = Some(pcm.clone());
            self.last_rendered_frame = Some(
                SensoryFrame {
                    modality: ModalityId::audio(),
                    embedding: l2_normalize(z),
                    raw_features: Some(pcm),
                    text: None,
                    salience: 0.5,
                    source_summary: Some(format!("sound_imagination_e{}", packet.thought.epoch)),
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
        slots_flat: &[f32],
        target_z: &[f32],
        seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        if modality != crate::multimodal_monitor::SketchModality::Audio {
            return None;
        }
        let (audio_enc, monitor) = (self.audio_encoder.as_ref()?, self.monitor.as_ref()?);
        if target_z.len() != self.renderer.latent_dim() {
            return None;
        }
        let slots = normalize_slots_flat(
            slots_flat,
            self.renderer.num_slots(),
            self.renderer.latent_dim(),
        );
        let gl16_meta = self.meta.as_ref().filter(|m| m.is_sound_gl16());
        let dec = monitor.monitor_audio(
            target_z,
            seed,
            audio_enc,
            &self.device,
            |cand_seed| {
                if let Some(m) = gl16_meta {
                    let mel = self
                        .renderer
                        .sample_mel_with_norm(
                            &slots,
                            None,
                            None,
                            SOUND_IMAG_MEL_FRAMES,
                            self.steps,
                            self.cfg_scale,
                            cand_seed,
                            m.mel_norm_mean,
                            m.mel_norm_std,
                            -14.0,
                            5.0,
                            1.0,
                            &self.device,
                        )
                        .ok()?;
                    Some(crate::neural_voice::vocode_sound_mel_gl16(
                        &mel,
                        SOUND_IMAG_MEL_FRAMES,
                        cand_seed,
                    ))
                } else {
                    let vocos = self.vocos.as_ref()?;
                    let mel = self
                        .renderer
                        .sample_mel(
                            &slots,
                            None,
                            None,
                            SOUND_IMAG_MEL_FRAMES,
                            self.steps,
                            self.cfg_scale,
                            cand_seed,
                            &self.device,
                        )
                        .ok()?;
                    vocode_mel_to_pcm(vocos, &mel, SOUND_IMAG_MEL_FRAMES, &self.device).ok()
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
    use crate::neural_voice::VoiceVocosConfig;

    #[test]
    fn sound_imagination_forward_and_sample_finite() {
        let dev = Device::default();
        let cfg = SoundImaginationConfig::tiny_for_test();
        let model = SoundImaginationRenderer::new(&cfg, &dev);
        let z = deterministic_unit_vec(7, cfg.latent_dim);
        let slots = slots_from_summary(&z, cfg.num_slots);
        let detail = vec![0.1f32; cfg.detail_dim];
        let prefix = vec![-2.0f32; SOUND_IMAG_PREFIX_FRAMES * cfg.mel_bands];

        let m_none = model
            .sample_mel(&slots, None, None, 64, 4, 1.0, 1, &dev)
            .expect("slots-only sample");
        assert_eq!(m_none.len(), 64 * cfg.mel_bands);
        assert!(m_none.iter().all(|v| v.is_finite() && *v >= -10.0 && *v <= 5.0));

        let m_both = model
            .sample_mel(&slots, Some(&detail), Some(&prefix), 64, 4, 1.5, 2, &dev)
            .expect("slots+detail+prefix sample");
        assert_eq!(m_both.len(), 64 * cfg.mel_bands);
        assert!(m_both.iter().all(|v| v.is_finite() && *v >= -10.0 && *v <= 5.0));
    }

    #[test]
    fn sound_imagination_loss_decreases_on_synthetic_batch() {
        let dev = Device::flex().autodiff();
        dev.seed(7);
        let cfg = SoundImaginationConfig::tiny_for_test();
        let mut model = SoundImaginationRenderer::new(&cfg, &dev);
        let mut optim = AdamWConfig::new().init();

        let batch_n = 2usize;
        let t_frames = 32usize;
        let z0 = deterministic_unit_vec(11, cfg.latent_dim);
        let z1 = deterministic_unit_vec(22, cfg.latent_dim);
        let mut slots = slots_from_summary(&z0, cfg.num_slots);
        slots.extend(slots_from_summary(&z1, cfg.num_slots));

        let mel_target = vec![-1.5f32; batch_n * t_frames * cfg.mel_bands];
        let prefix_mel = vec![0.0f32; batch_n * t_frames * cfg.mel_bands];
        let prefix_mask = vec![0.0f32; batch_n * t_frames];
        let detail = vec![0.0f32; batch_n * cfg.detail_dim];
        let dp = vec![0.0f32; batch_n];
        let ck = vec![1.0f32; batch_n];

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..16 {
            let loss = model.cfm_batch_loss(
                &mel_target,
                &prefix_mel,
                &prefix_mask,
                &slots,
                &detail,
                &dp,
                &ck,
                batch_n,
                t_frames,
                step as u64 + 100,
                &dev,
            );
            let val = loss
                .clone()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("loss scalar")[0];
            assert!(val.is_finite());
            if step == 0 {
                first_loss = val;
            }
            last_loss = val;
            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(2e-2, model, grads_params);
        }
        assert!(
            last_loss < first_loss,
            "expected OT-CFM loss to drop: first={first_loss:.4} last={last_loss:.4}"
        );
    }

    #[test]
    fn sound_imagination_multistep_overlap_add_zero_clicks() {
        let dev = Device::default();
        let sr = 16_000.0f32;
        let len = 8_000usize;
        // Two smooth 440 Hz chunks with deliberately mismatched phase at the hard splice boundary.
        let c1: Vec<f32> = (0..len).map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / sr).sin()).collect();
        let c2: Vec<f32> = (0..len)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / sr + PI).sin())
            .collect();

        let mut naive = c1.clone();
        let naive_boundary = vec![naive.len()];
        naive.extend_from_slice(&c2);
        let naive_metrics = compute_seam_metrics(&naive, &naive_boundary, &[], 0, &[]);

        let (xfade, xfade_boundary) =
            crossfade_pcm_chunks(&[c1, c2], SOUND_IMAG_OVERLAP_PCM_SAMPLES);
        let xfade_metrics = compute_seam_metrics(&xfade, &xfade_boundary, &[], 0, &[]);

        assert!(
            xfade_metrics.boundary_click_ratio <= 1.5,
            "expected click-free crossfade ratio <= 1.5, got {:.3}",
            xfade_metrics.boundary_click_ratio
        );
        assert!(
            xfade_metrics.max_boundary_jump < naive_metrics.max_boundary_jump,
            "expected crossfade jump ({:.4}) < naive jump ({:.4})",
            xfade_metrics.max_boundary_jump,
            naive_metrics.max_boundary_jump
        );

        // Also smoke-test full renderer sequence path with tiny config.
        let cfg = SoundImaginationConfig::tiny_for_test();
        let model = SoundImaginationRenderer::new(&cfg, &dev);
        let vocos = VoiceVocosModel::new(&VoiceVocosConfig::tiny_for_test(), &dev);
        let seq = model
            .render_sequence_overlap_add(
                &[
                    slots_from_summary(&deterministic_unit_vec(1, cfg.latent_dim), cfg.num_slots),
                    slots_from_summary(&deterministic_unit_vec(2, cfg.latent_dim), cfg.num_slots),
                ],
                &[None, None],
                &vocos,
                2,
                1.0,
                42,
                &dev,
            )
            .expect("render sequence");
        assert!(!seq.pcm.is_empty());
        assert!(seq.pcm.iter().all(|v| v.is_finite()));
        assert_eq!(seq.boundary_pcm_indices.len(), 1);
        assert_eq!(seq.boundary_mel_frames.len(), 1);
    }

    #[test]
    fn m140_2_audio_monitor_encoder_prefers_env_htsat_and_monitors_m93_sound() {
        use crate::audio_dual_stream::EnvironmentalAudioEncoder;
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use crate::multimodal_monitor::{
            AudioMonitorEncoder, MultimodalMonitorConfig, MultimodalSelfMonitor,
        };
        use crate::neural_encoders::NeuralAudioEncoder;
        use crate::output_pipeline::RoutedDecoder;
        use neuroaxis_core::{
            DecoderChannelKind, EpochTelemetry, ThoughtState,
        };
        use neuroaxis_memory::AssociativeMemory;

        let dev = Device::flex();
        dev.seed(1402);
        let dim = 32usize;
        let tmp_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m140_2_audio_mon_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create tmp ckpt dir");

        let env_only_dir = tmp_dir.join("both");
        let env_meta_dir = tmp_dir.join("env_meta");
        let speech_only_dir = tmp_dir.join("speech_only");
        let env_fallback_dir = tmp_dir.join("env_fallback");
        std::fs::create_dir_all(&env_only_dir).expect("both dir");
        std::fs::create_dir_all(&env_meta_dir).expect("env meta dir");
        std::fs::create_dir_all(&speech_only_dir).expect("speech dir");
        std::fs::create_dir_all(&env_fallback_dir).expect("env fallback dir");

        let env_enc = EnvironmentalAudioEncoder::new(dim, &dev);
        let speech_enc = NeuralAudioEncoder::new(dim, &dev);
        env_enc
            .save_checkpoint(&env_only_dir.join("audio_env_encoder_32d.bpk"))
            .expect("save env enc");
        speech_enc
            .save_checkpoint(&env_only_dir.join("audio_encoder_32d.bpk"))
            .expect("save speech enc in both");
        env_enc
            .save_checkpoint(&env_meta_dir.join("audio_env_encoder_32d.bpk"))
            .expect("save env enc meta");
        speech_enc
            .save_checkpoint(&env_meta_dir.join("audio_encoder_32d.bpk"))
            .expect("save speech enc meta");
        std::fs::write(
            env_meta_dir.join("sound_imagination_32d.meta.json"),
            r#"{"audio_encoder": "audio_env_encoder"}"#,
        )
        .expect("write env meta sidecar");
        speech_enc
            .save_checkpoint(&speech_only_dir.join("audio_encoder_32d.bpk"))
            .expect("save speech enc fallback");
        env_enc
            .save_checkpoint(&env_fallback_dir.join("audio_env_encoder_32d.bpk"))
            .expect("save env enc only");

        // 1. Without an env-audio sidecar, load_preferred matches current M93 (BcResNet).
        let (matched, matched_path) =
            AudioMonitorEncoder::load_preferred(&env_only_dir, dim, &dev).expect("load matched");
        assert!(!matched.is_env_htsat());
        assert_eq!(matched.label(), "speech_bcresnet");
        assert!(matched_path.ends_with("audio_encoder_32d.bpk"));

        // 2. When sound_imagination_{dim}d.meta.json declares audio_env_encoder (or via
        //    load_env_preferred), load_preferred selects HTS-AT-Tiny.
        let (meta_env, meta_env_path) =
            AudioMonitorEncoder::load_preferred(&env_meta_dir, dim, &dev).expect("load meta env");
        assert!(meta_env.is_env_htsat());
        assert_eq!(meta_env.label(), "env_hts_at");
        assert!(meta_env_path.ends_with("audio_env_encoder_32d.bpk"));

        let (pref, pref_path) =
            AudioMonitorEncoder::load_env_preferred(&env_only_dir, dim, &dev)
                .expect("load env preferred");
        assert!(pref.is_env_htsat());
        assert_eq!(pref.label(), "env_hts_at");
        assert!(pref_path.ends_with("audio_env_encoder_32d.bpk"));

        // 3. When only audio_env_encoder_32d.bpk exists, load_preferred falls back cleanly.
        let (env_fb, env_fb_path) =
            AudioMonitorEncoder::load_preferred(&env_fallback_dir, dim, &dev)
                .expect("load env fallback");
        assert!(env_fb.is_env_htsat());
        assert_eq!(env_fb.label(), "env_hts_at");
        assert!(env_fb_path.ends_with("audio_env_encoder_32d.bpk"));

        // 4. When only audio_encoder_32d.bpk exists, load_env_preferred falls back cleanly.
        let (fb, fb_path) =
            AudioMonitorEncoder::load_env_preferred(&speech_only_dir, dim, &dev)
                .expect("load speech fallback");
        assert!(!fb.is_env_htsat());
        assert_eq!(fb.label(), "speech_bcresnet");
        assert!(fb_path.ends_with("audio_encoder_32d.bpk"));

        // 3. SoundImaginationRoutedDecoder uses EnvHtsAt monitor with 0 M67 memory mutations.
        let mut s_cfg = SoundImaginationConfig::tiny_for_test();
        s_cfg.latent_dim = dim;
        let renderer = SoundImaginationRenderer::new(&s_cfg, &dev);
        let vocos = VoiceVocosModel::new(&VoiceVocosConfig::tiny_for_test(), &dev);
        let monitor = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
            min_audio_cycle_cosine: -1.0,
            fast_accept_audio_cosine: Some(-1.0),
            max_candidates: 1,
            min_audio_rms: 0.0,
            max_audio_peak: 100.0,
            ..Default::default()
        });
        let mut dec =
            SoundImaginationRoutedDecoder::new("m140_2_test", renderer, Some(vocos), dev.clone())
                .with_steps(2)
                .with_self_monitor(pref, monitor);
        assert_eq!(dec.audio_monitor_encoder_label(), Some("env_hts_at"));

        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let engine = CognitiveEngine::new(
            WorkspaceModel::new(&wcfg, &dev),
            AssociativeMemory::new(dim),
            wcfg,
            dev,
        );
        let c0 = engine.memory().concept_count();
        let r0 = engine.memory().relations().len();
        let s0 = engine.memory().total_synapse_count();
        let e0 = engine.memory().episode_count();

        let pkt = neuroaxis_core::RoutedOutputPacket {
            epoch: 1,
            decoder_id: DecoderId::new("m140_2_test"),
            channel: DecoderChannelKind::SoundImagination,
            gate_prob: 1.0,
            workspace_summary: deterministic_unit_vec(7, dim),
            context_state: vec![0.0; dim],
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            thought: ThoughtState {
                epoch: 1,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: neuroaxis_core::LanguageTag::en(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: EpochTelemetry {
                    epoch: 1,
                    input_summary: "m140_2_test".to_string(),
                    active_concepts: Vec::new(),
                    recalled_associations: Vec::new(),
                    workspace_energy: 0.0,
                    slot_energies: Vec::new(),
                    prediction_surprise: 0.0,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.25),
                        (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.25),
                        (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.25),
                        (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.25),
                    ],
                    free_energy: 0.0,
                    epistemic_dispersion: 0.0,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.1,
                    subjective_time_density: 0.0,
                    timestamp_unix_secs: 1_700_000_000,
                    router_gates: Vec::new(),
                    is_inner_voice: false,
                    is_imagination: true,
                    affect: neuroaxis_core::AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: None,
                    contrast_correction: None,
                    actions: Vec::new(),
                },
                context_state: vec![0.0; dim],
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            },
        };
        dec.on_routed(&pkt, &engine);
        assert_eq!(dec.total_accepted_renders + dec.total_rejected_renders, 1);
        if let Some(frame) = &dec.last_rendered_frame {
            assert!(frame.is_imagination, "M67 imagination tag must remain true");
        }
        assert_eq!(engine.memory().concept_count(), c0);
        assert_eq!(engine.memory().relations().len(), r0);
        assert_eq!(engine.memory().total_synapse_count(), s0);
        assert_eq!(engine.memory().episode_count(), e0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn m142_1_sound_stft_avoids_plus5_clipping_on_loud_sine() {
        let n = SOUND_IMAG_CHUNK_PCM_SAMPLES;
        let sr = 16_000.0f32;
        let pcm: Vec<f32> = (0..n)
            .map(|i| 0.8 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / sr).sin())
            .collect();
        let (_, _, _, old_mel, _) = stft_features_16khz(&pcm, SOUND_IMAG_MEL_FRAMES);
        let (_, _, _, new_mel, _) =
            crate::neural_voice::stft_sound_features_16khz(&pcm, SOUND_IMAG_MEL_FRAMES);
        let old_max = old_mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let new_max = new_mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (old_max - 5.0).abs() < 1e-4,
            "expected legacy stft_features_16khz to hard-clip at +5.0, got {old_max}"
        );
        assert!(
            new_max < 4.5 && new_max > 0.0,
            "expected scaled sound STFT peak < 4.5 (unclipped), got {new_max}"
        );
    }

    #[test]
    fn m142_1_fast_griffin_lim_reconstructs_sound_mel_cleanly() {
        let n = SOUND_IMAG_CHUNK_PCM_SAMPLES;
        let sr = 16_000.0f32;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let pcm: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr;
                let tone = 0.25 * (2.0 * PI * 440.0 * t).sin()
                    + 0.15 * (2.0 * PI * 1320.0 * t).sin();
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = (((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.08;
                tone + noise
            })
            .collect();
        let mel = pcm_16k_to_sound_vocos_mel(&pcm, SOUND_IMAG_MEL_FRAMES);
        let pcm_hat =
            crate::neural_voice::vocode_sound_mel_gl16(&mel, SOUND_IMAG_MEL_FRAMES, 42);
        assert_eq!(pcm_hat.len(), n);
        assert!(pcm_hat.iter().all(|v| v.is_finite()));
        let rms = (pcm_hat.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
        assert!(rms > 0.05, "expected non-trivial reconstructed RMS, got {rms}");
        let mel_hat = pcm_16k_to_sound_vocos_mel(&pcm_hat, SOUND_IMAG_MEL_FRAMES);
        let l1 = mel
            .iter()
            .zip(mel_hat.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / mel.len() as f32;
        assert!(
            l1 < 0.55,
            "expected sound mel roundtrip L1 < 0.55 with RL+FastGL16, got {l1}"
        );
    }

    #[test]
    fn m142_1_slot_pos_nonzero_breaks_cross_attn_symmetry() {
        let dev = Device::default();
        let cfg = SoundImaginationConfig::tiny_for_test();
        let model = SoundImaginationRenderer::new(&cfg, &dev);
        let sp = model
            .slot_pos
            .val()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("slot_pos vec");
        let mean = sp.iter().sum::<f32>() / sp.len() as f32;
        let std = (sp.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / sp.len() as f32).sqrt();
        assert!(std > 0.01, "expected nonzero Normal(0,0.02) slot_pos init, got std={std}");
        assert_ne!(
            &sp[..cfg.d_model],
            &sp[cfg.d_model..cfg.d_model * 2],
            "slot_pos rows must be distinct to break cross-attention symmetry"
        );
        let z = deterministic_unit_vec(7, cfg.latent_dim);
        let slots = slots_from_summary(&z, cfg.num_slots);
        let det = z_normalize_vec(&vec![0.1f32; cfg.detail_dim]);
        let mel = model
            .sample_mel_with_norm(
                &slots,
                Some(&det),
                None,
                SOUND_IMAG_MEL_FRAMES,
                2,
                1.5,
                11,
                -7.5,
                3.5,
                -14.0,
                5.0,
                1.0,
                &dev,
            )
            .expect("sample_mel_with_norm finite");
        assert_eq!(mel.len(), SOUND_IMAG_MEL_FRAMES * cfg.mel_bands);
        assert!(mel.iter().all(|v| v.is_finite() && *v >= -14.0 && *v <= 5.0));
    }
}
