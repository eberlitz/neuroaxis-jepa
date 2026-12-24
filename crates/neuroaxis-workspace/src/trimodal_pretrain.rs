//! M121 (`DATA-6`): Synchronized Tri-Modal Pre-Training (Video + Sound + Text).
//!
//! Eliminates Stage-2 tug-of-war by jointly training compact warm-started modules
//! against pre-extracted permissive tri-modal shards (`Video + Sound + Text`) with
//! 4 balanced losses:
//! 1. **Masked `V-JEPA` Temporal Physics (`Vision(t) -> Vision(t+dt)`, NO text):**
//!    Predicts the next frame embedding from a randomly masked 4-frame context clip
//!    via `TemporalVisionEncoder::forward_clip(ctx, None)` plus a temporal-violation
//!    contrastive surprise margin separating physically plausible continuations from
//!    shuffled/teleported jumps (targeting `IntPhys 2` beyond the `copy_last` control).
//! 2. **`Vision(t) <-> Audio(t)` `SigLIP` Pairwise Sync (NO text):**
//!    Aligns `VisionDualTowerEncoder` and `EnvironmentalAudioEncoder` directly on
//!    synchronized clip pairs without relying on text captions.
//! 3. **`Vision/Audio <-> Text` `SigLIP` with Text Modality Dropout (`p = 0.4`):**
//!    Targets frozen eval-space embeddings (`0.75 * ContextualText + 0.25 * Grounding`)
//!    so `WiC` and `LoCoMo` stay invariant, while dropping text on `40%` of batches so
//!    Losses 1 & 2 carry real representation weight.
//! 4. **`M117` Dual-Stream Audio Split + `M119` Fusion Hygiene:**
//!    Trains `FusionHygieneAdapter` (`RMSNorm + α_k`, branch dropout, orthogonal
//!    `z_shared`/`z_private` decorrelation + `SIGReg`) and calibrates `AudioStreamGate`
//!    on train-only `SpeechCmd` vs environmental clips so speech routes cleanly to
//!    frozen Encoder A (`audio_encoder_512d.bpk`).

use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Param;
use burn::nn::loss::MseLoss;
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::DEFAULT_CONCEPT_DIM;
use neuroaxis_grounding::init_fp32_master_adamw;
use neuroaxis_ingest::TriModalClip;
use serde::{Deserialize, Serialize};

use crate::audio_dual_stream::{
    AudioEnvEncoderMeta, AudioStreamGate, AudioStreamGateConfig, EnvironmentalAudioEncoder,
    mix_log_mels_0db,
};
use crate::fusion_hygiene::{
    FusionHygieneAdapter, FusionHygieneConfig, compute_fusion_hygiene_loss,
};
use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::neural_encoders::{
    AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES, NeuralAudioEncoder, SPATIAL_TEMPORAL_CHANNELS,
    SPATIAL_TEMPORAL_PATCHES, SpatialTemporalPredictor, VIDEO_CLIP_FRAMES, spatial_map_to_patches,
};
use crate::vision_dual_tower::{VisionDualTowerEncoder, compute_siglip_loss};
use crate::world_model::compute_sigreg_loss;

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn rand_f32(state: &mut u64) -> f32 {
    (next_u64(state) as f64 / u64::MAX as f64) as f32
}

fn shuffle_indices(n: usize, state: &mut u64) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (next_u64(state) as usize) % (i + 1);
        idx.swap(i, j);
    }
    idx
}

/// Converts a single `frame_size x frame_size x 3` u8 RGB buffer into normalized `[3, H, W]` CHW f32.
pub fn rgb_u8_to_chw_norm(rgb: &[u8], frame_size: usize) -> Vec<f32> {
    let hw = frame_size * frame_size;
    let mut out = vec![0.0f32; 3 * hw];
    let inv = 1.0 / 255.0;
    let mean = [0.481f32, 0.458, 0.408];
    let std = [0.268f32, 0.261, 0.276];
    for p in 0..hw {
        let b = p * 3;
        if b + 2 >= rgb.len() {
            break;
        }
        out[p] = (rgb[b] as f32 * inv - mean[0]) / std[0];
        out[hw + p] = (rgb[b + 1] as f32 * inv - mean[1]) / std[1];
        out[2 * hw + p] = (rgb[b + 2] as f32 * inv - mean[2]) / std[2];
    }
    out
}

/// Pre-encoded text target bundled with each tri-modal clip.
#[derive(Debug, Clone)]
pub struct TriModalPreparedClip {
    pub frames_chw: Vec<Vec<f32>>, // 5 x [3 * H * W]
    pub mel_40x64: Vec<f32>,
    pub text_target: Vec<f32>, // frozen 512d eval-space target
    pub is_real_audio: bool,
    pub frame_size: usize,
}

/// Optional static anchor pair (`image + frozen text target`) to prevent Stage-2 forgetting.
#[derive(Debug, Clone)]
pub struct StaticVisionAnchor {
    pub chw_norm: Vec<f32>,
    pub frame_size: usize,
    pub text_target: Vec<f32>,
    pub neg_text_target: Option<Vec<f32>>,
}

/// Optional static environmental audio anchor (`mel + frozen text target`).
#[derive(Debug, Clone)]
pub struct StaticAudioAnchor {
    pub mel_40x64: Vec<f32>,
    pub text_target: Vec<f32>,
}

/// Configuration for `M121` synchronized tri-modal pre-training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriModalTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    /// Bernoulli probability of dropping text loss on a batch (recommended `0.3–0.5`).
    pub text_dropout_p: f32,
    /// Probability of masking one context frame in `[0..3]` for masked V-JEPA prediction.
    pub mask_frame_p: f32,
    pub w_temporal: f32,
    pub w_av_sync: f32,
    pub w_text_siglip: f32,
    pub w_fusion_hygiene: f32,
    pub w_anchor_replay: f32,
    /// Learning-rate multiplier for `VisionDualTowerEncoder`. `0.0` keeps vision frozen
    /// outside autodiff (guaranteed `0.00 pp` drift on `COCO`/`SugarCrepe`).
    pub vision_lr_scale: f64,
    /// Learning-rate multiplier for `EnvironmentalAudioEncoder` (`0.10` preserves `ESC-50`).
    pub audio_lr_scale: f64,
    /// Margin for temporal-violation contrastive surprise loss (`possible < impossible`).
    pub temporal_margin: f32,
    /// Weight for explicit beat-copy-last surprise margin (`pred_surprise < copy_last_surprise`).
    pub w_beat_copy_last: f32,
    /// When `true` (Arm A static control), disables Loss 1 (temporal), Loss 2 (V<->A sync),
    /// and sets `text_dropout_p = 0.0`.
    pub static_only_control: bool,
    pub seed: u64,
    pub dim: usize,
}

impl Default for TriModalTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 12,
            batch_size: 8,
            lr: 5e-4,
            text_dropout_p: 0.4,
            mask_frame_p: 0.25,
            w_temporal: 8.0,
            w_av_sync: 3.0,
            w_text_siglip: 1.0,
            w_fusion_hygiene: 0.5,
            w_anchor_replay: 0.6,
            vision_lr_scale: 0.0,
            audio_lr_scale: 0.25,
            temporal_margin: 0.25,
            w_beat_copy_last: 0.50,
            static_only_control: false,
            seed: 42,
            dim: DEFAULT_CONCEPT_DIM,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriModalEpochReport {
    pub epoch: usize,
    pub loss_total: f32,
    pub loss_temporal_vjepa: f32,
    pub loss_av_siglip: f32,
    pub loss_text_siglip: f32,
    pub loss_fusion_hygiene: f32,
    pub loss_anchor: f32,
    pub text_drop_frac: f32,
    pub val_av_r5: f32,
    pub val_temporal_cos: f32,
    pub val_copy_last_cos: f32,
    pub val_violation_acc: f32,
    pub elapsed_secs: f32,
}

/// Learnable `SigLIP` temperature/bias pairs for `M121`.
#[derive(Module, Debug)]
pub struct TriModalSigLipParams {
    pub av_temp: Param<Tensor<1>>,
    pub av_bias: Param<Tensor<1>>,
    pub vt_temp: Param<Tensor<1>>,
    pub vt_bias: Param<Tensor<1>>,
    pub at_temp: Param<Tensor<1>>,
    pub at_bias: Param<Tensor<1>>,
}

impl TriModalSigLipParams {
    pub fn new(device: &Device) -> Self {
        let mk = |v: f32| Param::from_tensor(Tensor::<1>::from_floats([v], device));
        Self {
            av_temp: mk(10.0),
            av_bias: mk(-5.0),
            vt_temp: mk(10.0),
            vt_bias: mk(-5.0),
            at_temp: mk(10.0),
            at_bias: mk(-5.0),
        }
    }
}

/// Computes temporal-violation contrastive loss + prediction loss on `TemporalVisionEncoder`.
pub fn compute_temporal_violation_loss(
    pred_next_z: Tensor<2>,
    z_pos: Tensor<2>,
    z_neg: Tensor<2>,
    clip_raw: Tensor<2>,
    margin: f32,
    step_seed: u64,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let cos_pos = (pred_next_z.clone() * z_pos.clone()).sum_dim(1); // [B, 1]
    let cos_neg = (pred_next_z.clone() * z_neg).sum_dim(1); // [B, 1]
    let surprise_pos = cos_pos.mul_scalar(-1.0).add_scalar(1.0);
    let surprise_neg = cos_neg.mul_scalar(-1.0).add_scalar(1.0);

    let l_pred = surprise_pos.clone().mean()
        + MseLoss::new().forward(pred_next_z, z_pos, burn::nn::loss::Reduction::Mean) * 2.0;

    let raw_margin = surprise_pos - surprise_neg + margin;
    let l_viol = activation::relu(raw_margin).mean();

    let l_sig = compute_sigreg_loss(clip_raw, 16, step_seed.wrapping_mul(13).wrapping_add(5));
    (l_pred.reshape([1]), l_viol.reshape([1]), l_sig.reshape([1]))
}

/// Calibrates `AudioStreamGateConfig` from train-only speech (`SpeechCmd train`) vs
/// environmental (`FSD50K` / tri-modal env) mel spectrograms.
pub fn calibrate_audio_gate_from_train_splits(
    speech_mels: &[Vec<f32>],
    env_mels: &[Vec<f32>],
) -> AudioStreamGateConfig {
    if speech_mels.is_empty() || env_mels.is_empty() {
        return AudioStreamGate::default().config;
    }
    let n_ov = speech_mels.len().min(env_mels.len()).min(256);
    let overlap_mels: Vec<Vec<f32>> = (0..n_ov)
        .map(|k| mix_log_mels_0db(&speech_mels[k % speech_mels.len()], &env_mels[(k * 7) % env_mels.len()]))
        .collect();
    AudioStreamGate::calibrate(speech_mels, env_mels, &overlap_mels)
}

/// Helper to prepare a `TriModalClip` using a pre-encoded frozen 512d text target.
pub fn prepare_trimodal_clip(clip: &TriModalClip, text_target: Vec<f32>) -> TriModalPreparedClip {
    let frames_chw = clip
        .frames_rgb_u8
        .iter()
        .map(|f| rgb_u8_to_chw_norm(f, clip.entry.frame_size))
        .collect();
    TriModalPreparedClip {
        frames_chw,
        mel_40x64: clip.mel_40x64.clone(),
        text_target,
        is_real_audio: clip.entry.has_real_audio,
        frame_size: clip.entry.frame_size,
    }
}

/// Computes motion-weighted per-patch L1 + cosine loss (`R-283`), finite-difference velocity loss
/// (`R-284`), and beat-`copy_last` margin loss over `[B, P=64, C=320]` patch grids.
pub fn compute_motion_weighted_patch_loss(
    pred: Tensor<3>,
    target: Tensor<3>,
    last: Tensor<3>,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let [b, p, _c] = pred.dims();
    let eps = 1e-6_f32;
    let delta_tgt = target.clone() - last.clone();
    let l1_last = delta_tgt.clone().abs().mean_dim(2); // [B, P, 1]
    let w_p = (l1_last.clone() * (1.0 / 0.25))
        .clamp(0.0, 2.0)
        .mul_scalar(4.0)
        .add_scalar(1.0)
        .detach(); // [B, P, 1]

    let l1_pred = (pred.clone() - target.clone()).abs().mean_dim(2); // [B, P, 1]
    let num = (pred.clone() * target.clone()).sum_dim(2);
    let den = ((pred.clone() * pred.clone()).sum_dim(2) + eps).sqrt()
        * ((target.clone() * target.clone()).sum_dim(2) + eps).sqrt();
    let cos_err = (num / den).mul_scalar(-1.0).add_scalar(1.0); // [B, P, 1]
    let l_patch = (w_p.clone() * (l1_pred.clone() + cos_err * 0.5))
        .mean()
        .reshape([1]);

    let delta_pred = pred - last;
    let l_vel = (w_p.clone() * (delta_pred - delta_tgt).abs().mean_dim(2))
        .mean()
        .reshape([1]);

    let margin = activation::relu(l1_pred - l1_last.detach() + 0.02);
    let l_beat = (w_p * margin).reshape([b, p, 1]).mean().reshape([1]);
    (l_patch, l_vel, l_beat)
}

/// Outputs returned after `M121`/`H6` synchronized tri-modal training.
pub struct TriModalTrainResult {
    pub vision: VisionDualTowerEncoder,
    pub temporal: SpatialTemporalPredictor,
    pub audio_env: EnvironmentalAudioEncoder,
    pub fusion: FusionHygieneAdapter,
    pub gate_config: AudioStreamGateConfig,
    pub reports: Vec<TriModalEpochReport>,
    pub best_val_score: f32,
}

fn read_scalar(t: Tensor<1>) -> Result<f32, WorkspaceError> {
    let v = t
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    Ok(v.first().copied().unwrap_or(0.0))
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_trimodal_val(
    vision: &VisionDualTowerEncoder,
    temporal: &SpatialTemporalPredictor,
    audio_env: &EnvironmentalAudioEncoder,
    val_clips: &[TriModalPreparedClip],
    dim: usize,
    infer_dev: &Device,
) -> Result<(f32, f32, f32, f32), WorkspaceError> {
    if val_clips.is_empty() {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }
    let n = val_clips.len();
    let vis_v = vision.clone().valid().to_device(infer_dev);
    let temp_v = temporal.clone().valid().to_device(infer_dev);
    let aud_v = audio_env.clone().valid().to_device(infer_dev);
    let p = SPATIAL_TEMPORAL_PATCHES;
    let c_ch = SPATIAL_TEMPORAL_CHANNELS;

    let mut vis_clips_real: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut aud_vecs_real: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut vis_clips_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut aud_vecs_all: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut z4_vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut z3_vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut pred_vecs: Vec<Vec<f32>> = Vec::with_capacity(n);

    for c in val_clips {
        let fs = c.frame_size;
        if c.frames_chw.len() < 5 {
            continue;
        }
        let mut flat_img = Vec::with_capacity(5 * 3 * fs * fs);
        for f in &c.frames_chw[..5] {
            flat_img.extend_from_slice(f);
        }
        let img_t = Tensor::<4>::from_data(TensorData::new(flat_img, [5, 3, fs, fs]), infer_dev);
        let fwd = vis_v.forward_all(img_t);
        let z_frames_vec = fwd
            .z_shared
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let patches = spatial_map_to_patches(fwd.spatial_map); // [5, 64, 320]
        let ctx = patches
            .slice([0..VIDEO_CLIP_FRAMES, 0..p, 0..c_ch])
            .reshape([1, VIDEO_CLIP_FRAMES, p, c_ch]);
        let (clip_z, _, _, pred_next) = temp_v.forward_spatial_clip_full(ctx, None);
        let clip_vec = clip_z
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let pred_vec = pred_next
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let aud_vec = aud_v.forward_mel_valid(&c.mel_40x64, 1, infer_dev)?;
        if c.is_real_audio {
            vis_clips_real.push(clip_vec.clone());
            aud_vecs_real.push(aud_vec.clone());
        }
        vis_clips_all.push(clip_vec);
        aud_vecs_all.push(aud_vec);
        z3_vecs.push(z_frames_vec[3 * dim..4 * dim].to_vec());
        z4_vecs.push(z_frames_vec[4 * dim..5 * dim].to_vec());
        pred_vecs.push(pred_vec);
    }

    let m = vis_clips_all.len();
    if m == 0 {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }

    let cos = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-8)
    };

    // H6: score V<->A R@5 strictly on contact-synced real-audio clips when present.
    let (av_vis, av_aud) = if !vis_clips_real.is_empty() {
        (&vis_clips_real, &aud_vecs_real)
    } else {
        (&vis_clips_all, &aud_vecs_all)
    };
    let mut hits_r5 = 0usize;
    for (i, vc) in av_vis.iter().enumerate() {
        let mut sims: Vec<(usize, f32)> = av_aud
            .iter()
            .enumerate()
            .map(|(j, av)| (j, cos(vc, av)))
            .collect();
        sims.sort_by(|a, b| b.1.total_cmp(&a.1));
        if sims.iter().take(5).any(|&(j, _)| j == i) {
            hits_r5 += 1;
        }
    }
    let av_r5 = hits_r5 as f32 / av_vis.len() as f32;

    let mut temp_cos_sum = 0.0f32;
    let mut copy_cos_sum = 0.0f32;
    let mut viol_ok = 0usize;
    for i in 0..m {
        let cp = cos(&pred_vecs[i], &z4_vecs[i]);
        let cc = cos(&z3_vecs[i], &z4_vecs[i]);
        let neg_j = (i + m / 2 + 1) % m;
        let cn = cos(&pred_vecs[i], &z4_vecs[neg_j]);
        temp_cos_sum += cp;
        copy_cos_sum += cc;
        if cp > cn {
            viol_ok += 1;
        }
    }

    Ok((
        av_r5,
        temp_cos_sum / m as f32,
        copy_cos_sum / m as f32,
        viol_ok as f32 / m as f32,
    ))
}

/// Single differentiable bundle so `burn`'s `Gradients` is consumed exactly once per step.
#[derive(Module, Debug)]
struct TriModalTrainBundle {
    vision: VisionDualTowerEncoder,
    temporal: SpatialTemporalPredictor,
    audio_env: EnvironmentalAudioEncoder,
    fusion: FusionHygieneAdapter,
    siglip: TriModalSigLipParams,
}

/// Runs `M121` synchronized tri-modal pre-training across `vision`, `temporal`, `audio_env`,
/// and `fusion` while keeping `audio_speech` (Encoder A) frozen.
///
/// When `cfg.vision_lr_scale == 0.0`, `VisionDualTowerEncoder` stays strictly frozen outside
/// autodiff (guaranteed `0.00 pp` drift on `COCO`/`SugarCrepe`).
#[allow(clippy::too_many_arguments)]
pub fn train_trimodal_sync<F>(
    vision: VisionDualTowerEncoder,
    temporal: SpatialTemporalPredictor,
    audio_env: EnvironmentalAudioEncoder,
    fusion: FusionHygieneAdapter,
    audio_speech_frozen: Option<&NeuralAudioEncoder>,
    train_clips: &[TriModalPreparedClip],
    val_clips: &[TriModalPreparedClip],
    static_vis_anchors: &[StaticVisionAnchor],
    static_aud_anchors: &[StaticAudioAnchor],
    speech_gate_mels: &[Vec<f32>],
    env_gate_mels: &[Vec<f32>],
    cfg: &TriModalTrainConfig,
    device: &Device,
    mut on_epoch: F,
) -> Result<TriModalTrainResult, WorkspaceError>
where
    F: FnMut(&TriModalEpochReport),
{
    if train_clips.len() < 4 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "need at least 4 training tri-modal clips, got {}",
            train_clips.len()
        )));
    }
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let dim = cfg.dim;
    let bs = cfg.batch_size.max(2).min(train_clips.len());
    let mut rng = cfg.seed.max(1);
    let freeze_vision = cfg.vision_lr_scale <= 0.0;
    let audio_lr_scale = cfg.audio_lr_scale.max(0.0);

    let gate_config = calibrate_audio_gate_from_train_splits(speech_gate_mels, env_gate_mels);
    let speech_frozen_valid = audio_speech_frozen.map(|a| a.clone().valid().to_device(&infer_dev));
    let vision_frozen_valid = if freeze_vision {
        Some(vision.clone().valid().to_device(&infer_dev))
    } else {
        None
    };

    let mut bundle = TriModalTrainBundle {
        vision: vision.valid().to_device(&train_dev).train(),
        temporal: temporal.valid().to_device(&train_dev).train(),
        audio_env: audio_env.valid().to_device(&train_dev).train(),
        fusion: fusion.valid().to_device(&train_dev).train(),
        siglip: TriModalSigLipParams::new(&train_dev).train(),
    };
    let fh_cfg = FusionHygieneConfig {
        dim,
        num_streams: 3,
        branch_dropout_p: 0.20,
        lambda_decorr: 25.0,
        ..FusionHygieneConfig::default()
    };

    let mut opt_temporal = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut opt_audio = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut opt_vision = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut opt_fusion = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));
    let mut opt_siglip = init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));

    let mut reports = Vec::with_capacity(cfg.epochs);
    let mut best_val_score = f32::NEG_INFINITY;
    let mut best_vision = bundle.vision.clone();
    let mut best_temporal = bundle.temporal.clone();
    let mut best_audio_env = bundle.audio_env.clone();
    let mut best_fusion = bundle.fusion.clone();

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        let order = shuffle_indices(train_clips.len(), &mut rng);
        let n_batches = (order.len() / bs).max(1);

        let mut acc_total = 0.0f32;
        let mut acc_temp = 0.0f32;
        let mut acc_av = 0.0f32;
        let mut acc_txt = 0.0f32;
        let mut acc_fh = 0.0f32;
        let mut acc_anc = 0.0f32;
        let mut text_dropped_batches = 0usize;

        let progress = if cfg.epochs > 1 {
            ep as f64 / (cfg.epochs - 1) as f64
        } else {
            0.0
        };
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));

        for bi in 0..n_batches {
            let start = bi * bs;
            let end = (start + bs).min(order.len());
            let b = end - start;
            if b < 2 {
                continue;
            }
            let step_seed = (ep as u64)
                .wrapping_mul(10_000)
                .wrapping_add(bi as u64)
                .wrapping_add(cfg.seed);

            let fs = train_clips[order[start]].frame_size;
            let mut flat_frames = Vec::with_capacity(b * 5 * 3 * fs * fs);
            let mut flat_mel = Vec::with_capacity(b * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
            let mut flat_txt = Vec::with_capacity(b * dim);
            let mut speech_refs: Vec<Vec<f32>> = Vec::with_capacity(b);
            let mut real_audio_indices: Vec<i64> = Vec::with_capacity(b);

            for (bi_local, &ci) in order[start..end].iter().enumerate() {
                let c = &train_clips[ci];
                if c.is_real_audio {
                    real_audio_indices.push(bi_local as i64);
                }
                for frame in c.frames_chw.iter().take(5) {
                    flat_frames.extend_from_slice(frame);
                }
                flat_mel.extend_from_slice(&c.mel_40x64);
                flat_txt.extend_from_slice(&c.text_target);
                if let Some(ref sp_enc) = speech_frozen_valid {
                    let s_vec = sp_enc
                        .forward_mel_valid(&c.mel_40x64, 1, &infer_dev)
                        .unwrap_or_else(|_| vec![0.0; dim]);
                    speech_refs.push(s_vec);
                }
            }

            let (z_all, patches_all) = if let Some(ref vis_v) = vision_frozen_valid {
                let frames_infer = Tensor::<4>::from_data(
                    TensorData::new(flat_frames, [b * 5, 3, fs, fs]),
                    &infer_dev,
                );
                let out = vis_v.forward_all(frames_infer);
                let z_data = out.z_shared.into_data();
                let p_data = spatial_map_to_patches(out.spatial_map).into_data();
                (
                    Tensor::<2>::from_data(z_data, &train_dev),
                    Tensor::<3>::from_data(p_data, &train_dev),
                )
            } else {
                let frames_t = Tensor::<4>::from_data(
                    TensorData::new(flat_frames, [b * 5, 3, fs, fs]),
                    &train_dev,
                );
                let out = bundle.vision.forward_all(frames_t);
                (out.z_shared, spatial_map_to_patches(out.spatial_map))
            };
            let p_grid = SPATIAL_TEMPORAL_PATCHES;
            let c_ch = SPATIAL_TEMPORAL_CHANNELS;
            let mel_t = Tensor::<4>::from_data(
                TensorData::new(flat_mel, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_dev,
            );
            let txt_t = l2_normalize_rows(
                Tensor::<2>::from_data(TensorData::new(flat_txt, [b, dim]), &train_dev),
                dim,
            );

            let z_5 = z_all.reshape([b, 5, dim]);
            let z_3 = z_5.clone().slice([0..b, 3..4, 0..dim]).reshape([b, dim]).detach();
            let z_target_pos = z_5
                .clone()
                .slice([0..b, 4..5, 0..dim])
                .reshape([b, dim])
                .detach();
            let neg_idx: Vec<i64> = (0..b).map(|i| ((i + 1) % b) as i64).collect();
            let neg_idx_t =
                Tensor::<1, Int>::from_data(TensorData::new(neg_idx, [b]), &train_dev);
            let z_target_neg_cross = z_target_pos.clone().select(0, neg_idx_t).detach();
            let z_target_neg_intra = z_5.slice([0..b, 0..1, 0..dim]).reshape([b, dim]).detach();

            let p_5 = patches_all.reshape([b, 5, p_grid, c_ch]);
            let p_ctx_raw = p_5.clone().slice([0..b, 0..VIDEO_CLIP_FRAMES, 0..p_grid, 0..c_ch]);
            let p_last = p_5
                .clone()
                .slice([0..b, 3..4, 0..p_grid, 0..c_ch])
                .reshape([b, p_grid, c_ch])
                .detach();
            let p_target = p_5
                .clone()
                .slice([0..b, 4..5, 0..p_grid, 0..c_ch])
                .reshape([b, p_grid, c_ch])
                .detach();

            let p_ctx = if !cfg.static_only_control && rand_f32(&mut rng) < cfg.mask_frame_p {
                let mask_t = (next_u64(&mut rng) as usize) % VIDEO_CLIP_FRAMES;
                let mut m_vals = vec![1.0f32; VIDEO_CLIP_FRAMES];
                m_vals[mask_t] = 0.0;
                let m_t = Tensor::<4>::from_data(
                    TensorData::new(m_vals, [1, VIDEO_CLIP_FRAMES, 1, 1]),
                    &train_dev,
                );
                p_ctx_raw.clone() * m_t
            } else {
                p_ctx_raw.clone()
            };

            let (z_vis_clip, clip_raw, pred_next_spatial, pred_next_z) =
                bundle.temporal.forward_spatial_clip_full(p_ctx, None);
            let (z_aud_env, _) = bundle.audio_env.forward_all(mel_t);
            let z_aud_env = l2_normalize_rows(z_aud_env, dim);

            let mut total_loss = Tensor::<1>::zeros([1], &train_dev);
            let mut v_temp = 0.0f32;
            let mut v_av = 0.0f32;
            let mut v_txt = 0.0f32;
            let mut v_fh = 0.0f32;
            let mut v_anc = 0.0f32;

            // Loss 1: Motion-weighted Patch L1 + Velocity + Beat-copy-last + 2-step rollout (R-283/284/285).
            if !cfg.static_only_control && cfg.w_temporal > 0.0 {
                let (l_patch_1, l_vel_1, l_beat_1) = compute_motion_weighted_patch_loss(
                    pred_next_spatial,
                    p_target.clone(),
                    p_last.clone(),
                );
                // 2-step autoregressive rollout: [0,0,1,2] -> pred_3 -> [0,1,2,pred_3] -> pred_4.
                let f0 = p_ctx_raw.clone().slice([0..b, 0..1, 0..p_grid, 0..c_ch]);
                let f12 = p_ctx_raw.clone().slice([0..b, 1..3, 0..p_grid, 0..c_ch]);
                let ctx_2a = Tensor::cat(vec![f0.clone(), f0.clone(), f12.clone()], 1);
                let (pred_3, _) = bundle.temporal.forward_spatial_clip(ctx_2a, None);
                let ctx_2b = Tensor::cat(vec![f0, f12, pred_3.reshape([b, 1, p_grid, c_ch])], 1);
                let (pred_4_roll, _) = bundle.temporal.forward_spatial_clip(ctx_2b, None);
                let (l_patch_2, l_vel_2, _) =
                    compute_motion_weighted_patch_loss(pred_4_roll, p_target, p_last);

                let (l_pred_z, l_viol_cross, l_sig) = compute_temporal_violation_loss(
                    pred_next_z.clone(),
                    z_target_pos.clone(),
                    z_target_neg_cross,
                    clip_raw.clone(),
                    cfg.temporal_margin,
                    step_seed,
                );
                let (_, l_viol_intra, _) = compute_temporal_violation_loss(
                    pred_next_z.clone(),
                    z_target_pos.clone(),
                    z_target_neg_intra,
                    clip_raw,
                    cfg.temporal_margin * 0.5,
                    step_seed.wrapping_add(1),
                );
                let surprise_pred = (pred_next_z * z_target_pos.clone())
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0);
                let surprise_copy = ((z_3 * z_target_pos)
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0))
                .detach();
                let l_beat_copy = activation::relu(surprise_pred - surprise_copy + 0.01)
                    .mean()
                    .reshape([1]);
                let l_temporal = l_patch_1.mul_scalar(1.5)
                    + l_vel_1.mul_scalar(1.0)
                    + l_beat_1.mul_scalar(cfg.w_beat_copy_last)
                    + (l_patch_2 + l_vel_2 * 0.5).mul_scalar(0.5)
                    + l_pred_z.mul_scalar(0.35)
                    + l_viol_cross.mul_scalar(0.25)
                    + l_viol_intra.mul_scalar(0.25)
                    + l_beat_copy.mul_scalar(0.25)
                    + l_sig.mul_scalar(0.10);
                v_temp = read_scalar(l_temporal.clone())?;
                total_loss = total_loss + l_temporal.mul_scalar(cfg.w_temporal);
            }

            // Loss 2: Vision(t) <-> Audio(t) SigLIP pairwise sync strictly on contact-synced
            // `is_real_audio` clips (never polluting gradients with silent CLEVRER clips).
            if !cfg.static_only_control && cfg.w_av_sync > 0.0 && real_audio_indices.len() >= 2 {
                let n_ra = real_audio_indices.len();
                let ra_idx = Tensor::<1, Int>::from_data(
                    TensorData::new(real_audio_indices, [n_ra]),
                    &train_dev,
                );
                let z_vis_ra = z_vis_clip.clone().select(0, ra_idx.clone());
                let z_aud_ra = z_aud_env.clone().select(0, ra_idx);
                let l_av = compute_siglip_loss(
                    z_vis_ra,
                    z_aud_ra,
                    bundle.siglip.av_temp.val().clamp(1.0, 35.0),
                    bundle.siglip.av_bias.val(),
                );
                v_av = read_scalar(l_av.clone())?;
                total_loss = total_loss + l_av.mul_scalar(cfg.w_av_sync);
            }

            // Loss 3: Vision/Audio <-> Text SigLIP with text modality dropout (p = 0.3–0.5).
            let drop_text = !cfg.static_only_control && rand_f32(&mut rng) < cfg.text_dropout_p;
            if drop_text {
                text_dropped_batches += 1;
            } else if cfg.w_text_siglip > 0.0 {
                let l_vt = compute_siglip_loss(
                    z_vis_clip.clone(),
                    txt_t.clone(),
                    bundle.siglip.vt_temp.val().clamp(1.0, 35.0),
                    bundle.siglip.vt_bias.val(),
                );
                let l_at = compute_siglip_loss(
                    z_aud_env.clone(),
                    txt_t.clone(),
                    bundle.siglip.at_temp.val().clamp(1.0, 35.0),
                    bundle.siglip.at_bias.val(),
                );
                let l_txt = (l_vt + l_at).mul_scalar(0.5);
                v_txt = read_scalar(l_txt.clone())?;
                total_loss = total_loss + l_txt.mul_scalar(cfg.w_text_siglip);
            }

            // Loss 4: M119 Fusion Hygiene.
            if cfg.w_fusion_hygiene > 0.0 {
                let z_aud_for_fh = if speech_refs.len() == b {
                    let mut sp_flat = Vec::with_capacity(b * dim);
                    for sv in &speech_refs {
                        sp_flat.extend_from_slice(sv);
                    }
                    let sp_t =
                        Tensor::<2>::from_data(TensorData::new(sp_flat, [b, dim]), &train_dev);
                    l2_normalize_rows(sp_t * 0.35 + z_aud_env.clone() * 0.65, dim)
                } else {
                    z_aud_env.clone()
                };
                let present = Tensor::<2>::ones([b, 3], &train_dev);
                let mut drop_vals = vec![1.0f32; b * 3];
                for i in 0..b {
                    if rand_f32(&mut rng) < fh_cfg.branch_dropout_p {
                        let dk = (next_u64(&mut rng) as usize) % 3;
                        drop_vals[i * 3 + dk] = 0.0;
                    }
                }
                let drop_mask =
                    Tensor::<2>::from_data(TensorData::new(drop_vals, [b, 3]), &train_dev);
                let anchor_hub = l2_normalize_rows(
                    (z_vis_clip.clone().detach() + z_aud_for_fh.clone().detach() + txt_t.clone())
                        * (1.0 / 3.0),
                    dim,
                );
                let streams = vec![Some(z_vis_clip), Some(z_aud_for_fh), Some(txt_t)];
                let (l_fh, _) = compute_fusion_hygiene_loss(
                    &bundle.fusion,
                    &fh_cfg,
                    &streams,
                    &anchor_hub,
                    &present,
                    &drop_mask,
                    step_seed,
                    &train_dev,
                )?;
                v_fh = read_scalar(l_fh.clone())?;
                total_loss = total_loss + l_fh.mul_scalar(cfg.w_fusion_hygiene);
            }

            // Static anchor replay to prevent catastrophic forgetting.
            if cfg.w_anchor_replay > 0.0 {
                let mut l_anc_opt: Option<Tensor<1>> = None;
                if !freeze_vision && !static_vis_anchors.is_empty() {
                    let ab = 4usize.min(static_vis_anchors.len());
                    let afs = static_vis_anchors[0].frame_size;
                    let mut a_img = Vec::with_capacity(ab * 3 * afs * afs);
                    let mut a_txt = Vec::with_capacity(ab * dim);
                    for _ in 0..ab {
                        let idx = (next_u64(&mut rng) as usize) % static_vis_anchors.len();
                        let anc = &static_vis_anchors[idx];
                        if anc.frame_size == afs {
                            a_img.extend_from_slice(&anc.chw_norm);
                            a_txt.extend_from_slice(&anc.text_target);
                        }
                    }
                    if a_txt.len() == ab * dim {
                        let img_a = Tensor::<4>::from_data(
                            TensorData::new(a_img, [ab, 3, afs, afs]),
                            &train_dev,
                        );
                        let txt_a = l2_normalize_rows(
                            Tensor::<2>::from_data(TensorData::new(a_txt, [ab, dim]), &train_dev),
                            dim,
                        );
                        let z_a = bundle.vision.forward_all(img_a).z_shared;
                        let l_anc_v = (z_a * txt_a)
                            .sum_dim(1)
                            .mul_scalar(-1.0)
                            .add_scalar(1.0)
                            .mean()
                            .reshape([1]);
                        l_anc_opt = Some(l_anc_v);
                    }
                }
                if !static_aud_anchors.is_empty() {
                    let aab = 4usize.min(static_aud_anchors.len());
                    let mut am = Vec::with_capacity(aab * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
                    let mut at = Vec::with_capacity(aab * dim);
                    for _ in 0..aab {
                        let idx = (next_u64(&mut rng) as usize) % static_aud_anchors.len();
                        am.extend_from_slice(&static_aud_anchors[idx].mel_40x64);
                        at.extend_from_slice(&static_aud_anchors[idx].text_target);
                    }
                    let m_a = Tensor::<4>::from_data(
                        TensorData::new(am, [aab, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                        &train_dev,
                    );
                    let t_a = l2_normalize_rows(
                        Tensor::<2>::from_data(TensorData::new(at, [aab, dim]), &train_dev),
                        dim,
                    );
                    let (za, _) = bundle.audio_env.forward_all(m_a);
                    let l_anc_a = (l2_normalize_rows(za, dim) * t_a)
                        .sum_dim(1)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .mean()
                        .reshape([1]);
                    l_anc_opt = Some(match l_anc_opt {
                        Some(lv) => (lv + l_anc_a).mul_scalar(0.5),
                        None => l_anc_a,
                    });
                }
                if let Some(l_anc) = l_anc_opt {
                    v_anc = read_scalar(l_anc.clone())?;
                    total_loss = total_loss + l_anc.mul_scalar(cfg.w_anchor_replay);
                }
            }

            let v_tot = read_scalar(total_loss.clone())?;
            if !v_tot.is_finite() {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "non-finite M121 loss at epoch {} batch {}: {v_tot}",
                    ep + 1,
                    bi + 1
                )));
            }

            let mut raw_grads = total_loss.backward();
            let g_temporal = GradientsParams::from_module(&mut raw_grads, &bundle.temporal);
            bundle.temporal = opt_temporal.step(lr, bundle.temporal, g_temporal);
            if audio_lr_scale > 0.0 {
                let g_audio = GradientsParams::from_module(&mut raw_grads, &bundle.audio_env);
                bundle.audio_env = opt_audio.step(lr * audio_lr_scale, bundle.audio_env, g_audio);
            }
            if !freeze_vision {
                let g_vision = GradientsParams::from_module(&mut raw_grads, &bundle.vision);
                bundle.vision = opt_vision.step(lr * cfg.vision_lr_scale, bundle.vision, g_vision);
            }
            let g_fusion = GradientsParams::from_module(&mut raw_grads, &bundle.fusion);
            bundle.fusion = opt_fusion.step(lr, bundle.fusion, g_fusion);
            let g_siglip = GradientsParams::from_module(&mut raw_grads, &bundle.siglip);
            bundle.siglip = opt_siglip.step(lr, bundle.siglip, g_siglip);

            acc_total += v_tot;
            acc_temp += v_temp;
            acc_av += v_av;
            acc_txt += v_txt;
            acc_fh += v_fh;
            acc_anc += v_anc;
        }

        let inv_b = 1.0 / (n_batches.max(1) as f32);
        let (val_av_r5, val_temp_cos, val_copy_cos, val_viol_acc) = evaluate_trimodal_val(
            &bundle.vision,
            &bundle.temporal,
            &bundle.audio_env,
            val_clips,
            dim,
            &infer_dev,
        )?;
        let report = TriModalEpochReport {
            epoch: ep + 1,
            loss_total: acc_total * inv_b,
            loss_temporal_vjepa: acc_temp * inv_b,
            loss_av_siglip: acc_av * inv_b,
            loss_text_siglip: acc_txt * inv_b,
            loss_fusion_hygiene: acc_fh * inv_b,
            loss_anchor: acc_anc * inv_b,
            text_drop_frac: text_dropped_batches as f32 * inv_b,
            val_av_r5,
            val_temporal_cos: val_temp_cos,
            val_copy_last_cos: val_copy_cos,
            val_violation_acc: val_viol_acc,
            elapsed_secs: ep_t0.elapsed().as_secs_f32(),
        };
        let score = if cfg.static_only_control {
            -report.loss_total
        } else {
            val_av_r5 + val_viol_acc
        };
        if score >= best_val_score {
            best_val_score = score;
            best_vision = bundle.vision.clone();
            best_temporal = bundle.temporal.clone();
            best_audio_env = bundle.audio_env.clone();
            best_fusion = bundle.fusion.clone();
        }
        on_epoch(&report);
        reports.push(report);
    }

    Ok(TriModalTrainResult {
        vision: best_vision,
        temporal: best_temporal,
        audio_env: best_audio_env,
        fusion: best_fusion,
        gate_config,
        reports,
        best_val_score,
    })
}

/// Builds `AudioEnvEncoderMeta` with calibrated `M121` gate config.
pub fn build_m121_audio_env_meta(
    audio_env: &EnvironmentalAudioEncoder,
    dim: usize,
    gate: AudioStreamGateConfig,
    train_clips: usize,
    val_clips: usize,
) -> AudioEnvEncoderMeta {
    AudioEnvEncoderMeta {
        param_count: audio_env.param_count(),
        dim,
        gate,
        best_val_top1: 0.0,
        best_val_top5: 0.0,
        fsd50k_train_clips: train_clips,
        fsd50k_val_clips: val_clips,
        shared_esc50_ids: 0,
        permissive_only: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_clip(seed: u64, dim: usize, frame_size: usize) -> TriModalPreparedClip {
        let mut s = seed.max(1);
        let hw3 = frame_size * frame_size * 3;
        let frames_chw = (0..5)
            .map(|t| {
                let base = (t as f32) * 0.1 + (seed as f32) * 0.05;
                (0..hw3).map(|_| base + rand_f32(&mut s) * 0.2).collect()
            })
            .collect();
        let mel_40x64 = (0..AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES)
            .map(|_| rand_f32(&mut s) * 2.0 - 1.0)
            .collect();
        let mut text_target: Vec<f32> = (0..dim).map(|_| rand_f32(&mut s) * 2.0 - 1.0).collect();
        let norm = text_target.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut text_target {
            *v /= norm;
        }
        TriModalPreparedClip {
            frames_chw,
            mel_40x64,
            text_target,
            is_real_audio: true,
            frame_size,
        }
    }

    #[test]
    fn m121_temporal_violation_contrastive_separates_possible_from_impossible() {
        let dev = Device::default();
        let dim = 16usize;
        let pred = l2_normalize_rows(
            Tensor::<2>::from_data(TensorData::new(vec![1.0f32; 2 * dim], [2, dim]), &dev),
            dim,
        );
        let pos = pred.clone();
        let neg = pos.clone().mul_scalar(-1.0);
        let raw = pred.clone();
        let (l_pred, l_viol, l_sig) =
            compute_temporal_violation_loss(pred, pos, neg, raw, 0.25, 42);
        let p = read_scalar(l_pred).unwrap();
        let v = read_scalar(l_viol).unwrap();
        let s = read_scalar(l_sig).unwrap();
        assert!(p.is_finite() && p < 1e-4, "expected near-zero pred loss, got {p}");
        assert!(v.is_finite() && v < 1e-4, "expected zero violation loss when sep, got {v}");
        assert!(s.is_finite());
    }

    #[test]
    fn m121_audio_gate_calibration_preserves_speech_and_env_streams() {
        let make_speech = |shift: f32| -> Vec<f32> {
            let mut m = vec![-2.5f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
            for b in 6..20 {
                for t in 0..AUDIO_TIME_FRAMES {
                    let modv = if (t / 8) % 2 == 0 { 2.5 + shift } else { -1.5 };
                    m[b * AUDIO_TIME_FRAMES + t] = modv;
                }
            }
            m
        };
        let make_env = |val: f32| -> Vec<f32> {
            let mut m = vec![val; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
            for b in 0..4 {
                for t in 0..AUDIO_TIME_FRAMES {
                    m[b * AUDIO_TIME_FRAMES + t] = 2.5;
                }
            }
            for b in 28..40 {
                for t in 0..AUDIO_TIME_FRAMES {
                    m[b * AUDIO_TIME_FRAMES + t] = 2.5;
                }
            }
            m
        };
        let sp: Vec<Vec<f32>> = (0..10).map(|i| make_speech(i as f32 * 0.05)).collect();
        let ev: Vec<Vec<f32>> = (0..10).map(|i| make_env(0.2 + i as f32 * 0.03)).collect();
        let cfg = calibrate_audio_gate_from_train_splits(&sp, &ev);
        assert_eq!(
            cfg.speech_head.as_ref().map(Vec::len),
            Some(crate::audio_dual_stream::AUDIO_GATE_FEATURE_DIM + 1)
        );
        assert_eq!(
            cfg.env_head.as_ref().map(Vec::len),
            Some(crate::audio_dual_stream::AUDIO_GATE_FEATURE_DIM + 1)
        );
        assert!(cfg.env_only_weight > cfg.overlap_env_weight);
        let gate = AudioStreamGate::new(cfg);
        assert!(gate.decide(&sp[0]).env_weight <= 1e-6);
        assert!(gate.decide(&ev[0]).env_active);
    }

    #[test]
    fn m121_four_losses_finite_and_text_dropout_preserves_av_and_temporal_gradients() {
        let dev = Device::default();
        let dim = 32usize;
        let vis = VisionDualTowerEncoder::new(dim, &dev);
        let temp = SpatialTemporalPredictor::new(dim, &dev);
        let aud = EnvironmentalAudioEncoder::new(dim, &dev);
        let fh = FusionHygieneAdapter::new(
            &FusionHygieneConfig {
                dim,
                num_streams: 3,
                ..FusionHygieneConfig::default()
            },
            &dev,
        );
        let train_clips: Vec<TriModalPreparedClip> =
            (0..4).map(|i| make_synthetic_clip(10 + i, dim, 128)).collect();
        let val_clips: Vec<TriModalPreparedClip> =
            (0..2).map(|i| make_synthetic_clip(100 + i, dim, 128)).collect();
        let cfg = TriModalTrainConfig {
            epochs: 1,
            batch_size: 2,
            lr: 1e-4,
            text_dropout_p: 1.0,
            dim,
            ..TriModalTrainConfig::default()
        };
        let res = train_trimodal_sync(
            vis,
            temp,
            aud,
            fh,
            None,
            &train_clips,
            &val_clips,
            &[],
            &[],
            &[],
            &[],
            &cfg,
            &dev,
            |_| {},
        )
        .unwrap();
        assert_eq!(res.reports.len(), 1);
        let r = &res.reports[0];
        assert!(r.loss_total.is_finite());
        assert!(r.loss_temporal_vjepa > 0.0);
        assert!(r.loss_av_siglip > 0.0);
        assert_eq!(r.loss_text_siglip, 0.0);
        assert!((r.text_drop_frac - 1.0).abs() < 1e-5);
    }
}
