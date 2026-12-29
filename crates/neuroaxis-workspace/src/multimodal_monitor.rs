//! Milestone 113 (`BRAIN-6`): Selective re-entrant "Mind's Eye / Mind's Ear" monitor
//! and read-only mental sketchpad.
//!
//! Grounds two complementary cognitive mechanisms without adding any new `.bpk` weights:
//! - [`MultimodalSelfMonitor`] (visual/audio twin of `LeveltSelfMonitor`, `R-241`): re-encodes
//!   rendered frames/clips through the frozen `NeuralVisionEncoder` / `NeuralAudioEncoder`,
//!   checks `cos(Enc(render(z)), z)` plus basic signal-health bounds (NaN/Inf, flat frame,
//!   silent/exploded PCM), selects best-of-`K` (with optional fast-accept early exit), and
//!   rejects garbled/low-cycle renders before emission.
//! - [`MentalSketchpad`] (visuospatial/acoustic sketchpad, `R-272`): selective, cooldown-bounded
//!   (`<= 1`/turn), uncertainty-gated mental sketching strictly tagged `is_imagination = true`
//!   (`M67`), allowing **read-only `memory.recall` only** (enforced at compile time via
//!   immutable `&AssociativeMemory`) and structurally blocked inside multi-step `JEPA-2` latent
//!   rollouts (`0` per-step decode overhead).

use std::time::Instant;

use burn::tensor::{Tensor, TensorData};
use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, SensoryFrame, cosine_similarity, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::neural_encoders::{
    AUDIO_TARGET_SR, NeuralAudioEncoder, NeuralVisionEncoder, VISION_INPUT_SIZE,
    waveform_to_log_mel_40x64,
};
use crate::vision_dual_tower::VisionDualTowerEncoder;
use crate::WorkspaceError;

/// Frozen visual encoder used by [`MultimodalSelfMonitor`] for cycle-consistency checks.
pub enum VisualMonitorEncoder {
    /// Preferred M120+ 2D-RoPE dual-tower encoder (`vision_dual_tower_512d.bpk`).
    DualTower(Box<VisionDualTowerEncoder>),
    /// Legacy single-tower encoder fallback (`vision_encoder_512d.bpk`).
    Legacy(Box<NeuralVisionEncoder>),
}

impl VisualMonitorEncoder {
    /// Loads the preferred `VisionDualTowerEncoder` checkpoint from `ckpt_dir`, falling back to
    /// legacy `NeuralVisionEncoder` only when `vision_dual_tower_{dim}d.bpk` is absent.
    pub fn load_preferred(
        ckpt_dir: &std::path::Path,
        dim: usize,
        infer_dev: &Device,
    ) -> Result<(Self, std::path::PathBuf), WorkspaceError> {
        let dual_path = ckpt_dir.join(format!(
            "{}_{dim}d.bpk",
            crate::vision_dual_tower::VISION_DUAL_TOWER_CKPT_BASENAME
        ));
        if dual_path.is_file() {
            let dual = VisionDualTowerEncoder::new(dim, infer_dev)
                .load_checkpoint(&dual_path)
                .map_err(|e| WorkspaceError::Store(format!("load vision_dual_tower: {e}")))?;
            return Ok((Self::DualTower(Box::new(dual)), dual_path));
        }
        let legacy_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
        if legacy_path.is_file() {
            let legacy = NeuralVisionEncoder::new(dim, infer_dev)
                .load_checkpoint(&legacy_path)
                .map_err(|e| WorkspaceError::Store(format!("load vision_encoder: {e}")))?;
            return Ok((Self::Legacy(Box::new(legacy)), legacy_path));
        }
        Err(WorkspaceError::Store(format!(
            "missing vision encoder checkpoint in '{}' (expected '{}' or '{}')",
            ckpt_dir.display(),
            dual_path.display(),
            legacy_path.display()
        )))
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::DualTower(_) => "vision_dual_tower_512d.bpk",
            Self::Legacy(_) => "vision_encoder_512d.bpk",
        }
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        match self {
            Self::DualTower(dual) => dual.forward(images),
            Self::Legacy(legacy) => legacy.forward(images),
        }
    }

    /// Returns `(z [B, dim], spatial_map [B, 320, 8, 8])` for either visual encoder.
    pub fn forward_with_spatial_map(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        match self {
            Self::DualTower(dual) => dual.forward_with_spatial_map(images),
            Self::Legacy(legacy) => legacy.forward_with_spatial_map(images),
        }
    }

    /// Encodes a batch of normalized `128x128` CHW frames `[B, 3, 128, 128]`.
    pub fn encode_chw_batch(
        &self,
        flat_norm: &[f32],
        batch_n: usize,
        infer_dev: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        match self {
            Self::DualTower(dual) => dual.forward_chw_valid(flat_norm, batch_n, infer_dev),
            Self::Legacy(legacy) => legacy.encode_chw_batch(flat_norm, batch_n, infer_dev),
        }
    }
}

/// Frozen audio encoder used by [`MultimodalSelfMonitor`] for cycle-consistency checks (`M140-2`).
pub enum AudioMonitorEncoder {
    /// Preferred M117/M93 HTS-AT-Tiny environmental encoder (`audio_env_encoder_512d.bpk`).
    EnvHtsAt(Box<crate::audio_dual_stream::EnvironmentalAudioEncoder>),
    /// Speech-domain BcResNet fallback (`audio_encoder_512d.bpk`).
    SpeechBcResNet(Box<NeuralAudioEncoder>),
}

impl From<crate::audio_dual_stream::EnvironmentalAudioEncoder> for AudioMonitorEncoder {
    fn from(enc: crate::audio_dual_stream::EnvironmentalAudioEncoder) -> Self {
        Self::EnvHtsAt(Box::new(enc))
    }
}

impl From<NeuralAudioEncoder> for AudioMonitorEncoder {
    fn from(enc: NeuralAudioEncoder) -> Self {
        Self::SpeechBcResNet(Box::new(enc))
    }
}

impl AudioMonitorEncoder {
    /// Returns `true` when `sound_imagination_{dim}d.meta.json` explicitly declares an
    /// `HTS-AT-Tiny` / `audio_env_encoder` conditioning space (`M142-1` forward compatibility).
    fn sidecar_requests_env_htsat(ckpt_dir: &std::path::Path, dim: usize) -> bool {
        let meta_path = ckpt_dir.join(format!("sound_imagination_{dim}d.meta.json"));
        let Ok(raw) = std::fs::read_to_string(meta_path) else {
            return false;
        };
        let lc = raw.to_ascii_lowercase();
        lc.contains("audio_env_encoder") || lc.contains("env_hts_at")
    }

    /// Loads the frozen audio encoder matching `M93` Sound Imagination's trained latent space
    /// (`M140-2`). Checks `sound_imagination_{dim}d.meta.json` first: if it declares
    /// `audio_env_encoder` / `env_hts_at` (post-`M142-1`), prefers `audio_env_encoder_{dim}d.bpk`;
    /// otherwise matches the current `M93` checkpoint (`train.rs:3478`) by preferring
    /// `audio_encoder_{dim}d.bpk` (`BcResNet`), falling back to the alternate encoder if absent.
    pub fn load_preferred(
        ckpt_dir: &std::path::Path,
        dim: usize,
        infer_dev: &Device,
    ) -> Result<(Self, std::path::PathBuf), WorkspaceError> {
        if Self::sidecar_requests_env_htsat(ckpt_dir, dim) {
            return Self::load_env_preferred(ckpt_dir, dim, infer_dev);
        }
        let speech_path = ckpt_dir.join(format!("audio_encoder_{dim}d.bpk"));
        if speech_path.is_file() {
            let speech_enc = NeuralAudioEncoder::new(dim, infer_dev)
                .load_checkpoint(&speech_path)
                .map_err(|e| WorkspaceError::Store(format!("load audio_encoder: {e}")))?;
            return Ok((Self::SpeechBcResNet(Box::new(speech_enc)), speech_path));
        }
        let env_path = ckpt_dir.join(format!(
            "{}_{dim}d.bpk",
            crate::audio_dual_stream::AUDIO_ENV_CKPT_BASENAME
        ));
        if env_path.is_file() {
            let env_enc = crate::audio_dual_stream::EnvironmentalAudioEncoder::new(dim, infer_dev)
                .load_checkpoint(&env_path)
                .map_err(|e| WorkspaceError::Store(format!("load audio_env_encoder: {e}")))?;
            return Ok((Self::EnvHtsAt(Box::new(env_enc)), env_path));
        }
        Err(WorkspaceError::Store(format!(
            "missing audio encoder checkpoint in '{}' (expected '{}' or '{}')",
            ckpt_dir.display(),
            speech_path.display(),
            env_path.display()
        )))
    }

    /// Loads `EnvironmentalAudioEncoder` (`HTS-AT-Tiny`, `audio_env_encoder_{dim}d.bpk`) first,
    /// falling back to speech `NeuralAudioEncoder` (`audio_encoder_{dim}d.bpk`) if absent.
    pub fn load_env_preferred(
        ckpt_dir: &std::path::Path,
        dim: usize,
        infer_dev: &Device,
    ) -> Result<(Self, std::path::PathBuf), WorkspaceError> {
        let env_path = ckpt_dir.join(format!(
            "{}_{dim}d.bpk",
            crate::audio_dual_stream::AUDIO_ENV_CKPT_BASENAME
        ));
        if env_path.is_file() {
            let env_enc = crate::audio_dual_stream::EnvironmentalAudioEncoder::new(dim, infer_dev)
                .load_checkpoint(&env_path)
                .map_err(|e| WorkspaceError::Store(format!("load audio_env_encoder: {e}")))?;
            return Ok((Self::EnvHtsAt(Box::new(env_enc)), env_path));
        }
        let speech_path = ckpt_dir.join(format!("audio_encoder_{dim}d.bpk"));
        if speech_path.is_file() {
            let speech_enc = NeuralAudioEncoder::new(dim, infer_dev)
                .load_checkpoint(&speech_path)
                .map_err(|e| WorkspaceError::Store(format!("load audio_encoder: {e}")))?;
            return Ok((Self::SpeechBcResNet(Box::new(speech_enc)), speech_path));
        }
        Err(WorkspaceError::Store(format!(
            "missing audio encoder checkpoint in '{}' (expected '{}' or '{}')",
            ckpt_dir.display(),
            env_path.display(),
            speech_path.display()
        )))
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::EnvHtsAt(_) => "env_hts_at",
            Self::SpeechBcResNet(_) => "speech_bcresnet",
        }
    }

    pub fn is_env_htsat(&self) -> bool {
        matches!(self, Self::EnvHtsAt(_))
    }

    pub fn encode_mel_batch(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        infer_dev: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        match self {
            Self::EnvHtsAt(enc) => enc.encode_mel_batch(flat_mel, batch_n, infer_dev),
            Self::SpeechBcResNet(enc) => enc.encode_mel_batch(flat_mel, batch_n, infer_dev),
        }
    }
}

type Device = burn::prelude::Device;

const IMG_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
const IMG_STD: [f32; 3] = [0.268, 0.261, 0.276];
const AUDIO_ENC_STRIDE: usize = 40 * 64;
const GOLDEN_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Configuration for [`MultimodalSelfMonitor`] (`M113`, `R-241`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MultimodalMonitorConfig {
    /// Minimum `cos(VisionEncoder(render(z)), z)` required to emit a visual imagination frame.
    pub min_visual_cycle_cosine: f32,
    /// Minimum `cos(AudioEncoder(render(z)), z)` required to emit an audio imagination clip.
    pub min_audio_cycle_cosine: f32,
    /// Optional fast-accept threshold for visual frames: if candidate 0 clears this, skip retry.
    pub fast_accept_visual_cosine: Option<f32>,
    /// Optional fast-accept threshold for audio clips: if candidate 0 clears this, skip retry.
    pub fast_accept_audio_cosine: Option<f32>,
    /// Maximum number of candidate samples evaluated per render (`K=2` default).
    pub max_candidates: usize,
    /// Minimum pixel standard deviation for a non-flat/non-blank visual frame in `[0, 1]`.
    pub min_visual_std: f32,
    /// Minimum RMS amplitude for a non-silent audio waveform.
    pub min_audio_rms: f32,
    /// Maximum absolute peak amplitude for a non-exploded audio waveform.
    pub max_audio_peak: f32,
}

impl Default for MultimodalMonitorConfig {
    fn default() -> Self {
        Self {
            min_visual_cycle_cosine: 0.55,
            min_audio_cycle_cosine: 0.70,
            fast_accept_visual_cosine: Some(0.70),
            fast_accept_audio_cosine: Some(0.80),
            max_candidates: 2,
            min_visual_std: 0.01,
            min_audio_rms: 1e-4,
            max_audio_peak: 100.0,
        }
    }
}

/// Per-candidate score produced by [`MultimodalSelfMonitor`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultimodalCandidateScore {
    pub index: usize,
    pub seed: u64,
    pub cycle_cosine: f32,
    pub signal_quality_ok: bool,
    pub rejected_reason: Option<String>,
}

/// Decision returned by [`MultimodalSelfMonitor`].
#[derive(Debug, Clone)]
pub struct MultimodalMonitorDecision<T> {
    pub winner: Option<(T, MultimodalCandidateScore)>,
    pub scores: Vec<MultimodalCandidateScore>,
    pub candidates_evaluated: usize,
    pub rejected: bool,
    pub elapsed_ms: f64,
}

/// Visual/audio twin of `LeveltSelfMonitor` (`M113`, `R-241`).
///
/// Checks signal health + frozen-encoder cycle consistency `cos(Enc(render(z)), z)` across
/// up to `K` deterministic seeds, optionally short-circuiting when candidate 0 clears the
/// fast-accept threshold.
#[derive(Debug, Clone, Default)]
pub struct MultimodalSelfMonitor {
    pub config: MultimodalMonitorConfig,
}

impl MultimodalSelfMonitor {
    pub fn new(config: MultimodalMonitorConfig) -> Self {
        Self { config }
    }

    /// Checks that a `[0, 1]` CHW visual frame is finite, bounded, and non-flat.
    pub fn check_visual_frame_health(&self, chw_01: &[f32]) -> Result<(), &'static str> {
        if chw_01.is_empty() {
            return Err("empty_frame");
        }
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &v in chw_01 {
            if !v.is_finite() {
                return Err("non_finite");
            }
            if !(-0.25..=1.25).contains(&v) {
                return Err("out_of_range_frame");
            }
            let dv = v as f64;
            sum += dv;
            sum_sq += dv * dv;
        }
        let n = chw_01.len() as f64;
        let mean = sum / n;
        let var = (sum_sq / n - mean * mean).max(0.0);
        if (var.sqrt() as f32) < self.config.min_visual_std {
            return Err("blank_or_flat_frame");
        }
        Ok(())
    }

    /// Checks that a mono PCM audio clip is finite, non-silent, and non-exploded.
    pub fn check_audio_clip_health(&self, pcm: &[f32]) -> Result<(), &'static str> {
        if pcm.is_empty() {
            return Err("empty_audio");
        }
        let mut sum_sq = 0.0_f64;
        let mut max_abs = 0.0_f32;
        for &v in pcm {
            if !v.is_finite() {
                return Err("non_finite");
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
            let dv = v as f64;
            sum_sq += dv * dv;
        }
        if max_abs > self.config.max_audio_peak {
            return Err("exploded_audio");
        }
        let rms = (sum_sq / (pcm.len() as f64)).sqrt() as f32;
        if rms < self.config.min_audio_rms {
            return Err("silent_audio");
        }
        Ok(())
    }

    /// Generic best-of-`K` evaluator with optional fast-accept early exit.
    pub fn evaluate_candidates<T, H, R, E>(
        &self,
        base_seed: u64,
        min_cycle: f32,
        fast_accept: Option<f32>,
        mut health_fn: H,
        mut render_fn: R,
        mut score_fn: E,
    ) -> MultimodalMonitorDecision<T>
    where
        H: FnMut(&T) -> Result<(), &'static str>,
        R: FnMut(u64) -> Option<T>,
        E: FnMut(&T) -> Option<f32>,
    {
        let t0 = Instant::now();
        let max_k = self.config.max_candidates.max(1);
        let mut scores = Vec::with_capacity(max_k);
        let mut best: Option<(T, MultimodalCandidateScore)> = None;

        for k in 0..max_k {
            let seed = base_seed.wrapping_add((k as u64).wrapping_mul(GOLDEN_SEED_STEP));
            let Some(item) = render_fn(seed) else {
                scores.push(MultimodalCandidateScore {
                    index: k,
                    seed,
                    cycle_cosine: -1.0,
                    signal_quality_ok: false,
                    rejected_reason: Some("render_failed".to_string()),
                });
                continue;
            };
            if let Err(reason) = health_fn(&item) {
                scores.push(MultimodalCandidateScore {
                    index: k,
                    seed,
                    cycle_cosine: -1.0,
                    signal_quality_ok: false,
                    rejected_reason: Some(reason.to_string()),
                });
                continue;
            }
            let Some(raw_cos) = score_fn(&item) else {
                scores.push(MultimodalCandidateScore {
                    index: k,
                    seed,
                    cycle_cosine: -1.0,
                    signal_quality_ok: false,
                    rejected_reason: Some("score_failed".to_string()),
                });
                continue;
            };
            if !raw_cos.is_finite() {
                scores.push(MultimodalCandidateScore {
                    index: k,
                    seed,
                    cycle_cosine: -1.0,
                    signal_quality_ok: false,
                    rejected_reason: Some("non_finite_cosine".to_string()),
                });
                continue;
            }
            let cand_score = MultimodalCandidateScore {
                index: k,
                seed,
                cycle_cosine: raw_cos,
                signal_quality_ok: true,
                rejected_reason: None,
            };
            let is_better = best
                .as_ref()
                .is_none_or(|(_, b)| cand_score.cycle_cosine > b.cycle_cosine);
            scores.push(cand_score.clone());
            if is_better {
                best = Some((item, cand_score));
            }
            if fast_accept.is_some_and(|fa| raw_cos >= fa) {
                break;
            }
        }

        let candidates_evaluated = scores.len();
        let (winner, rejected) = match best {
            Some((item, mut sc)) if sc.cycle_cosine >= min_cycle => {
                sc.rejected_reason = None;
                (Some((item, sc)), false)
            }
            Some((_, mut sc)) => {
                sc.rejected_reason = Some("low_cycle_cosine".to_string());
                if let Some(entry) = scores.get_mut(sc.index) {
                    entry.rejected_reason = Some("low_cycle_cosine".to_string());
                }
                (None, true)
            }
            None => (None, true),
        };

        MultimodalMonitorDecision {
            winner,
            scores,
            candidates_evaluated,
            rejected,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Re-encodes a `[0, 1]` CHW visual frame through either `VisionDualTowerEncoder` or legacy
    /// `NeuralVisionEncoder`.
    pub fn encode_visual_chw_01_any(
        vis_enc: &VisualMonitorEncoder,
        chw_01: &[f32],
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let expected = 3 * area;
        if chw_01.len() != expected {
            return Err(WorkspaceError::Store(format!(
                "visual monitor expected {expected} floats, got {}",
                chw_01.len()
            )));
        }
        let infer_dev = device.clone().without_autodiff();
        match vis_enc {
            VisualMonitorEncoder::DualTower(dual) => {
                let mut norm = vec![0.0_f32; expected];
                for c in 0..3 {
                    let base = c * area;
                    for p in 0..area {
                        norm[base + p] = (chw_01[base + p] - IMG_MEAN[c]) / IMG_STD[c];
                    }
                }
                let z_vec = dual.forward_chw_valid(&norm, 1, &infer_dev)?;
                Ok(l2_normalize(&z_vec))
            }
            VisualMonitorEncoder::Legacy(legacy) => {
                Self::encode_visual_chw_01(legacy, chw_01, &infer_dev)
            }
        }
    }

    /// Re-encodes a `[0, 1]` CHW visual frame through the frozen `NeuralVisionEncoder`.
    pub fn encode_visual_chw_01(
        vis_enc: &NeuralVisionEncoder,
        chw_01: &[f32],
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let expected = 3 * area;
        if chw_01.len() != expected {
            return Err(WorkspaceError::Store(format!(
                "visual monitor expected {expected} floats, got {}",
                chw_01.len()
            )));
        }
        let infer_dev = device.clone().without_autodiff();
        let mut norm = vec![0.0_f32; expected];
        for c in 0..3 {
            let base = c * area;
            for p in 0..area {
                norm[base + p] = (chw_01[base + p] - IMG_MEAN[c]) / IMG_STD[c];
            }
        }
        let x = Tensor::<4>::from_data(
            TensorData::new(norm, [1, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
            &infer_dev,
        );
        let z_t = vis_enc.forward(x);
        let z_vec = z_t
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(format!("monitor vision readback: {e}")))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("monitor vision vec: {e}")))?;
        Ok(l2_normalize(&z_vec))
    }

    /// Re-encodes a `16 kHz` mono PCM audio clip through the frozen `NeuralAudioEncoder`.
    pub fn encode_audio_pcm_16k(
        audio_enc: &AudioMonitorEncoder,
        pcm: &[f32],
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if pcm.is_empty() {
            return Err(WorkspaceError::Store(
                "audio monitor received empty PCM clip".to_string(),
            ));
        }
        let infer_dev = device.clone().without_autodiff();
        let mel = waveform_to_log_mel_40x64(pcm, AUDIO_TARGET_SR);
        if mel.len() != AUDIO_ENC_STRIDE {
            return Err(WorkspaceError::Store(format!(
                "audio monitor expected {AUDIO_ENC_STRIDE} mel values, got {}",
                mel.len()
            )));
        }
        let emb = audio_enc
            .encode_mel_batch(&mel, 1, &infer_dev)
            .map_err(|e| WorkspaceError::Store(format!("monitor audio encode: {e}")))?;
        Ok(l2_normalize(&emb))
    }

    /// Monitors visual imagination rendering using either `VisionDualTowerEncoder` (preferred) or
    /// legacy `NeuralVisionEncoder`.
    pub fn monitor_visual_any<F>(
        &self,
        target_z: &[f32],
        base_seed: u64,
        vis_enc: &VisualMonitorEncoder,
        device: &Device,
        mut render_fn: F,
    ) -> MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>
    where
        F: FnMut(u64) -> Option<Vec<f32>>,
    {
        let target_norm = l2_normalize(target_z);
        self.evaluate_candidates(
            base_seed,
            self.config.min_visual_cycle_cosine,
            self.config.fast_accept_visual_cosine,
            |pair: &(Vec<f32>, Vec<f32>)| self.check_visual_frame_health(&pair.0),
            |seed| {
                let chw = render_fn(seed)?;
                if self.check_visual_frame_health(&chw).is_err() {
                    return Some((chw, Vec::new()));
                }
                let z_re = Self::encode_visual_chw_01_any(vis_enc, &chw, device).ok()?;
                Some((chw, z_re))
            },
            |pair: &(Vec<f32>, Vec<f32>)| {
                if pair.1.len() != target_norm.len() {
                    return None;
                }
                Some(cosine_similarity(&pair.1, &target_norm))
            },
        )
    }

    /// Monitors visual imagination rendering with best-of-`K` / optional fast-accept.
    ///
    /// Winner payload is `(chw_01, z_reenc)` so callers can reuse `z_reenc` without re-encoding.
    pub fn monitor_visual<F>(
        &self,
        target_z: &[f32],
        base_seed: u64,
        vis_enc: &NeuralVisionEncoder,
        device: &Device,
        mut render_fn: F,
    ) -> MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>
    where
        F: FnMut(u64) -> Option<Vec<f32>>,
    {
        let target_norm = l2_normalize(target_z);
        self.evaluate_candidates(
            base_seed,
            self.config.min_visual_cycle_cosine,
            self.config.fast_accept_visual_cosine,
            |pair: &(Vec<f32>, Vec<f32>)| self.check_visual_frame_health(&pair.0),
            |seed| {
                let chw = render_fn(seed)?;
                if self.check_visual_frame_health(&chw).is_err() {
                    return Some((chw, Vec::new()));
                }
                let z_re = Self::encode_visual_chw_01(vis_enc, &chw, device).ok()?;
                Some((chw, z_re))
            },
            |pair: &(Vec<f32>, Vec<f32>)| {
                if pair.1.len() != target_norm.len() {
                    return None;
                }
                Some(cosine_similarity(&pair.1, &target_norm))
            },
        )
    }

    /// Monitors non-speech audio imagination rendering with best-of-`K` / optional fast-accept.
    ///
    /// Winner payload is `(pcm_16k, z_reenc)` so callers can reuse `z_reenc` without re-encoding.
    pub fn monitor_audio<F>(
        &self,
        target_z: &[f32],
        base_seed: u64,
        audio_enc: &AudioMonitorEncoder,
        device: &Device,
        mut render_fn: F,
    ) -> MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>
    where
        F: FnMut(u64) -> Option<Vec<f32>>,
    {
        let target_norm = l2_normalize(target_z);
        self.evaluate_candidates(
            base_seed,
            self.config.min_audio_cycle_cosine,
            self.config.fast_accept_audio_cosine,
            |pair: &(Vec<f32>, Vec<f32>)| self.check_audio_clip_health(&pair.0),
            |seed| {
                let pcm = render_fn(seed)?;
                if self.check_audio_clip_health(&pcm).is_err() {
                    return Some((pcm, Vec::new()));
                }
                let z_re = Self::encode_audio_pcm_16k(audio_enc, &pcm, device).ok()?;
                Some((pcm, z_re))
            },
            |pair: &(Vec<f32>, Vec<f32>)| {
                if pair.1.len() != target_norm.len() {
                    return None;
                }
                Some(cosine_similarity(&pair.1, &target_norm))
            },
        )
    }
}

/// Configuration for the selective, read-only [`MentalSketchpad`] (`M113`, `R-272`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MentalSketchConfig {
    /// Minimum uncertainty (`[0, 1]`) required to trigger a mental sketch.
    pub uncertainty_threshold: f32,
    /// Minimum number of turns between consecutive sketches (`1` => at most 1/turn).
    pub min_turn_cooldown: u64,
    /// Number of read-only associative recall hits to return.
    pub recall_top_k: usize,
    /// Weight `alpha in [0, 1]` on the re-encoded sketch embedding when fusing with `target_z`.
    pub reencode_blend_alpha: f32,
}

impl Default for MentalSketchConfig {
    fn default() -> Self {
        Self {
            uncertainty_threshold: 0.42,
            min_turn_cooldown: 1,
            recall_top_k: 4,
            reencode_blend_alpha: 0.25,
        }
    }
}

/// Sensory channel for a mental sketch (`M113`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SketchModality {
    Visual,
    Audio,
}

/// Cumulative telemetry counters for [`MentalSketchpad`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MentalSketchStats {
    pub triggered: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub skipped_uncertainty: u64,
    pub skipped_cooldown: u64,
    pub blocked_rollout: u64,
}

/// Outcome of a selective mental sketch attempt.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum MentalSketchOutcome {
    BlockedInLatentRollout,
    SkippedLowUncertainty,
    SkippedCooldown,
    RejectedGarbled {
        candidates_evaluated: usize,
        best_cycle_cosine: f32,
    },
    Recalled {
        frame: SensoryFrame,
        cycle_cosine: f32,
        candidates_evaluated: usize,
        hits: Vec<(ConceptId, String, f32)>,
    },
}

/// Cooldown-bounded, uncertainty-gated, strictly read-only mental sketchpad (`M113`, `R-272`).
///
/// Enforces:
/// 1. Hard block inside multi-step `JEPA-2` latent rollouts (`0` per-step decode overhead).
/// 2. Uncertainty gating (`uncertainty >= uncertainty_threshold`).
/// 3. Per-turn cooldown (`<= 1` sketch per turn by default).
/// 4. Strict `M67` quarantine (`frame.is_imagination == true`) and compile-time read-only
///    `memory.recall` access (`&AssociativeMemory`).
#[derive(Debug, Clone, Default)]
pub struct MentalSketchpad {
    pub config: MentalSketchConfig,
    last_sketch_turn: Option<u64>,
    last_sketch_epoch: Option<u64>,
    stats: MentalSketchStats,
}

impl MentalSketchpad {
    pub fn new(config: MentalSketchConfig) -> Self {
        Self {
            config,
            last_sketch_turn: None,
            last_sketch_epoch: None,
            stats: MentalSketchStats::default(),
        }
    }

    pub fn stats(&self) -> &MentalSketchStats {
        &self.stats
    }

    pub fn last_sketch_turn(&self) -> Option<u64> {
        self.last_sketch_turn
    }

    pub fn last_sketch_epoch(&self) -> Option<u64> {
        self.last_sketch_epoch
    }

    /// Conditionally runs a monitored mental sketch and performs a strictly **read-only**
    /// `memory.recall` lookup on the blended `(target_z, z_reenc)` query vector.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_sketch_read_only<F>(
        &mut self,
        turn_id: u64,
        epoch: u64,
        uncertainty: f32,
        in_latent_rollout: bool,
        modality: SketchModality,
        target_z: &[f32],
        memory: &AssociativeMemory,
        preferred_lang: &LanguageTag,
        render_and_score: F,
    ) -> MentalSketchOutcome
    where
        F: FnOnce() -> MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>,
    {
        if in_latent_rollout {
            self.stats.blocked_rollout = self.stats.blocked_rollout.saturating_add(1);
            return MentalSketchOutcome::BlockedInLatentRollout;
        }
        if !uncertainty.is_finite() || uncertainty < self.config.uncertainty_threshold {
            self.stats.skipped_uncertainty = self.stats.skipped_uncertainty.saturating_add(1);
            return MentalSketchOutcome::SkippedLowUncertainty;
        }
        let cooldown = self.config.min_turn_cooldown.max(1);
        if let Some(last) = self.last_sketch_turn {
            if turn_id.saturating_sub(last) < cooldown {
                self.stats.skipped_cooldown = self.stats.skipped_cooldown.saturating_add(1);
                return MentalSketchOutcome::SkippedCooldown;
            }
        }

        self.last_sketch_turn = Some(turn_id);
        self.last_sketch_epoch = Some(epoch);
        self.stats.triggered = self.stats.triggered.saturating_add(1);

        let decision = render_and_score();
        let Some(((raw, z_reenc), score)) = decision.winner else {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            let best_cycle_cosine = decision
                .scores
                .iter()
                .map(|s| s.cycle_cosine)
                .fold(-1.0_f32, f32::max);
            return MentalSketchOutcome::RejectedGarbled {
                candidates_evaluated: decision.candidates_evaluated,
                best_cycle_cosine,
            };
        };

        let alpha = self.config.reencode_blend_alpha.clamp(0.0, 1.0);
        let query = if z_reenc.len() == target_z.len() && alpha > 0.0 {
            if alpha >= 1.0 {
                l2_normalize(&z_reenc)
            } else {
                let target_n = l2_normalize(target_z);
                let re_n = l2_normalize(&z_reenc);
                let blended: Vec<f32> = target_n
                    .iter()
                    .zip(re_n.iter())
                    .map(|(&a, &b)| (1.0 - alpha) * a + alpha * b)
                    .collect();
                l2_normalize(&blended)
            }
        } else {
            l2_normalize(target_z)
        };

        let (_, hits) = memory.recall(&query, &[], preferred_lang, self.config.recall_top_k.max(1));
        let mod_id = match modality {
            SketchModality::Visual => ModalityId::vision(),
            SketchModality::Audio => ModalityId::audio(),
        };
        let frame = SensoryFrame {
            modality: mod_id,
            embedding: l2_normalize(&z_reenc),
            raw_features: Some(raw),
            text: None,
            salience: 0.5,
            source_summary: Some(format!("mental_sketch_{modality:?}_t{turn_id}_e{epoch}")),
            is_imagination: true,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        }
        .with_imagination(true);

        self.stats.accepted = self.stats.accepted.saturating_add(1);
        MentalSketchOutcome::Recalled {
            frame,
            cycle_cosine: score.cycle_cosine,
            candidates_evaluated: decision.candidates_evaluated,
            hits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn m113_multimodal_self_monitor_selects_best_of_k2_and_rejects_garbled() {
        let monitor = MultimodalSelfMonitor::new(MultimodalMonitorConfig {
            min_visual_cycle_cosine: 0.45,
            min_audio_cycle_cosine: 0.60,
            fast_accept_visual_cosine: Some(0.80),
            fast_accept_audio_cosine: Some(0.85),
            max_candidates: 2,
            min_visual_std: 0.01,
            min_audio_rms: 1e-4,
            max_audio_peak: 100.0,
        });

        // Health checks reject NaN, flat frame, silent PCM, and exploded PCM.
        assert_eq!(
            monitor.check_visual_frame_health(&[0.5; 16]),
            Err("blank_or_flat_frame")
        );
        assert_eq!(
            monitor.check_visual_frame_health(&[f32::NAN, 0.2, 0.8]),
            Err("non_finite")
        );
        assert_eq!(
            monitor.check_audio_clip_health(&[0.0; 16]),
            Err("silent_audio")
        );
        assert_eq!(
            monitor.check_audio_clip_health(&[0.1, 150.0, -0.2]),
            Err("exploded_audio")
        );
        assert_eq!(
            monitor.check_audio_clip_health(&[0.1, f32::INFINITY]),
            Err("non_finite")
        );

        // Best-of-K=2 picks candidate 1 when candidate 0 is below fast-accept.
        let mut call_idx = 0usize;
        let dec = monitor.evaluate_candidates(
            10,
            0.45,
            Some(0.80),
            |_| Ok(()),
            |seed| {
                let id = (call_idx, seed);
                call_idx += 1;
                Some(id)
            },
            |&(idx, _)| Some(if idx == 0 { 0.42 } else { 0.71 }),
        );
        assert!(!dec.rejected);
        assert_eq!(dec.candidates_evaluated, 2);
        let ((idx, _), sc) = dec.winner.expect("expected winner");
        assert_eq!(idx, 1);
        assert!((sc.cycle_cosine - 0.71).abs() < 1e-6);

        // Fast-accept stops after candidate 0 when score >= fast_accept.
        let dec_fast = monitor.evaluate_candidates(
            11,
            0.45,
            Some(0.80),
            |_| Ok(()),
            Some,
            |_| Some(0.88),
        );
        assert!(!dec_fast.rejected);
        assert_eq!(dec_fast.candidates_evaluated, 1);

        // Rejects when all candidates fall below min_cycle.
        let dec_rej = monitor.evaluate_candidates(
            12,
            0.45,
            Some(0.80),
            |_| Ok(()),
            Some,
            |_| Some(0.30),
        );
        assert!(dec_rej.rejected);
        assert!(dec_rej.winner.is_none());
        assert_eq!(dec_rej.candidates_evaluated, 2);
        assert_eq!(
            dec_rej.scores[0].rejected_reason.as_deref(),
            Some("low_cycle_cosine")
        );
    }

    #[test]
    fn m113_mental_sketchpad_enforces_uncertainty_cooldown_and_rollout_block() {
        let mem = seed_english_lexicon(64);
        let target_cid = mem.concept_order()[0];
        let target_z = mem
            .concept_embedding(target_cid)
            .expect("target embedding")
            .to_vec();
        let concepts_before = mem.concept_count();
        let synapses_before = mem.total_synapse_count();
        let episodes_before = mem.episode_count();

        let mut pad = MentalSketchpad::new(MentalSketchConfig {
            uncertainty_threshold: 0.42,
            min_turn_cooldown: 1,
            recall_top_k: 3,
            reencode_blend_alpha: 0.5,
        });
        let lang = LanguageTag::en();
        let (_, direct_hits) = mem.recall(&target_z, &[], &lang, 3);
        let expected_top = direct_hits[0].0;

        // 1. Blocked inside latent rollout (0 decode calls).
        let mut decode_calls = 0usize;
        let out_rollout = pad.maybe_sketch_read_only(
            1,
            10,
            0.90,
            true,
            SketchModality::Visual,
            &target_z,
            &mem,
            &lang,
            || {
                decode_calls += 1;
                panic!("render_and_score must never run inside latent rollout");
            },
        );
        assert!(matches!(out_rollout, MentalSketchOutcome::BlockedInLatentRollout));
        assert_eq!(decode_calls, 0);

        // 2. Skipped when uncertainty < threshold.
        let out_low = pad.maybe_sketch_read_only(
            1,
            11,
            0.20,
            false,
            SketchModality::Visual,
            &target_z,
            &mem,
            &lang,
            || {
                decode_calls += 1;
                panic!("render_and_score must not run under low uncertainty");
            },
        );
        assert!(matches!(out_low, MentalSketchOutcome::SkippedLowUncertainty));
        assert_eq!(decode_calls, 0);

        // 3. Triggered when uncertain & not in rollout -> returns quarantined frame + read-only recall hits.
        let noisy_reenc = deterministic_unit_vec(99, 64);
        let out_ok = pad.maybe_sketch_read_only(
            1,
            12,
            0.75,
            false,
            SketchModality::Visual,
            &target_z,
            &mem,
            &lang,
            || {
                decode_calls += 1;
                MultimodalMonitorDecision {
                    winner: Some((
                        (vec![0.2, 0.8, 0.4], target_z.clone()),
                        MultimodalCandidateScore {
                            index: 0,
                            seed: 12,
                            cycle_cosine: 0.86,
                            signal_quality_ok: true,
                            rejected_reason: None,
                        },
                    )),
                    scores: Vec::new(),
                    candidates_evaluated: 1,
                    rejected: false,
                    elapsed_ms: 1.0,
                }
            },
        );
        assert_eq!(decode_calls, 1);
        match out_ok {
            MentalSketchOutcome::Recalled {
                frame,
                cycle_cosine,
                hits,
                ..
            } => {
                assert!(frame.is_imagination, "sketch frame must be M67 quarantined");
                assert!((cycle_cosine - 0.86).abs() < 1e-6);
                assert!(!hits.is_empty());
                assert_eq!(hits[0].0, expected_top);
            }
            other => panic!("expected Recalled, got {other:?}"),
        }

        // 4. Cooldown blocks second sketch on same turn.
        let out_cd = pad.maybe_sketch_read_only(
            1,
            13,
            0.90,
            false,
            SketchModality::Audio,
            &noisy_reenc,
            &mem,
            &lang,
            || {
                decode_calls += 1;
                panic!("render_and_score must be blocked by same-turn cooldown");
            },
        );
        assert!(matches!(out_cd, MentalSketchOutcome::SkippedCooldown));
        assert_eq!(decode_calls, 1);

        // 5. Zero memory mutations.
        assert_eq!(mem.concept_count(), concepts_before);
        assert_eq!(mem.total_synapse_count(), synapses_before);
        assert_eq!(mem.episode_count(), episodes_before);
        assert_eq!(pad.stats().blocked_rollout, 1);
        assert_eq!(pad.stats().skipped_uncertainty, 1);
        assert_eq!(pad.stats().skipped_cooldown, 1);
        assert_eq!(pad.stats().triggered, 1);
        assert_eq!(pad.stats().accepted, 1);
    }
}
