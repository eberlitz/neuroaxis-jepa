//! Detached Plane-3 Speaker Encoder (`M79`, `AUDIO-1`), Step-0 Baseline Benchmark & Trainer.
//!
//! Design choices grounded in verified literature (`docs/REFERENCES.md`):
//! - Keeps `Core v3` (`512d`) speaker-invariant and isolates speaker identity in a detached
//!   `<= 1.5M` `192d` Plane-3 embedding (`R-225` *Echo* counterpoint; `R-160`/`R-161`/`R-226`).
//! - Compact SE-ResNet temporal backbone with dilated height-1 `Conv2d` blocks and Attentive
//!   Statistics Pooling (`~0.46M` params, `3.2×` under the `1.5M` budget).
//! - Training-only Additive Angular Margin Softmax (`AAM-Softmax` / ArcFace, `R-162`) head.
//! - Step-0 benchmark compares 3 zero-training baselines (`log_mel_stats`, frozen `BcResNet`,
//!   frozen `StreamingSpeechEncoder`) on strictly speaker-disjoint Speech Commands v2 pairs,
//!   plus synthetic online diarization purity (`SpeakerMemory`, `R-227`) and `AS-norm` (`R-228`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{
    GroupNorm, GroupNormConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, TensorData, activation};
use neuroaxis_core::{cosine_similarity, l2_normalize, stable_hash};
use neuroaxis_grounding::{
    VocoderOptimizerKind, load_module_checkpoint_cast, save_module_checkpoint_fp32,
};
use neuroaxis_memory::{
    SPEAKER_EMBED_DIM, SpeakerMatchResult, SpeakerMemory, SpeakerMemoryConfig, compute_eer,
};
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::neural_encoders::{
    AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES, NeuralPerceptualEncoders, waveform_to_log_mel_40x64,
};
use crate::perceptual::read_wav_mono;

/// Default relative path for the detached Plane-3 speaker encoder checkpoint.
pub const SPEAKER_ENCODER_CHECKPOINT_REL: &str = "data/checkpoints/speaker_encoder_192d.bpk";

/// Hard upper bound on trainable inference parameters (`M79` scope).
pub const MAX_SPEAKER_ENCODER_PARAMS: usize = 1_500_000;

/// Architecture config for [`SpeakerEncoder`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerEncoderConfig {
    pub embed_dim: usize,
    pub channels: usize,
    pub bottleneck: usize,
    pub mel_bands: usize,
    pub time_frames: usize,
}

impl Default for SpeakerEncoderConfig {
    fn default() -> Self {
        Self {
            embed_dim: SPEAKER_EMBED_DIM,
            channels: 192,
            bottleneck: 96,
            mel_bands: AUDIO_MEL_BANDS,
            time_frames: AUDIO_TIME_FRAMES,
        }
    }
}

/// Squeeze-Excitation dilated temporal residual block (implemented with height-1 `Conv2d`
/// for portable Vulkan/ROCm/CPU `burn` execution).
#[derive(Module, Debug)]
struct SpeakerSeResBlock {
    pw1: Conv2d,
    norm1: GroupNorm,
    conv_t: Conv2d,
    norm2: GroupNorm,
    pw2: Conv2d,
    norm3: GroupNorm,
    se1: Linear,
    se2: Linear,
}

impl SpeakerSeResBlock {
    fn new(channels: usize, bottleneck: usize, dilation: usize, device: &Device) -> Self {
        let se_hidden = (channels / 6).max(16);
        Self {
            pw1: Conv2dConfig::new([channels, bottleneck], [1, 1]).init(device),
            norm1: GroupNormConfig::new(8, bottleneck).init(device),
            conv_t: Conv2dConfig::new([bottleneck, bottleneck], [1, 3])
                .with_padding(PaddingConfig2d::Explicit(0, dilation, 0, dilation))
                .with_dilation([1, dilation])
                .init(device),
            norm2: GroupNormConfig::new(8, bottleneck).init(device),
            pw2: Conv2dConfig::new([bottleneck, channels], [1, 1]).init(device),
            norm3: GroupNormConfig::new(8, channels).init(device),
            se1: LinearConfig::new(channels, se_hidden).init(device),
            se2: LinearConfig::new(se_hidden, channels).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, _, _] = x.dims();
        let h = activation::silu(self.norm1.forward(self.pw1.forward(x.clone())));
        let h = activation::silu(self.norm2.forward(self.conv_t.forward(h)));
        let h = self.norm3.forward(self.pw2.forward(h));
        let pooled = h.clone().mean_dim(3).reshape([b, c]);
        let gate = activation::sigmoid(self.se2.forward(activation::silu(self.se1.forward(pooled))))
            .reshape([b, c, 1, 1]);
        // True identity residual skip (no post-add SiLU) so signed features span the full hypersphere.
        x + h * gate
    }
}

/// Detached `<= 1.5M` Plane-3 Speaker Encoder (`40×64` log-mel → L2-normalized `192d`).
#[derive(Module, Debug)]
pub struct SpeakerEncoder {
    stem1: Conv2d,
    stem1_gn: GroupNorm,
    stem2: Conv2d,
    stem2_gn: GroupNorm,
    in_proj: Linear,
    in_norm: LayerNorm,
    block1: SpeakerSeResBlock,
    block2: SpeakerSeResBlock,
    block3: SpeakerSeResBlock,
    attn1: Linear,
    attn2: Linear,
    emb_proj: Linear,
    embed_dim: usize,
    channels: usize,
}

impl SpeakerEncoder {
    pub fn new(cfg: &SpeakerEncoderConfig, device: &Device) -> Self {
        let freq_out = cfg.mel_bands / 4; // 40 -> 20 -> 10
        Self {
            stem1: Conv2dConfig::new([1, 32], [3, 3])
                .with_stride([2, 1])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem1_gn: GroupNormConfig::new(8, 32).init(device),
            stem2: Conv2dConfig::new([32, 64], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            stem2_gn: GroupNormConfig::new(8, 64).init(device),
            in_proj: LinearConfig::new(64 * freq_out, cfg.channels).init(device),
            in_norm: LayerNormConfig::new(cfg.channels).init(device),
            block1: SpeakerSeResBlock::new(cfg.channels, cfg.bottleneck, 1, device),
            block2: SpeakerSeResBlock::new(cfg.channels, cfg.bottleneck, 2, device),
            block3: SpeakerSeResBlock::new(cfg.channels, cfg.bottleneck, 3, device),
            attn1: LinearConfig::new(cfg.channels, 64).init(device),
            attn2: LinearConfig::new(64, 1).init(device),
            emb_proj: LinearConfig::new(cfg.channels * 2, cfg.embed_dim).init(device),
            embed_dim: cfg.embed_dim,
            channels: cfg.channels,
        }
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Forward pass: `mel [B, 1, 40, 64]` → L2-normalized speaker embedding `[B, 192]`.
    pub fn forward_mel(&self, mel: Tensor<4>) -> Tensor<2> {
        let x = activation::silu(self.stem1_gn.forward(self.stem1.forward(mel)));
        let x = activation::silu(self.stem2_gn.forward(self.stem2.forward(x)));
        let [b, c, f, t_sub] = x.dims();
        // [B, C, F, T'] -> [B, T', C*F]
        let x = x.reshape([b, c * f, t_sub]).swap_dims(1, 2);
        let h = activation::silu(self.in_norm.forward(self.in_proj.forward(x)));
        // [B, T', channels] -> [B, channels, 1, T']
        let feat = h.swap_dims(1, 2).reshape([b, self.channels, 1, t_sub]);
        // ECAPA-style Multi-scale Feature Aggregation (MFA, R-160).
        let f1 = self.block1.forward(feat);
        let f2 = self.block2.forward(f1.clone());
        let f3 = self.block3.forward(f2.clone());
        let mfa = f1 + f2 + f3;
        // Back to [B, T', channels] for Attentive Statistics Pooling (R-160).
        let seq = mfa.reshape([b, self.channels, t_sub]).swap_dims(1, 2);
        let att_h = activation::tanh(self.attn1.forward(seq.clone()));
        let w = activation::softmax(self.attn2.forward(att_h), 1); // [B, T', 1]
        let mean = (seq.clone() * w.clone()).sum_dim(1).reshape([b, self.channels]);
        let centered = seq - mean.clone().reshape([b, 1, self.channels]);
        let var = (centered.clone() * centered * w)
            .sum_dim(1)
            .reshape([b, self.channels]);
        let std = var.clamp_min(1.0e-5).sqrt();
        let stats = Tensor::cat(vec![mean, std], 1); // [B, 2*channels]
        let raw_emb = self.emb_proj.forward(stats);
        l2_normalize_rows(raw_emb, self.embed_dim)
    }

    pub fn encode_mel_batch(
        &self,
        mels: &[Vec<f32>],
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, WorkspaceError> {
        if mels.is_empty() {
            return Ok(Vec::new());
        }
        let infer_dev = device.clone().without_autodiff();
        let frame_len = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        let b = mels.len();
        let mut flat = Vec::with_capacity(b * frame_len);
        for m in mels {
            if m.len() != frame_len {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "expected mel len {frame_len}, got {}",
                    m.len()
                )));
            }
            flat.extend_from_slice(m);
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(flat, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
            &infer_dev,
        );
        let emb = self.forward_mel(t);
        let data = emb
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        Ok(data
            .chunks_exact(self.embed_dim)
            .map(l2_normalize)
            .collect())
    }

    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let mel = waveform_to_log_mel_40x64(samples, sample_rate);
        let mut out = self.encode_mel_batch(&[mel], device)?;
        Ok(out.pop().unwrap_or_default())
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Training-only Additive Angular Margin Softmax (`AAM-Softmax` / ArcFace, `R-162`) wrapper.
#[derive(Module, Debug)]
struct SpeakerTrainModel {
    encoder: SpeakerEncoder,
    cls_weight: burn::module::Param<Tensor<2>>,
}

impl SpeakerTrainModel {
    fn new(
        enc_cfg: &SpeakerEncoderConfig,
        num_speakers: usize,
        device: &Device,
    ) -> Self {
        let encoder = SpeakerEncoder::new(enc_cfg, device);
        let init = burn::nn::Initializer::XavierUniform { gain: 1.0 }.init_with(
            [num_speakers, enc_cfg.embed_dim],
            Some(enc_cfg.embed_dim),
            Some(num_speakers),
            device,
        );
        Self {
            encoder,
            cls_weight: init,
        }
    }

    /// Computes exact `AAM-Softmax` cross-entropy loss (`s = 30.0`, `m = 0.25`, `R-162`).
    fn aam_softmax_loss(
        &self,
        mel: Tensor<4>,
        targets: &[usize],
        scale: f32,
        margin: f32,
    ) -> Tensor<1> {
        let device = mel.device();
        let emb = self.encoder.forward_mel(mel); // [B, D] unit-norm
        let w_norm = l2_normalize_rows(self.cls_weight.val(), self.encoder.embed_dim); // [C, D]
        let cos_theta = emb.matmul(w_norm.transpose()); // [B, C]
        let [b, num_c] = cos_theta.dims();

        let mut oh = vec![0.0f32; b * num_c];
        for (i, &t) in targets.iter().enumerate() {
            if t < num_c {
                oh[i * num_c + t] = 1.0;
            }
        }
        let one_hot = Tensor::<2>::from_data(TensorData::new(oh, [b, num_c]), &device);

        // Exact additive angular margin: cos(theta + m) = cos*cos_m - sin*sin_m.
        let cos_m = margin.cos();
        let sin_m = margin.sin();
        let sin_theta = (Tensor::<2>::ones_like(&cos_theta) - cos_theta.clone() * cos_theta.clone())
            .clamp(1.0e-7, 1.0)
            .sqrt();
        let phi = cos_theta.clone() * cos_m - sin_theta * sin_m;
        // Monotonic fallback when cos(theta) <= cos(pi - m).
        let th = (std::f32::consts::PI - margin).cos();
        let mm = (std::f32::consts::PI - margin).sin() * margin;
        let phi_safe = cos_theta.clone().mask_where(
            cos_theta.clone().greater_elem(th),
            phi,
        );
        let fallback = cos_theta.clone() - mm;
        let target_logits = phi_safe.clone().mask_where(
            cos_theta.clone().lower_equal_elem(th),
            fallback,
        );
        let logits = (cos_theta * (Tensor::<2>::ones_like(&one_hot) - one_hot.clone())
            + target_logits * one_hot.clone())
            * scale;

        // Numerically stable cross-entropy via log-softmax.
        let log_probs = activation::log_softmax(logits, 1);
        let loss_scalar = -(log_probs * one_hot).sum() / (b as f32);
        loss_scalar.reshape([1])
    }
}

/// Speaker-disjoint clip entry parsed from Speech Commands v2 (`<speaker_hash>_nohash_<id>.wav`).
#[derive(Debug, Clone)]
pub struct SpeakerClip {
    pub speaker_id: String,
    pub path: PathBuf,
    pub mel_40x64: Vec<f32>,
    pub duration_secs: f32,
}

/// Scans a Speech Commands v2 root directory (`data/train/speech_commands_v2` or
/// `data/eval/speech_commands_v2`) into `speaker_id -> Vec<(path, rel)>`.
pub fn scan_speech_commands_by_speaker(sc_dir: &Path) -> Result<HashMap<String, Vec<PathBuf>>, WorkspaceError> {
    if !sc_dir.is_dir() {
        return Err(WorkspaceError::Store(format!(
            "missing Speech Commands v2 directory '{}'",
            sc_dir.display()
        )));
    }
    let mut by_spk: HashMap<String, Vec<PathBuf>> = HashMap::new();
    let entries = fs::read_dir(sc_dir).map_err(|e| {
        WorkspaceError::Store(format!("failed reading '{}': {e}", sc_dir.display()))
    })?;
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('_') || name.starts_with('.') {
            continue;
        }
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        for f in files.flatten() {
            let p = f.path();
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !fname.ends_with(".wav") || fname.starts_with("._") || !fname.contains("_nohash_") {
                continue;
            }
            if let Some(spk) = fname.split("_nohash_").next() {
                if !spk.is_empty() {
                    by_spk.entry(spk.to_string()).or_default().push(p);
                }
            }
        }
    }
    for paths in by_spk.values_mut() {
        paths.sort();
    }
    Ok(by_spk)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn decode_speaker_clips(jobs: Vec<(String, PathBuf)>) -> Vec<SpeakerClip> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let workers = 4usize.min(jobs.len()).max(1);
    let chunk_sz = jobs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in jobs.chunks(chunk_sz) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (spk, path) in chunk {
                    if let Ok((pcm, sr)) = read_wav_mono(path) {
                        if !pcm.is_empty() && sr >= 8_000 {
                            let mel = waveform_to_log_mel_40x64(&pcm, sr);
                            let dur = pcm.len() as f32 / sr as f32;
                            local.push(SpeakerClip {
                                speaker_id: spk.clone(),
                                path: path.clone(),
                                mel_40x64: mel,
                                duration_secs: dur,
                            });
                        }
                    }
                }
                local
            }));
        }
        let mut out = Vec::with_capacity(jobs.len());
        for h in handles {
            if let Ok(v) = h.join() {
                out.extend(v);
            }
        }
        out
    })
}

/// Pure-CPU zero-training baseline: per-mel-band mean + std (`80d`, L2-normalized).
pub fn log_mel_stats_embedding(mel_40x64: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; AUDIO_MEL_BANDS * 2];
    for b in 0..AUDIO_MEL_BANDS {
        let row = &mel_40x64[b * AUDIO_TIME_FRAMES..(b + 1) * AUDIO_TIME_FRAMES];
        let mean = row.iter().sum::<f32>() / (AUDIO_TIME_FRAMES as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>()
            / (AUDIO_TIME_FRAMES as f32);
        out[b * 2] = mean;
        out[b * 2 + 1] = var.sqrt();
    }
    l2_normalize(&out)
}

/// Metrics for a single embedding extractor evaluated on speaker-disjoint pairs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerExtractorMetrics {
    pub name: String,
    pub dim: usize,
    pub eer: f32,
    pub eer_threshold: f32,
    pub as_norm_eer: Option<f32>,
    pub closed_set_top1: f32,
    pub closed_set_speakers: usize,
    pub diarization_purity: f32,
    pub elapsed_secs: f32,
}

/// Full report emitted by [`run_speaker_bench`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerBenchReport {
    pub train_speakers: usize,
    pub eval_speakers: usize,
    pub speaker_overlap: usize,
    pub eval_pairs_same: usize,
    pub eval_pairs_diff: usize,
    pub results: Vec<SpeakerExtractorMetrics>,
}

/// Evaluates embeddings on exact speaker-disjoint verification EER, closed-set top-1
/// identification (`<= 50` speakers, 3 enrollment clips each), and synthetic online
/// diarization purity (`SpeakerMemory`).
fn eval_embeddings_metrics(
    name: &str,
    embs_by_spk: &HashMap<String, Vec<Vec<f32>>>,
    cohort: Option<&[Vec<f32>]>,
    seed: u64,
    elapsed_secs: f32,
) -> SpeakerExtractorMetrics {
    let mut spks: Vec<&String> = embs_by_spk
        .iter()
        .filter(|(_, v)| v.len() >= 4)
        .map(|(k, _)| k)
        .collect();
    spks.sort();
    let dim = spks
        .first()
        .and_then(|s| embs_by_spk.get(*s))
        .and_then(|v| v.first())
        .map(Vec::len)
        .unwrap_or(0);

    let mut same_scores = Vec::new();
    let mut diff_scores = Vec::new();
    let mut rng = seed ^ 0x79_A1_B2_C3;

    // Pairwise speaker-disjoint verification trials.
    for spk in &spks {
        let v = &embs_by_spk[*spk];
        let n = v.len().min(6);
        for i in 0..n {
            for j in (i + 1)..n {
                same_scores.push(cosine_similarity(&v[i], &v[j]));
            }
        }
    }
    let target_diff = same_scores.len().max(200);
    if spks.len() >= 2 {
        for _ in 0..target_diff {
            let i = (splitmix64_next(&mut rng) as usize) % spks.len();
            let mut j = (splitmix64_next(&mut rng) as usize) % (spks.len() - 1);
            if j >= i {
                j += 1;
            }
            let va = &embs_by_spk[spks[i]];
            let vb = &embs_by_spk[spks[j]];
            let a = &va[(splitmix64_next(&mut rng) as usize) % va.len()];
            let b = &vb[(splitmix64_next(&mut rng) as usize) % vb.len()];
            diff_scores.push(cosine_similarity(a, b));
        }
    }
    let (eer, eer_threshold) = compute_eer(&same_scores, &diff_scores);

    // Optional AS-norm EER (R-228) using a disjoint train-split cohort.
    let as_norm_eer = cohort.filter(|c| c.len() >= 8).map(|c| {
        let mut sm = SpeakerMemory::new(SpeakerMemoryConfig {
            embed_dim: dim,
            match_threshold: 0.0,
            ..Default::default()
        });
        sm.set_cohort(c.to_vec());
        let mut s_as = Vec::with_capacity(same_scores.len());
        let mut d_as = Vec::with_capacity(target_diff);
        for spk in &spks {
            let v = &embs_by_spk[*spk];
            let n = v.len().min(6);
            for i in 0..n {
                for j in (i + 1)..n {
                    s_as.push(sm.score_pair(&v[i], &v[j]).0);
                }
            }
        }
        let mut rng2 = seed ^ 0x79_A1_B2_C3;
        if spks.len() >= 2 {
            for _ in 0..target_diff {
                let i = (splitmix64_next(&mut rng2) as usize) % spks.len();
                let mut j = (splitmix64_next(&mut rng2) as usize) % (spks.len() - 1);
                if j >= i {
                    j += 1;
                }
                let va = &embs_by_spk[spks[i]];
                let vb = &embs_by_spk[spks[j]];
                let a = &va[(splitmix64_next(&mut rng2) as usize) % va.len()];
                let b = &vb[(splitmix64_next(&mut rng2) as usize) % vb.len()];
                d_as.push(sm.score_pair(a, b).0);
            }
        }
        compute_eer(&s_as, &d_as).0
    });

    // Closed-set top-1 identification (up to 50 held-out speakers, 3 enrollment clips each).
    let enrolled_spks: Vec<&String> = spks.iter().copied().take(50).collect();
    let mut prototypes: Vec<Vec<f32>> = Vec::with_capacity(enrolled_spks.len());
    for spk in &enrolled_spks {
        let v = &embs_by_spk[*spk];
        let mut acc = vec![0.0f32; dim];
        for e in v.iter().take(3) {
            for (d, &s) in acc.iter_mut().zip(e.iter()) {
                *d += s;
            }
        }
        prototypes.push(l2_normalize(&acc));
    }
    let mut top1_hits = 0usize;
    let mut top1_total = 0usize;
    for (idx, spk) in enrolled_spks.iter().enumerate() {
        for probe in embs_by_spk[*spk].iter().skip(3) {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (p_idx, proto) in prototypes.iter().enumerate() {
                let sc = cosine_similarity(probe, proto);
                if sc > best.1 {
                    best = (p_idx, sc);
                }
            }
            if best.0 == idx {
                top1_hits += 1;
            }
            top1_total += 1;
        }
    }
    let closed_set_top1 = if top1_total > 0 {
        top1_hits as f32 / top1_total as f32
    } else {
        0.0
    };

    // Online diarization purity on 20 synthetic 4-speaker × 5-utterance streams.
    let mut purity_sum = 0.0f32;
    let mut purity_streams = 0usize;
    let eligible: Vec<&String> = spks
        .iter()
        .copied()
        .filter(|s| embs_by_spk[*s].len() >= 5)
        .collect();
    if eligible.len() >= 4 {
        for st in 0..20usize {
            let mut picked = Vec::with_capacity(4);
            for k in 0..4 {
                picked.push(eligible[(st * 4 + k) % eligible.len()]);
            }
            let mut sm = SpeakerMemory::new(SpeakerMemoryConfig {
                embed_dim: dim,
                match_threshold: eer_threshold,
                min_voiced_secs_for_mint: 0.5,
                ..Default::default()
            });
            let mut next_cid = 1u32;
            let mut cluster_counts: HashMap<u32, HashMap<usize, usize>> = HashMap::new();
            let mut total_utt = 0usize;
            #[allow(clippy::needless_range_loop)]
            for u in 0..5usize {
                for (true_idx, spk) in picked.iter().enumerate() {
                    let emb = &embs_by_spk[*spk][u];
                    let res = sm.identify_or_mint_with(emb, 1.0, (u * 4 + true_idx) as u64, false, || {
                        let id = neuroaxis_core::ConceptId(next_cid);
                        next_cid += 1;
                        id
                    });
                    let assigned = match res {
                        SpeakerMatchResult::Matched { concept_id, .. }
                        | SpeakerMatchResult::Minted { concept_id, .. } => concept_id.0,
                        _ => 0,
                    };
                    *cluster_counts
                        .entry(assigned)
                        .or_default()
                        .entry(true_idx)
                        .or_insert(0) += 1;
                    total_utt += 1;
                }
            }
            let correct: usize = cluster_counts
                .values()
                .map(|m| m.values().copied().max().unwrap_or(0))
                .sum();
            purity_sum += correct as f32 / total_utt.max(1) as f32;
            purity_streams += 1;
        }
    }
    let diarization_purity = if purity_streams > 0 {
        purity_sum / purity_streams as f32
    } else {
        0.0
    };

    SpeakerExtractorMetrics {
        name: name.to_string(),
        dim,
        eer,
        eer_threshold,
        as_norm_eer,
        closed_set_top1,
        closed_set_speakers: enrolled_spks.len(),
        diarization_purity,
        elapsed_secs,
    }
}

/// Runs the Step-0 baseline & evaluation harness (`bench speaker [--baseline]`).
pub fn run_speaker_bench(
    train_sc_dir: &Path,
    eval_sc_dir: &Path,
    ckpt_dir: &Path,
    speaker_ckpt: Option<&Path>,
    baseline_only: bool,
    device: &Device,
) -> Result<SpeakerBenchReport, WorkspaceError> {
    let train_map = scan_speech_commands_by_speaker(train_sc_dir)?;
    let eval_map = scan_speech_commands_by_speaker(eval_sc_dir)?;
    let train_set: HashSet<&String> = train_map.keys().collect();
    let eval_set: HashSet<&String> = eval_map.keys().collect();
    let overlap = train_set.intersection(&eval_set).count();
    if overlap > 0 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "Speech Commands speaker leak detected: {overlap} overlapping speakers between train and eval!"
        )));
    }

    // Select up to 100 eval speakers with >= 6 clips each for fast, tight confidence.
    let mut eval_spks: Vec<String> = eval_map
        .iter()
        .filter(|(_, paths)| paths.len() >= 6)
        .map(|(k, _)| k.clone())
        .collect();
    eval_spks.sort();
    eval_spks.truncate(100);

    let mut eval_jobs = Vec::new();
    for spk in &eval_spks {
        for p in eval_map[spk].iter().take(6) {
            eval_jobs.push((spk.clone(), p.clone()));
        }
    }
    let eval_clips = decode_speaker_clips(eval_jobs);

    // Small disjoint train-split cohort (128 clips from 128 train speakers) for AS-norm.
    let mut cohort_jobs = Vec::new();
    let mut tr_spks: Vec<String> = train_map.keys().cloned().collect();
    tr_spks.sort();
    for spk in tr_spks.iter().take(128) {
        if let Some(p) = train_map[spk].first() {
            cohort_jobs.push((spk.clone(), p.clone()));
        }
    }
    let cohort_clips = decode_speaker_clips(cohort_jobs);

    let mut results = Vec::new();

    // Baseline 1: log_mel_stats (pure CPU).
    {
        let t0 = Instant::now();
        let mut by_spk: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        for c in &eval_clips {
            by_spk
                .entry(c.speaker_id.clone())
                .or_default()
                .push(log_mel_stats_embedding(&c.mel_40x64));
        }
        let cohort: Vec<Vec<f32>> = cohort_clips
            .iter()
            .map(|c| log_mel_stats_embedding(&c.mel_40x64))
            .collect();
        results.push(eval_embeddings_metrics(
            "log_mel_stats",
            &by_spk,
            Some(&cohort),
            42,
            t0.elapsed().as_secs_f32(),
        ));
    }

    // Baseline 2 & 3: Frozen BcResNet (512d) and StreamingSpeechEncoder (512d) if present.
    let infer_dev = device.clone().without_autodiff();
    let encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(ckpt_dir, 512, &infer_dev);
    {
        if encoders.has_audio() {
            let t0 = Instant::now();
            let mut by_spk: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
            let all_mels: Vec<Vec<f32>> = eval_clips.iter().map(|c| c.mel_40x64.clone()).collect();
            let mut all_embs = Vec::with_capacity(all_mels.len());
            for chunk in all_mels.chunks(64) {
                if let Some(embs) = encoders.encode_mels_batch(chunk)? {
                    all_embs.extend(embs);
                }
            }
            for (c, e) in eval_clips.iter().zip(all_embs) {
                by_spk.entry(c.speaker_id.clone()).or_default().push(e);
            }
            results.push(eval_embeddings_metrics(
                "bc_resnet_512d (frozen)",
                &by_spk,
                None,
                42,
                t0.elapsed().as_secs_f32(),
            ));
        }
        if let Some(streamer) = encoders.speech_streamer() {
            let t0 = Instant::now();
            let mut by_spk: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
            for c in &eval_clips {
                if let Ok((pcm, sr)) = read_wav_mono(&c.path) {
                    if let Ok((sem, _, _)) = streamer.encode_waveform(&pcm, sr, &infer_dev) {
                        by_spk.entry(c.speaker_id.clone()).or_default().push(sem);
                    }
                }
            }
            results.push(eval_embeddings_metrics(
                "speech_stream_512d (frozen)",
                &by_spk,
                None,
                42,
                t0.elapsed().as_secs_f32(),
            ));
        }
    }

    // Trained M79 SpeakerEncoder (192d) if requested / present.
    let target_ckpt = speaker_ckpt
        .map(PathBuf::from)
        .unwrap_or_else(|| ckpt_dir.join("speaker_encoder_192d.bpk"));
    if !baseline_only && target_ckpt.is_file() {
        let t0 = Instant::now();
        let enc = SpeakerEncoder::new(&SpeakerEncoderConfig::default(), &infer_dev)
            .load_checkpoint(&target_ckpt)?;
        let all_mels: Vec<Vec<f32>> = eval_clips.iter().map(|c| c.mel_40x64.clone()).collect();
        let mut all_embs = Vec::with_capacity(all_mels.len());
        for chunk in all_mels.chunks(64) {
            all_embs.extend(enc.encode_mel_batch(chunk, &infer_dev)?);
        }
        let mut by_spk: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        for (c, e) in eval_clips.iter().zip(all_embs) {
            by_spk.entry(c.speaker_id.clone()).or_default().push(e);
        }
        let c_mels: Vec<Vec<f32>> = cohort_clips.iter().map(|c| c.mel_40x64.clone()).collect();
        let mut cohort = Vec::with_capacity(c_mels.len());
        for chunk in c_mels.chunks(64) {
            cohort.extend(enc.encode_mel_batch(chunk, &infer_dev)?);
        }
        results.push(eval_embeddings_metrics(
            "speaker_encoder_192d (M79)",
            &by_spk,
            Some(&cohort),
            42,
            t0.elapsed().as_secs_f32(),
        ));
    }

    let n_same: usize = eval_spks.len() * (6 * 5 / 2);
    Ok(SpeakerBenchReport {
        train_speakers: train_map.len(),
        eval_speakers: eval_map.len(),
        speaker_overlap: overlap,
        eval_pairs_same: n_same,
        eval_pairs_diff: n_same,
        results,
    })
}

/// Hyperparameters for training [`SpeakerEncoder`] with `AAM-Softmax` (`R-162`).
#[derive(Debug, Clone)]
pub struct SpeakerTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub aam_scale: f32,
    pub aam_margin: f32,
    pub max_clips_per_speaker: usize,
    pub max_speakers: usize,
    pub seed: u64,
}

impl Default for SpeakerTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            batch_size: 64,
            lr: 1.0e-3,
            aam_scale: 30.0,
            aam_margin: 0.20,
            max_clips_per_speaker: 24,
            max_speakers: 2_200,
            seed: 42,
        }
    }
}

/// Training summary returned by [`train_speaker_encoder`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerTrainReport {
    pub param_count: usize,
    pub train_speakers: usize,
    pub val_speakers: usize,
    pub train_clips: usize,
    pub val_clips: usize,
    pub best_val_eer: f32,
    pub best_val_threshold: f32,
    pub final_loss: f32,
    pub elapsed_secs: f32,
    pub checkpoint_path: String,
}

/// Trains [`SpeakerEncoder`] (`<= 1.5M`, `192d`) + `AAM-Softmax` strictly on
/// `data/train/speech_commands_v2` (speaker-disjoint 90/10 internal split; NEVER reads eval).
pub fn train_speaker_encoder(
    train_sc_dir: &Path,
    out_ckpt_path: &Path,
    cfg: &SpeakerTrainConfig,
    device: &Device,
) -> Result<SpeakerTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_map = scan_speech_commands_by_speaker(train_sc_dir)?;
    let mut spks: Vec<String> = train_map
        .iter()
        .filter(|(_, paths)| paths.len() >= 4)
        .map(|(k, _)| k.clone())
        .collect();
    spks.sort();
    spks.truncate(cfg.max_speakers);

    let mut train_jobs = Vec::new();
    let mut val_jobs = Vec::new();
    let mut spk_to_cls: HashMap<String, usize> = HashMap::new();
    let mut val_spks = 0usize;

    for spk in &spks {
        let is_val = stable_hash(spk.as_bytes()).is_multiple_of(10);
        let paths = &train_map[spk];
        if is_val {
            val_spks += 1;
            for p in paths.iter().take(6) {
                val_jobs.push((spk.clone(), p.clone()));
            }
        } else {
            let cls_idx = spk_to_cls.len();
            spk_to_cls.insert(spk.clone(), cls_idx);
            for p in paths.iter().take(cfg.max_clips_per_speaker) {
                train_jobs.push((spk.clone(), p.clone()));
            }
        }
    }
    let num_classes = spk_to_cls.len();
    if num_classes < 2 {
        return Err(WorkspaceError::InvalidConfig(
            "need at least 2 training speakers for AAM-Softmax".to_string(),
        ));
    }

    let train_clips = decode_speaker_clips(train_jobs);
    let val_clips = decode_speaker_clips(val_jobs);
    let train_targets: Vec<usize> = train_clips
        .iter()
        .filter_map(|c| spk_to_cls.get(&c.speaker_id).copied())
        .collect();

    let enc_cfg = SpeakerEncoderConfig::default();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let mut model = SpeakerTrainModel::new(&enc_cfg, num_classes, &train_dev);
    let param_count = model.encoder.param_count();
    if param_count > MAX_SPEAKER_ENCODER_PARAMS {
        return Err(WorkspaceError::InvalidConfig(format!(
            "SpeakerEncoder exceeds 1.5M param cap: {param_count}"
        )));
    }

    let mut optim = VocoderOptimizerKind::AdamW
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let bs = cfg.batch_size.max(8);
    let steps_per_ep = (train_clips.len() / bs).max(1);
    let total_steps = (cfg.epochs * steps_per_ep).max(1);
    let warmup = (total_steps / 12).max(1);
    let mut rng = cfg.seed ^ 0x79_5F_19_2D;
    let mut order: Vec<usize> = (0..train_clips.len()).collect();
    let mut global_step = 0usize;
    let mut best_val_eer = 1.0f32;
    let mut best_val_thr = 0.5f32;
    let mut final_loss = 0.0f32;

    println!(
        "[M79 SpeakerEncoder] params={param_count} | train_spks={num_classes} ({} clips) val_spks={val_spks} ({} clips) | bs={bs} epochs={} lr={:.1e} s={} m={}",
        train_clips.len(),
        val_clips.len(),
        cfg.epochs,
        cfg.lr,
        cfg.aam_scale,
        cfg.aam_margin
    );

    if let Some(parent) = out_ckpt_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        // AAM-Softmax margin & scale warmup (R-162): prevent early cone collapse.
        let (cur_margin, cur_scale) = if ep < 5 {
            (0.0f32, 20.0f32)
        } else if ep < 12 {
            let t = (ep - 5) as f32 / 7.0;
            (cfg.aam_margin * t, 20.0 + (cfg.aam_scale - 20.0) * t)
        } else {
            (cfg.aam_margin, cfg.aam_scale)
        };
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut n_steps = 0usize;
        for chunk in order.chunks_exact(bs) {
            global_step += 1;
            let lr = if global_step <= warmup {
                cfg.lr * (global_step as f64 / warmup as f64)
            } else {
                let p = (global_step - warmup) as f64 / (total_steps - warmup).max(1) as f64;
                cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()))
            };
            let mut flat = Vec::with_capacity(bs * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
            let mut tgts = Vec::with_capacity(bs);
            for &idx in chunk {
                flat.extend_from_slice(&train_clips[idx].mel_40x64);
                tgts.push(train_targets[idx]);
            }
            let mel_t = Tensor::<4>::from_data(
                TensorData::new(flat, [bs, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_dev,
            )
            .cast(FloatDType::F32);
            let loss = model.aam_softmax_loss(mel_t, &tgts, cur_scale, cur_margin);
            loss_acc = loss_acc + loss.clone().detach().cast(FloatDType::F32);
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);
            n_steps += 1;
        }
        let loss_sum = loss_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
        final_loss = loss_sum / n_steps.max(1) as f32;

        // Validate speaker-disjoint EER on internal val speakers (never touches eval split).
        let enc_infer = model.encoder.clone().valid();
        let val_mels: Vec<Vec<f32>> = val_clips.iter().map(|c| c.mel_40x64.clone()).collect();
        let mut val_embs = Vec::with_capacity(val_mels.len());
        for ch in val_mels.chunks(64) {
            val_embs.extend(enc_infer.encode_mel_batch(ch, &infer_dev)?);
        }
        let mut by_spk: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        for (c, e) in val_clips.iter().zip(val_embs) {
            by_spk.entry(c.speaker_id.clone()).or_default().push(e);
        }
        let m = eval_embeddings_metrics("val", &by_spk, None, cfg.seed + ep as u64, 0.0);
        let improved = m.eer < best_val_eer;
        if improved {
            best_val_eer = m.eer;
            best_val_thr = m.eer_threshold;
            enc_infer.save_checkpoint(out_ckpt_path)?;
        }
        println!(
            "  ep {:>2}/{:>2} | m={:.2} | loss={:.4} | val_EER={:.2}% (thr={:.3}) | top1={:.1}% | best={:.2}% {} | {:.1}s",
            ep + 1,
            cfg.epochs,
            cur_margin,
            final_loss,
            m.eer * 100.0,
            m.eer_threshold,
            m.closed_set_top1 * 100.0,
            best_val_eer * 100.0,
            if improved { "*" } else { " " },
            ep_t0.elapsed().as_secs_f32()
        );
    }

    Ok(SpeakerTrainReport {
        param_count,
        train_speakers: num_classes,
        val_speakers: val_spks,
        train_clips: train_clips.len(),
        val_clips: val_clips.len(),
        best_val_eer,
        best_val_threshold: best_val_thr,
        final_loss,
        elapsed_secs: t0.elapsed().as_secs_f32(),
        checkpoint_path: out_ckpt_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CognitiveEngine;
    use neuroaxis_core::{LanguageTag, SemanticRelationKind};

    #[test]
    fn m79_speaker_encoder_forward_param_budget_and_bpk_roundtrip() {
        let dev = Device::flex();
        let cfg = SpeakerEncoderConfig::default();
        let enc = SpeakerEncoder::new(&cfg, &dev);
        let n_params = enc.param_count();
        assert!(
            n_params > 100_000 && n_params <= MAX_SPEAKER_ENCODER_PARAMS,
            "unexpected param count: {n_params}"
        );
        let mel = vec![0.25f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
        let emb1 = enc
            .encode_mel_batch(std::slice::from_ref(&mel), &dev)
            .expect("encode");
        assert_eq!(emb1.len(), 1);
        assert_eq!(emb1[0].len(), SPEAKER_EMBED_DIM);
        let norm: f32 = emb1[0].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "embedding not unit-norm: {norm}");

        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m79_speaker_enc_{}.bpk",
            std::process::id()
        ));
        enc.save_checkpoint(&tmp).expect("save bpk");
        let loaded = SpeakerEncoder::new(&cfg, &dev)
            .load_checkpoint(&tmp)
            .expect("load bpk");
        let emb2 = loaded.encode_mel_batch(&[mel], &dev).expect("encode reloaded");
        let _ = std::fs::remove_file(&tmp);
        let cos = cosine_similarity(&emb1[0], &emb2[0]);
        assert!(cos > 0.9999, "checkpoint roundtrip mismatch: cos={cos}");

        // Smoke-check SpeakerTrainModel init + AAM-Softmax loss (catches initializer panics).
        let train_model = SpeakerTrainModel::new(&cfg, 8, &dev);
        let mel_t = Tensor::<4>::from_data(
            TensorData::new(vec![0.1f32; 2 * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES], [2, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
            &dev,
        );
        let loss = train_model.aam_softmax_loss(mel_t, &[0, 3], 30.0, 0.25);
        let lv = loss.into_data().convert::<f32>().try_to_vec::<f32>().expect("loss")[0];
        assert!(lv.is_finite() && lv > 0.0, "unexpected AAM-Softmax loss: {lv}");
    }

    #[test]
    fn m79_two_voice_conflicting_tom_trust_and_eval_snapshot_rollback() {
        let dev = Device::flex();
        let wcfg = crate::model::WorkspaceConfig::compact(32);
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let mut engine =
            CognitiveEngine::new(model, neuroaxis_memory::AssociativeMemory::new(32), wcfg, dev);
        let en = LanguageTag::en();
        let snap = engine.snapshot_for_eval();

        // Register two distinct nameless voices via Plane-3 embeddings.
        let mut v_a = vec![0.0f32; SPEAKER_EMBED_DIM];
        v_a[0] = 1.0;
        let mut v_b = vec![0.0f32; SPEAKER_EMBED_DIM];
        v_b[5] = 1.0;
        let mut v_self = vec![0.0f32; SPEAKER_EMBED_DIM];
        v_self[100] = 1.0;
        let self_id = engine.memory_mut().enroll_self_voice(&v_self, 1);

        let key = engine
            .memory_mut()
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                neuroaxis_core::PartOfSpeech::Noun,
                None,
                vec![0.1; 32],
                None,
                1,
            )
            .expect("key");
        let box_a = engine
            .memory_mut()
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                neuroaxis_core::PartOfSpeech::Noun,
                None,
                vec![0.2; 32],
                None,
                1,
            )
            .expect("box_a");
        let box_b = engine
            .memory_mut()
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                neuroaxis_core::PartOfSpeech::Noun,
                None,
                vec![0.3; 32],
                None,
                1,
            )
            .expect("box_b");

        // Self-voice echo must be rejected and must NOT create testimony.
        let echo = engine.observe_spoken_testimony(
            &v_self,
            1.2,
            true,
            None,
            key,
            SemanticRelationKind::LocatedIn,
            box_b,
        );
        assert!(matches!(
            echo,
            SpeakerMatchResult::SelfVoiceEcho { concept_id, .. } if concept_id == self_id
        ));

        // Voice A claims box_a, Voice B claims box_b (conflicting claims).
        let spk_a = match engine.observe_spoken_testimony(
            &v_a,
            1.2,
            false,
            None,
            key,
            SemanticRelationKind::LocatedIn,
            box_a,
        ) {
            SpeakerMatchResult::Minted { concept_id, .. } => concept_id,
            other => panic!("expected Minted A, got {other:?}"),
        };
        let spk_b = match engine.observe_spoken_testimony(
            &v_b,
            1.2,
            false,
            None,
            key,
            SemanticRelationKind::LocatedIn,
            box_b,
        ) {
            SpeakerMatchResult::Minted { concept_id, .. } => concept_id,
            other => panic!("expected Minted B, got {other:?}"),
        };
        assert_ne!(spk_a, spk_b);
        assert!(engine.memory().is_nameless(spk_a));
        assert!(!engine.memory().label_for(spk_a, &en).contains("Speaker"));

        // Ground truth confirms box_a -> Voice A corroborated, Voice B refuted!
        engine.memory_mut().epistemic_state_mut().verify_ground_truth(
            key,
            SemanticRelationKind::LocatedIn,
            box_a,
            2,
        );
        let trust_a = engine
            .memory()
            .epistemic_state()
            .trust_profile(spk_a)
            .expect("trust A");
        let trust_b = engine
            .memory()
            .epistemic_state()
            .trust_profile(spk_b)
            .expect("trust B");
        assert!(trust_a.corroborated > trust_b.corroborated);
        assert!(trust_b.refuted > trust_a.refuted);

        // EngineEvalSnapshot rollback clears SpeakerMemory & epistemic state completely.
        engine.restore_from_eval_snapshot(snap);
        assert_eq!(engine.memory().speaker_memory().len(), 0);
        assert!(engine.memory().epistemic_state().trust_profile(spk_a).is_none());
    }
}
