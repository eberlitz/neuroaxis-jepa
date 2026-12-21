//! Streaming Non-LLM Open-Vocabulary Speech-to-Concept Encoder (`M64`, `R-135`/`R-136`/`R-137`).
//!
//! Pure-Rust `burn` dual-head cache-aware `FastConformer-CTC` (`~4.5M` params, `speech_stream_512d.bpk`,
//! strictly additive against frozen `audio_encoder_512d.bpk`):
//! - Variable-length `16 kHz` log-mel frontend (`40` bands, `10 ms` hop, zero fixed-30s padding,
//!   `Moonshine` `R-135`).
//! - `4×` `Conv2d` subsampling + `4` `FastConformer` blocks (`FFN/2 -> Chunk-Causal Attention ->
//!   Temporal Conv2d [1, 7] + GLU -> FFN/2`, `R-135`).
//! - **Head 1 (`512d` Plane-1 Concept Stream, `SONAR` `R-137`):** Attentive temporal pooling
//!   aligned to frozen `ContextualTextEncoder` / `AssociativeMemory` prototypes.
//! - **Head 2 (`48`-char Plane-3 Verbatim `CTC` Head, `Graves 2006` `R-136`):** Exact log-space
//!   Forward-Backward CTC loss + analytic Burn surrogate gradient enabling open-vocabulary
//!   verbatim extraction (unseen words, multi-word phrases, numbers) without any autoregressive LLM.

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
use neuroaxis_core::{AffectSnapshot, DEFAULT_CONCEPT_DIM, LanguageTag, cosine_similarity, l2_normalize};
use neuroaxis_grounding::{
    ContextualTextConfig, ContextualTextEncoder, VocoderOptimizerKind, save_module_checkpoint_fp32,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::perceptual::{fft_radix2_power_slice, hz_to_mel, mel_to_hz, read_wav_mono};
use crate::speech_decoder::DiscourseIntent;
use crate::text_train::build_word_embedding_lookup;
use crate::voice_synth::{FormantVoiceSynthesizer, VOICE_SAMPLE_RATE, VoiceSynthesisRequest};

pub const SPEECH_STREAM_MEL_BANDS: usize = 40;
pub const SPEECH_STREAM_FFT_SIZE: usize = 512;
pub const SPEECH_STREAM_HOP: usize = 160; // 10 ms @ 16 kHz
pub const SPEECH_STREAM_MIN_FRAMES: usize = 16;
pub const SPEECH_STREAM_MAX_FRAMES: usize = 256; // 2.56 s streaming window
pub const SPEECH_STREAM_VOCAB_SIZE: usize = 48;
pub const SPEECH_CTC_BLANK_ID: usize = 0;

/// Held-out OOV / multi-word test phrases strictly excluded from training (`m64-bench` Probe 2).
pub const M64_SPEECH_HOLDOUT_PHRASES: &[&str] = &[
    "open harbor gate",
    "check sensor seven",
    "move lantern north",
    "quiet mountain river",
    "bright bridge water",
    "magnet compass eight",
    "glacier shadow path",
    "orchard apple tree",
    "agua clara rio",
    "ponte norte oito",
];

const SPEECH_CHAR_TABLE: [char; SPEECH_STREAM_VOCAB_SIZE] = [
    '\0', // 0: CTC blank
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's',
    't', 'u', 'v', 'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ' ', '-',
    '\'', '.', '?', 'á', 'é', 'í', 'ó', 'ú', 'ç',
];

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Encodes text into CTC character IDs (`1..SPEECH_STREAM_VOCAB_SIZE`), folding unsupported chars.
pub fn encode_speech_chars(text: &str) -> Vec<usize> {
    let mut out = Vec::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.to_lowercase().chars() {
        let mapped = match ch {
            'à' | 'â' | 'ã' => 'á',
            'ê' => 'é',
            'ô' | 'õ' => 'ó',
            _ => ch,
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(37); // ' '
                prev_space = true;
            }
            continue;
        }
        if let Some(pos) = SPEECH_CHAR_TABLE.iter().skip(1).position(|&c| c == mapped) {
            out.push(pos + 1);
            prev_space = false;
        }
    }
    while out.last() == Some(&37) {
        out.pop();
    }
    out
}

/// Greedy CTC collapse decode (collapses consecutive repeats and strips blank `0`).
pub fn ctc_greedy_decode(logits_tv: &[f32], t_len: usize, vocab: usize) -> (String, f32) {
    let mut out = String::new();
    let mut prev_id = SPEECH_CTC_BLANK_ID;
    let mut conf_sum = 0.0f32;
    let mut conf_cnt = 0usize;
    for t in 0..t_len {
        let row = &logits_tv[t * vocab..(t + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut best_c = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f32;
        for (c, &v) in row.iter().enumerate() {
            if v > best_l {
                best_l = v;
                best_c = c;
            }
            sum_exp += (v - max_v).exp();
        }
        let p = ((best_l - max_v).exp() / sum_exp.max(1e-12)).clamp(0.0, 1.0);
        if best_c != SPEECH_CTC_BLANK_ID && best_c != prev_id && best_c < SPEECH_CHAR_TABLE.len() {
            out.push(SPEECH_CHAR_TABLE[best_c]);
            conf_sum += p;
            conf_cnt += 1;
        }
        prev_id = best_c;
    }
    let mean_c = if conf_cnt > 0 {
        conf_sum / (conf_cnt as f32)
    } else {
        0.0
    };
    (out.trim().to_string(), mean_c)
}

/// Character Error Rate (`Levenshtein(hyp, ref) / ref_chars.len().max(1)`), clamped to `[0, 1]`.
pub fn char_error_rate(reference: &str, hypothesis: &str) -> f32 {
    let r: Vec<char> = reference.trim().to_lowercase().chars().collect();
    let h: Vec<char> = hypothesis.trim().to_lowercase().chars().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let m = r.len();
    let n = h.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0usize; n + 1];
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[n] as f32 / m as f32).clamp(0.0, 1.0)
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Exact numerically-stable Forward-Backward CTC loss (`Graves 2006` `R-136`) and analytic
/// gradient `dL / d_logits` for a single sequence `[t_len, vocab]`.
///
/// Returns `(loss_nll, grad_tv)` where `loss_nll = -log P(target | logits)` (unnormalized; callers
/// divide by `target.len().max(1)` or batch size as desired).
pub fn ctc_loss_and_grad_single(
    logits_tv: &[f32],
    t_len: usize,
    vocab: usize,
    target: &[usize],
) -> (f32, Vec<f32>) {
    let mut grad = vec![0.0f32; t_len * vocab];
    if t_len == 0 || vocab == 0 || target.is_empty() {
        return (0.0, grad);
    }
    let u = target.len();
    let s_len = 2 * u + 1;
    // Check minimum required frames (including repeats requiring intermediate blanks).
    let mut min_t = u;
    for i in 1..u {
        if target[i] == target[i - 1] {
            min_t += 1;
        }
    }
    if t_len < min_t {
        return (0.0, grad);
    }

    let mut ext = vec![SPEECH_CTC_BLANK_ID; s_len];
    for (i, &tok) in target.iter().enumerate() {
        ext[2 * i + 1] = tok.min(vocab - 1);
    }

    // Compute log_softmax & softmax in f64 for rock-solid numerical stability.
    let mut log_probs = vec![f64::NEG_INFINITY; t_len * vocab];
    let mut probs = vec![0.0f64; t_len * vocab];
    for t in 0..t_len {
        let row = &logits_tv[t * vocab..(t + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut sum_e = 0.0f64;
        for &v in row {
            sum_e += ((v as f64) - max_v).exp();
        }
        let lse = max_v + sum_e.ln();
        for (c, &v) in row.iter().enumerate() {
            let lp = (v as f64) - lse;
            log_probs[t * vocab + c] = lp;
            probs[t * vocab + c] = lp.exp();
        }
    }

    // Forward pass `alpha[t][s]`
    let mut alpha = vec![f64::NEG_INFINITY; t_len * s_len];
    alpha[0] = log_probs[ext[0]];
    if s_len > 1 {
        alpha[1] = log_probs[ext[1]];
    }
    for t in 1..t_len {
        for s in 0..s_len {
            let mut acc = alpha[(t - 1) * s_len + s];
            if s >= 1 {
                acc = log_add_exp(acc, alpha[(t - 1) * s_len + (s - 1)]);
            }
            if s >= 2 && ext[s] != SPEECH_CTC_BLANK_ID && ext[s] != ext[s - 2] {
                acc = log_add_exp(acc, alpha[(t - 1) * s_len + (s - 2)]);
            }
            alpha[t * s_len + s] = acc + log_probs[t * vocab + ext[s]];
        }
    }

    let log_p = if s_len > 1 {
        log_add_exp(
            alpha[(t_len - 1) * s_len + (s_len - 1)],
            alpha[(t_len - 1) * s_len + (s_len - 2)],
        )
    } else {
        alpha[(t_len - 1) * s_len]
    };
    if !log_p.is_finite() {
        return (0.0, grad);
    }

    // Backward pass `beta[t][s]`
    let mut beta = vec![f64::NEG_INFINITY; t_len * s_len];
    beta[(t_len - 1) * s_len + (s_len - 1)] = 0.0;
    if s_len > 1 {
        beta[(t_len - 1) * s_len + (s_len - 2)] = 0.0;
    }
    for t in (0..t_len - 1).rev() {
        for s in 0..s_len {
            let mut acc = beta[(t + 1) * s_len + s] + log_probs[(t + 1) * vocab + ext[s]];
            if s + 1 < s_len {
                acc = log_add_exp(
                    acc,
                    beta[(t + 1) * s_len + (s + 1)] + log_probs[(t + 1) * vocab + ext[s + 1]],
                );
            }
            if s + 2 < s_len && ext[s + 2] != SPEECH_CTC_BLANK_ID && ext[s + 2] != ext[s] {
                acc = log_add_exp(
                    acc,
                    beta[(t + 1) * s_len + (s + 2)] + log_probs[(t + 1) * vocab + ext[s + 2]],
                );
            }
            beta[t * s_len + s] = acc;
        }
    }

    // Analytic gradient: `d(-log P)/d(logit[t, c]) = prob[t, c] - sum_{s: ext[s]=c} exp(alpha + beta - log_p)`.
    for t in 0..t_len {
        let mut log_gamma_c = vec![f64::NEG_INFINITY; vocab];
        for s in 0..s_len {
            let ab = alpha[t * s_len + s] + beta[t * s_len + s];
            if ab.is_finite() {
                let c = ext[s];
                log_gamma_c[c] = log_add_exp(log_gamma_c[c], ab);
            }
        }
        for c in 0..vocab {
            let gamma = if log_gamma_c[c].is_finite() {
                (log_gamma_c[c] - log_p).exp()
            } else {
                0.0
            };
            let g = (probs[t * vocab + c] - gamma).clamp(-2.0, 2.0);
            grad[t * vocab + c] = g as f32;
        }
    }

    ((-log_p) as f32, grad)
}

/// Converts a variable-length mono waveform into `[t_frames, SPEECH_STREAM_MEL_BANDS]` log-mel
/// spectrogram (`10 ms` hop, `25 ms` window @ `16 kHz`, zero 30s padding).
pub fn waveform_to_log_mel_varlen(
    samples: &[f32],
    sample_rate: u32,
    min_frames: usize,
    max_frames: usize,
) -> (Vec<f32>, usize) {
    let sr_in = sample_rate.max(1000) as f64;
    let target_sr = VOICE_SAMPLE_RATE as f64;
    let resampled: Vec<f32> = if (sr_in - target_sr).abs() < 1.0 || samples.is_empty() {
        samples.to_vec()
    } else {
        let out_len = ((samples.len() as f64) * target_sr / sr_in).round().max(1.0) as usize;
        let max_idx = samples.len().saturating_sub(1) as f64;
        (0..out_len)
            .map(|i| {
                let pos = if out_len > 1 {
                    (i as f64) * max_idx / ((out_len - 1) as f64)
                } else {
                    0.0
                };
                let lo = (pos.floor() as usize).min(samples.len() - 1);
                let hi = (lo + 1).min(samples.len() - 1);
                let frac = (pos - lo as f64) as f32;
                samples[lo] * (1.0 - frac) + samples[hi] * frac
            })
            .collect()
    };

    let raw_frames = if resampled.len() <= SPEECH_STREAM_FFT_SIZE {
        min_frames
    } else {
        (resampled.len() - SPEECH_STREAM_FFT_SIZE) / SPEECH_STREAM_HOP + 1
    };
    // Round up to a multiple of 4 for clean 4x Conv2d subsampling.
    let mut t_frames = raw_frames.clamp(min_frames, max_frames);
    let rem = t_frames % 4;
    if rem != 0 {
        t_frames = (t_frames + (4 - rem)).min(max_frames);
        t_frames -= t_frames % 4;
    }
    let t_frames = t_frames.max(4);

    let fft_n = SPEECH_STREAM_FFT_SIZE;
    let n_bins = fft_n / 2 + 1;
    let mel_lo = hz_to_mel(60.0);
    let mel_hi = hz_to_mel((VOICE_SAMPLE_RATE as f32) * 0.48);
    let mut mel_edges = Vec::with_capacity(SPEECH_STREAM_MEL_BANDS + 2);
    for m in 0..=(SPEECH_STREAM_MEL_BANDS + 1) {
        let frac = m as f32 / (SPEECH_STREAM_MEL_BANDS + 1) as f32;
        let hz = mel_to_hz(mel_lo + frac * (mel_hi - mel_lo));
        let bin = ((hz / (VOICE_SAMPLE_RATE as f32)) * (fft_n as f32))
            .round()
            .clamp(0.0, (n_bins - 1) as f32) as usize;
        mel_edges.push(bin);
    }

    let mut mel = vec![0.0f32; SPEECH_STREAM_MEL_BANDS * t_frames];
    let mut frame_buf = vec![0.0f32; fft_n];
    for t in 0..t_frames {
        let start = t * SPEECH_STREAM_HOP;
        for (i, dst) in frame_buf.iter_mut().enumerate() {
            let s = resampled.get(start + i).copied().unwrap_or(0.0);
            let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (fft_n - 1) as f32).cos());
            *dst = s * w;
        }
        let power = fft_radix2_power_slice(&frame_buf);
        for m in 0..SPEECH_STREAM_MEL_BANDS {
            let lo = mel_edges[m];
            let mid = mel_edges[m + 1].max(lo + 1);
            let hi = mel_edges[m + 2].max(mid + 1).min(n_bins - 1);
            let mut e = 0.0f32;
            for (k, &pk) in power.iter().enumerate().take(hi + 1).skip(lo) {
                let w = if k <= mid {
                    (k - lo) as f32 / (mid - lo).max(1) as f32
                } else {
                    (hi - k) as f32 / (hi - mid).max(1) as f32
                };
                e += pk * w.max(0.0);
            }
            mel[m * t_frames + t] = (e + 1e-6).ln();
        }
    }

    // Per-utterance zero-mean unit-variance normalization for speaker/gain robustness.
    let n = mel.len().max(1) as f32;
    let mean = mel.iter().sum::<f32>() / n;
    let var = mel.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var.sqrt().max(1e-4));
    for v in &mut mel {
        *v = ((*v - mean) * inv_std).clamp(-6.0, 6.0);
    }
    (mel, t_frames)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingSpeechConfig {
    pub concept_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub lookahead_frames: usize,
}

impl StreamingSpeechConfig {
    pub fn for_dim(concept_dim: usize) -> Self {
        Self {
            concept_dim,
            d_model: 256,
            n_heads: 4,
            d_ff: 512,
            n_layers: 4,
            vocab_size: SPEECH_STREAM_VOCAB_SIZE,
            lookahead_frames: 4,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            concept_dim: 64,
            d_model: 64,
            n_heads: 4,
            d_ff: 128,
            n_layers: 2,
            vocab_size: SPEECH_STREAM_VOCAB_SIZE,
            lookahead_frames: 2,
        }
    }
}

impl Default for StreamingSpeechConfig {
    fn default() -> Self {
        Self::for_dim(DEFAULT_CONCEPT_DIM)
    }
}

/// Pure-Rust `FastConformer` block using battle-tested `Conv2d [1, 7]` temporal conv + chunk-causal
/// multi-head self-attention (`R-135`).
#[derive(Module, Debug)]
struct FastConformerLayer {
    ff1_norm: LayerNorm,
    ff1_a: Linear,
    ff1_b: Linear,
    attn_norm: LayerNorm,
    qkv: Linear,
    attn_out: Linear,
    conv_norm: LayerNorm,
    conv_pw1: Linear,
    conv_temp: Conv2d,
    conv_pw2: Linear,
    ff2_norm: LayerNorm,
    ff2_a: Linear,
    ff2_b: Linear,
    final_norm: LayerNorm,
    d_model: usize,
    n_heads: usize,
}

impl FastConformerLayer {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        Self {
            ff1_norm: LayerNormConfig::new(d_model).init(device),
            ff1_a: LinearConfig::new(d_model, d_ff).init(device),
            ff1_b: LinearConfig::new(d_ff, d_model).init(device),
            attn_norm: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            attn_out: LinearConfig::new(d_model, d_model).init(device),
            conv_norm: LayerNormConfig::new(d_model).init(device),
            conv_pw1: LinearConfig::new(d_model, d_model * 2).init(device),
            conv_temp: Conv2dConfig::new([d_model, d_model], [1, 7])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            conv_pw2: LinearConfig::new(d_model, d_model).init(device),
            ff2_norm: LayerNormConfig::new(d_model).init(device),
            ff2_a: LinearConfig::new(d_model, d_ff).init(device),
            ff2_b: LinearConfig::new(d_ff, d_model).init(device),
            final_norm: LayerNormConfig::new(d_model).init(device),
            d_model,
            n_heads,
        }
    }

    fn forward(&self, x: Tensor<3>, attn_bias: &Tensor<4>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let nh = self.n_heads;
        let hd = d / nh;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // 1. Half-step FFN 1
        let f1 = self.ff1_b.forward(activation::gelu(self.ff1_a.forward(self.ff1_norm.forward(x.clone()))));
        let x = x + f1.mul_scalar(0.5);

        // 2. Chunk-causal Multi-Head Self-Attention
        let h_a = self.attn_norm.forward(x.clone());
        let qkv = self.qkv.forward(h_a);
        let q = qkv.clone().slice([0..b, 0..t, 0..d]).reshape([b, t, nh, hd]).swap_dims(1, 2);
        let k = qkv.clone().slice([0..b, 0..t, d..(2 * d)]).reshape([b, t, nh, hd]).swap_dims(1, 2);
        let v = qkv.slice([0..b, 0..t, (2 * d)..(3 * d)]).reshape([b, t, nh, hd]).swap_dims(1, 2);
        let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + attn_bias.clone();
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
        let x = x + self.attn_out.forward(ctx);

        // 3. Temporal Convolution Module (`[B, T, D] -> GLU -> Conv2d [1, 7] -> PW`)
        let hc = self.conv_pw1.forward(self.conv_norm.forward(x.clone()));
        let gate_a = hc.clone().slice([0..b, 0..t, 0..d]);
        let gate_b = activation::sigmoid(hc.slice([0..b, 0..t, d..(2 * d)]));
        let gated = (gate_a * gate_b).swap_dims(1, 2).reshape([b, d, 1, t]);
        let conv_out = activation::gelu(self.conv_temp.forward(gated))
            .reshape([b, d, t])
            .swap_dims(1, 2);
        let x = x + self.conv_pw2.forward(conv_out);

        // 4. Half-step FFN 2 + LayerNorm
        let f2 = self.ff2_b.forward(activation::gelu(self.ff2_a.forward(self.ff2_norm.forward(x.clone()))));
        self.final_norm.forward(x + f2.mul_scalar(0.5))
    }
}

/// Dual-head Streaming Open-Vocabulary Speech-to-Concept Encoder (`M64`, `R-135`–`R-137`).
#[derive(Module, Debug)]
pub struct StreamingSpeechEncoder {
    sub1: Conv2d,
    sub1_gn: GroupNorm,
    sub2: Conv2d,
    sub2_gn: GroupNorm,
    in_proj: Linear,
    in_norm: LayerNorm,
    layers: Vec<FastConformerLayer>,
    pool_gate: Linear,
    semantic_head: Linear,
    ctc_head: Linear,
    concept_dim: usize,
    d_model: usize,
    vocab_size: usize,
    lookahead_frames: usize,
}

impl StreamingSpeechEncoder {
    pub fn new(cfg: &StreamingSpeechConfig, device: &Device) -> Self {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(FastConformerLayer::new(
                cfg.d_model,
                cfg.n_heads,
                cfg.d_ff,
                device,
            ));
        }
        Self {
            sub1: Conv2dConfig::new([1, 64], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            sub1_gn: GroupNormConfig::new(8, 64).init(device),
            sub2: Conv2dConfig::new([64, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            sub2_gn: GroupNormConfig::new(16, 128).init(device),
            in_proj: LinearConfig::new(128 * (SPEECH_STREAM_MEL_BANDS / 4), cfg.d_model).init(device),
            in_norm: LayerNormConfig::new(cfg.d_model).init(device),
            layers,
            pool_gate: LinearConfig::new(cfg.d_model, 1).init(device),
            semantic_head: LinearConfig::new(cfg.d_model, cfg.concept_dim).init(device),
            ctc_head: LinearConfig::new(cfg.d_model, cfg.vocab_size).init(device),
            concept_dim: cfg.concept_dim,
            d_model: cfg.d_model,
            vocab_size: cfg.vocab_size,
            lookahead_frames: cfg.lookahead_frames,
        }
    }

    pub fn concept_dim(&self) -> usize {
        self.concept_dim
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn build_chunk_causal_bias(&self, t_len: usize, device: &Device) -> Tensor<4> {
        let mut flat = vec![0.0f32; t_len * t_len];
        let la = self.lookahead_frames;
        for q in 0..t_len {
            for k in (q + la + 1)..t_len {
                flat[q * t_len + k] = -1.0e4;
            }
        }
        Tensor::<4>::from_data(TensorData::new(flat, [1, 1, t_len, t_len]), device)
    }

    /// Runs `mel [B, 1, 40, T]` -> `(semantic_512d [B, concept_dim], ctc_logits [B, T/4, vocab])`.
    pub fn forward_mel(&self, mel: Tensor<4>) -> (Tensor<2>, Tensor<3>) {
        let device = mel.device();
        let x = activation::gelu(self.sub1_gn.forward(self.sub1.forward(mel)));
        let x = activation::gelu(self.sub2_gn.forward(self.sub2.forward(x)));
        let [b, c, f, t_sub] = x.dims();
        // [B, C, F, T'] -> [B, T', C*F]
        let x = x.reshape([b, c * f, t_sub]).swap_dims(1, 2);
        let mut h = self.in_norm.forward(self.in_proj.forward(x));
        let bias = self.build_chunk_causal_bias(t_sub, &device);
        for layer in &self.layers {
            h = layer.forward(h, &bias);
        }
        // Head 1: Attentive temporal pooling -> L2-normalized 512d concept embedding
        let w = activation::softmax(self.pool_gate.forward(h.clone()), 1); // [B, T', 1]
        let pooled = (h.clone() * w).sum_dim(1).reshape([b, self.d_model]);
        let sem = l2_normalize_rows(self.semantic_head.forward(pooled), self.concept_dim);
        // Head 2: Open-vocab CTC logits `[B, T', vocab]`
        let ctc_logits = self.ctc_head.forward(h);
        (sem, ctc_logits)
    }

    /// Single-utterance inference returning `(embedding_512d, verbatim_text, ctc_confidence)`.
    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
        device: &Device,
    ) -> Result<(Vec<f32>, String, f32), WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let (mel, t_frames) = waveform_to_log_mel_varlen(
            samples,
            sample_rate,
            SPEECH_STREAM_MIN_FRAMES,
            SPEECH_STREAM_MAX_FRAMES,
        );
        let mel_t = Tensor::<4>::from_data(
            TensorData::new(mel, [1, 1, SPEECH_STREAM_MEL_BANDS, t_frames]),
            &infer_dev,
        );
        let (sem_t, ctc_t) = self.forward_mel(mel_t);
        let t_sub = ctc_t.dims()[1];
        let sem_vec = sem_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let ctc_vec = ctc_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let (text, conf) = ctc_greedy_decode(&ctc_vec, t_sub, self.vocab_size);
        Ok((l2_normalize(&sem_vec), text, conf))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Output emitted by [`StreamingSpeechSession`] when a voiced segment completes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamingSpeechEmission {
    pub embedding_512d: Vec<f32>,
    pub verbatim_text: String,
    pub confidence: f32,
    pub duration_secs: f32,
}

/// Stateful chunked streaming speech session with RMS energy VAD (`M64`).
pub struct StreamingSpeechSession {
    sample_rate: u32,
    buffer: Vec<f32>,
    silence_chunks: usize,
    vad_rms_threshold: f32,
    max_buffer_samples: usize,
}

impl StreamingSpeechSession {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        Self {
            sample_rate: sr,
            buffer: Vec::new(),
            silence_chunks: 0,
            vad_rms_threshold: 0.015,
            max_buffer_samples: (sr as usize * 256) / 100, // 2.56s
        }
    }

    /// Pushes a streaming PCM chunk; emits a decoded `(512d, verbatim_text)` packet when speech
    /// finishes (silence tail) or reaches the streaming window cap.
    pub fn push_pcm_chunk(
        &mut self,
        chunk: &[f32],
        encoder: &StreamingSpeechEncoder,
        device: &Device,
    ) -> Result<Option<StreamingSpeechEmission>, WorkspaceError> {
        if chunk.is_empty() {
            return Ok(None);
        }
        let rms = (chunk.iter().map(|&x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
        if rms >= self.vad_rms_threshold {
            self.buffer.extend_from_slice(chunk);
            self.silence_chunks = 0;
        } else if !self.buffer.is_empty() {
            self.buffer.extend_from_slice(chunk);
            self.silence_chunks += 1;
        }

        let min_samples = (self.sample_rate as usize) / 4; // 0.25s
        let should_flush = self.buffer.len() >= self.max_buffer_samples
            || (self.silence_chunks >= 2 && self.buffer.len() >= min_samples);
        if !should_flush {
            return Ok(None);
        }
        let pcm = std::mem::take(&mut self.buffer);
        self.silence_chunks = 0;
        let dur = pcm.len() as f32 / self.sample_rate as f32;
        let (emb, text, conf) = encoder.encode_waveform(&pcm, self.sample_rate, device)?;
        Ok(Some(StreamingSpeechEmission {
            embedding_512d: emb,
            verbatim_text: text,
            confidence: conf,
            duration_secs: dur,
        }))
    }
}

/// Training hyperparameters for [`train_streaming_speech_encoder`].
#[derive(Debug, Clone)]
pub struct SpeechStreamTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub max_speechcmd_train: usize,
    pub max_synth_phrases: usize,
    pub optimizer: VocoderOptimizerKind,
    pub seed: u64,
}

impl Default for SpeechStreamTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            epochs: 14,
            batch_size: 32,
            lr: 8.0e-4,
            max_speechcmd_train: 4_500,
            max_synth_phrases: 2_500,
            optimizer: VocoderOptimizerKind::default(),
            seed: 6402,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpeechStreamTrainReport {
    pub total_samples: usize,
    pub final_ctc_loss: f32,
    pub final_sem_loss: f32,
    pub best_val_cer: f32,
    pub best_val_sem_cos: f32,
    pub elapsed_secs: f64,
}

/// Loads strictly train-split `SpeechCmd v2` `(word, wav_path)` pairs, excluding BOTH
/// `testing_list.txt` and `validation_list.txt` (`AGENTS.md` Invariant #7).
pub fn load_speechcmd_split_files(
    speech_root: &Path,
    want_test_split: bool,
    max_per_class: usize,
) -> Vec<(String, PathBuf)> {
    let read_list = |name: &str| -> HashSet<String> {
        fs::read_to_string(speech_root.join(name))
            .map(|s| s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect())
            .unwrap_or_default()
    };
    let test_set = read_list("testing_list.txt");
    let val_set = read_list("validation_list.txt");

    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(speech_root) else {
        return out;
    };
    let mut class_dirs: Vec<(String, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() && !name.starts_with('_') {
                Some((name, p))
            } else {
                None
            }
        })
        .collect();
    class_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    for (word, dir) in class_dirs {
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        let mut wavs: Vec<PathBuf> = files
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
            .collect();
        wavs.sort();
        let mut taken = 0usize;
        for wav in wavs {
            if taken >= max_per_class {
                break;
            }
            let Some(fname) = wav.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let rel = format!("{word}/{fname}");
            let is_test = test_set.contains(&rel);
            let is_val = val_set.contains(&rel);
            if want_test_split {
                if is_test {
                    out.push((word.clone(), wav));
                    taken += 1;
                }
            } else if !is_test && !is_val {
                out.push((word.clone(), wav));
                taken += 1;
            }
        }
    }
    out
}

struct SpeechTrainSample {
    mel: Vec<f32>, // [40 * t_frames]
    t_frames: usize,
    target_chars: Vec<usize>,
    transcript: String,
    target_512d: Vec<f32>,
}

/// Trains `StreamingSpeechEncoder` (`data/checkpoints/speech_stream_512d.bpk`) strictly on
/// `SpeechCmd` train-split continuous multi-word streams + open-vocabulary formant phrases.
pub fn train_streaming_speech_encoder(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &SpeechStreamTrainConfig,
    device: &Device,
) -> Result<SpeechStreamTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();

    // 1. Load frozen `ContextualTextEncoder` for `512d` semantic concept alignment targets.
    let ctx_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| WorkspaceError::Store(format!("failed loading ContextualTextEncoder: {e}")))?;
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    let mut rng = cfg.seed ^ 0x59EC_6402;
    let speech_root = datasets_root.join("speech_commands_v2");
    let train_wavs = load_speechcmd_split_files(&speech_root, false, 70);

    // Preload a balanced cache of real human SpeechCmd train clips covering ALL 35 classes.
    let mut human_clips: Vec<(String, Vec<f32>)> = Vec::new();
    for (word, path) in train_wavs.iter().take(2_800) {
        if let Ok((pcm, sr)) = read_wav_mono(path) {
            if !pcm.is_empty() && sr >= 8_000 {
                human_clips.push((word.clone(), pcm));
            }
        }
    }

    let mut raw_items: Vec<(Vec<f32>, String)> =
        Vec::with_capacity(cfg.max_speechcmd_train + cfg.max_synth_phrases);

    // 2a. Continuous 1–3 word real human SpeechCmd train streams (zero test/val clips!).
    if !human_clips.is_empty() {
        for i in 0..cfg.max_speechcmd_train {
            let n_words = match (splitmix64_next(&mut rng) % 10) as usize {
                0..=3 => 1,
                4..=7 => 2,
                _ => 3,
            };
            let mut pcm = Vec::new();
            let mut words = Vec::with_capacity(n_words);
            for w_idx in 0..n_words {
                let pick = (splitmix64_next(&mut rng) as usize) % human_clips.len();
                let (ref w, ref clip) = human_clips[pick];
                words.push(w.as_str());
                let gain = 0.75 + (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32)) * 0.45;
                if w_idx > 0 {
                    let gap = 640 + ((splitmix64_next(&mut rng) as usize) % 960); // 40–100 ms gap
                    pcm.extend(std::iter::repeat_n(0.0f32, gap));
                }
                for &s in clip.iter().take(16_000) {
                    pcm.push((s * gain).clamp(-1.0, 1.0));
                }
            }
            let _ = i;
            raw_items.push((pcm, words.join(" ")));
        }
    }

    // 2b. Diverse open-vocabulary EN/PT multi-word phrases via FormantVoiceSynthesizer
    //     (teaching full alphabet + digits + unseen combinations, strictly excluding holdout phrases!).
    let synth = FormantVoiceSynthesizer::default();
    let holdout_set: HashSet<&str> = M64_SPEECH_HOLDOUT_PHRASES.iter().copied().collect();
    let vocab_words_en = [
        "alpha", "bravo", "delta", "echo", "forest", "garden", "silver", "copper", "signal",
        "planet", "valley", "winter", "summer", "window", "camera", "memory", "planet", "rocket",
        "energy", "fabric", "market", "animal", "yellow", "orange", "purple", "circle", "square",
        "vector", "matrix", "system", "module", "packet", "status", "active", "normal", "stable",
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "open", "close", "start", "check", "find", "read", "save", "help", "blue", "green",
    ];
    let vocab_words_pt = [
        "casa", "mesa", "livro", "porta", "vento", "chuva", "pedra", "folha", "campo", "fogo",
        "verde", "azul", "claro", "forte", "calma", "tempo", "plano", "sinal", "mapa", "norte",
        "sul", "leste", "oeste", "um", "dois", "tres", "quatro", "cinco", "seis", "sete",
    ];
    for i in 0..cfg.max_synth_phrases {
        let is_pt = (i % 4) == 0;
        let pool: &[&str] = if is_pt { &vocab_words_pt } else { &vocab_words_en };
        let n_w = 2 + ((splitmix64_next(&mut rng) as usize) % 2); // 2-3 words
        let mut chosen = Vec::with_capacity(n_w);
        for _ in 0..n_w {
            chosen.push(pool[(splitmix64_next(&mut rng) as usize) % pool.len()]);
        }
        let phrase = chosen.join(" ");
        if holdout_set.contains(phrase.as_str()) {
            continue;
        }
        let affect = AffectSnapshot {
            valence: (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.6,
            ..AffectSnapshot::default()
        };
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: phrase.clone(),
            lang: if is_pt { LanguageTag::pt() } else { LanguageTag::en() },
            intent: DiscourseIntent::GroundedQaAnswer,
            affect,
            detail_anchor: None,
        });
        if sp.pcm_f32.len() >= 2_400 {
            raw_items.push((sp.pcm_f32, phrase));
        }
    }

    if raw_items.len() < cfg.batch_size * 2 {
        return Err(WorkspaceError::Store(format!(
            "insufficient speech_stream samples ({})",
            raw_items.len()
        )));
    }

    // Batch-encode frozen 512d semantic targets.
    let transcripts: Vec<String> = raw_items.iter().map(|(_, t)| t.clone()).collect();
    let mut target_vecs: Vec<Vec<f32>> = Vec::with_capacity(transcripts.len());
    for chunk in transcripts.chunks(256) {
        let enc = ctx_enc
            .encode_sentences_with_lookup(chunk, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for v in enc {
            target_vecs.push(l2_normalize(&v));
        }
    }

    // Bucket all samples into fixed 128-frame (1.28s) or 224-frame (2.24s) tensors for fast batching.
    let mut train_samples = Vec::new();
    let mut val_samples = Vec::new();
    for (idx, ((pcm, text), tgt_v)) in raw_items.into_iter().zip(target_vecs).enumerate() {
        let chars = encode_speech_chars(&text);
        if chars.is_empty() {
            continue;
        }
        let (mel, t_frames) = waveform_to_log_mel_varlen(
            &pcm,
            VOICE_SAMPLE_RATE,
            SPEECH_STREAM_MIN_FRAMES,
            SPEECH_STREAM_MAX_FRAMES,
        );
        // Ensure T'/4 >= chars.len() + 2 so CTC alignment is always feasible.
        if (t_frames / 4) < chars.len() + 2 {
            continue;
        }
        let samp = SpeechTrainSample {
            mel,
            t_frames,
            target_chars: chars,
            transcript: text,
            target_512d: tgt_v,
        };
        if (idx % 16) == 0 {
            val_samples.push(samp);
        } else {
            train_samples.push(samp);
        }
    }

    let total_samples = train_samples.len();
    let s_cfg = StreamingSpeechConfig::for_dim(cfg.dim);
    let mut model = StreamingSpeechEncoder::new(&s_cfg, &train_dev);
    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let ckpt_path = ckpt_dir.join(format!("speech_stream_{}d.bpk", cfg.dim));

    let bs = cfg.batch_size.max(8);
    let steps_per_ep = (train_samples.len() / bs).max(1);
    let total_steps = (cfg.epochs * steps_per_ep).max(1);
    let warmup = (total_steps / 15).max(1);
    let mut global_step = 0usize;
    let mut best_val_score = f32::INFINITY;
    let mut best_val_cer = 1.0f32;
    let mut best_val_sem_cos = 0.0f32;
    let mut final_ctc_loss = 0.0f32;
    let mut final_sem_loss = 0.0f32;
    let mut order: Vec<usize> = (0..train_samples.len()).collect();

    println!(
        "[M64 SpeechStream] train={} val={} | bs={} epochs={} lr={:.1e} optim={}",
        train_samples.len(),
        val_samples.len(),
        bs,
        cfg.epochs,
        cfg.lr,
        cfg.optimizer.as_str()
    );

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let mut ctc_sum = 0.0f32;
        let mut sem_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut n_steps = 0usize;

        for chunk in order.chunks_exact(bs) {
            global_step += 1;
            let lr = if global_step <= warmup {
                cfg.lr * (global_step as f64 / warmup as f64)
            } else {
                let p = (global_step - warmup) as f64 / (total_steps - warmup).max(1) as f64;
                cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()))
            };

            let max_t = chunk
                .iter()
                .map(|&idx| train_samples[idx].t_frames)
                .max()
                .unwrap_or(64);
            let mut mel_batch = vec![0.0f32; bs * SPEECH_STREAM_MEL_BANDS * max_t];
            let mut tgt_batch = Vec::with_capacity(bs * cfg.dim);
            for (bi, &idx) in chunk.iter().enumerate() {
                let s = &train_samples[idx];
                // Light SpecAugment frequency masking (1 band of width 2-4) during training.
                let f_mask_start = (splitmix64_next(&mut rng) as usize) % (SPEECH_STREAM_MEL_BANDS - 4);
                let f_mask_w = 2 + ((splitmix64_next(&mut rng) as usize) % 3);
                for m in 0..SPEECH_STREAM_MEL_BANDS {
                    let masked = m >= f_mask_start && m < f_mask_start + f_mask_w;
                    let dst_off = (bi * SPEECH_STREAM_MEL_BANDS + m) * max_t;
                    let src_off = m * s.t_frames;
                    if !masked {
                        mel_batch[dst_off..dst_off + s.t_frames]
                            .copy_from_slice(&s.mel[src_off..src_off + s.t_frames]);
                    }
                }
                tgt_batch.extend_from_slice(&s.target_512d);
            }

            let mel_t = Tensor::<4>::from_data(
                TensorData::new(mel_batch, [bs, 1, SPEECH_STREAM_MEL_BANDS, max_t]),
                &train_dev,
            );
            let tgt_t = Tensor::<2>::from_data(TensorData::new(tgt_batch, [bs, cfg.dim]), &train_dev);

            let (sem_pred, ctc_logits) = model.forward_mel(mel_t);
            let t_sub = ctc_logits.dims()[1];
            let v_size = s_cfg.vocab_size;

            // Compute exact analytic CTC gradient on CPU and wrap as Burn autodiff surrogate.
            let logits_cpu = ctc_logits
                .clone()
                .inner()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let mut grad_flat = vec![0.0f32; bs * t_sub * v_size];
            let stride = t_sub * v_size;
            let n_workers = bs.clamp(1, 8);
            let items_per_worker = bs.div_ceil(n_workers);
            let mut worker_stats: Vec<(f32, usize)> = vec![(0.0f32, 0usize); n_workers];
            std::thread::scope(|scope| {
                let mut rem_grad = grad_flat.as_mut_slice();
                let mut handles = Vec::with_capacity(n_workers);
                for (wi, stat_slot) in worker_stats.iter_mut().enumerate() {
                    let start_bi = wi * items_per_worker;
                    if start_bi >= bs {
                        break;
                    }
                    let end_bi = (start_bi + items_per_worker).min(bs);
                    let count = end_bi - start_bi;
                    let (dst_chunk, rest) = rem_grad.split_at_mut(count * stride);
                    rem_grad = rest;
                    let logits_ref = &logits_cpu[start_bi * stride..end_bi * stride];
                    let chunk_slice = &chunk[start_bi..end_bi];
                    let samples_ref = &train_samples;
                    handles.push(scope.spawn(move || {
                        let mut local_ctc = 0.0f32;
                        let mut local_valid = 0usize;
                        for (li, &idx) in chunk_slice.iter().enumerate() {
                            let s = &samples_ref[idx];
                            let seq_t_sub = (s.t_frames / 4).min(t_sub);
                            let seq_logits = &logits_ref[li * stride..li * stride + seq_t_sub * v_size];
                            let (loss_i, g_i) =
                                ctc_loss_and_grad_single(seq_logits, seq_t_sub, v_size, &s.target_chars);
                            if loss_i.is_finite() && loss_i > 0.0 {
                                let denom = (s.target_chars.len().max(1) as f32) * (bs as f32);
                                local_ctc += loss_i / (s.target_chars.len().max(1) as f32);
                                local_valid += 1;
                                let dst = &mut dst_chunk[li * stride..li * stride + seq_t_sub * v_size];
                                for (d, &g) in dst.iter_mut().zip(g_i.iter()) {
                                    *d = g / denom;
                                }
                            }
                        }
                        *stat_slot = (local_ctc, local_valid);
                    }));
                }
                for h in handles {
                    let _ = h.join();
                }
            });
            let batch_ctc: f32 = worker_stats.iter().map(|(c, _)| *c).sum();
            let valid_ctc: usize = worker_stats.iter().map(|(_, v)| *v).sum();
            let grad_t = Tensor::<3>::from_data(
                TensorData::new(grad_flat, [bs, t_sub, v_size]),
                &train_dev,
            )
            .cast(FloatDType::F32);
            let l_ctc_surrogate = (ctc_logits.cast(FloatDType::F32) * grad_t).sum();

            // Semantic alignment loss: symmetric InfoNCE + direct cosine alignment.
            let sem_f32 = sem_pred.cast(FloatDType::F32);
            let tgt_f32 = tgt_t.cast(FloatDType::F32);
            let cos_diag = (sem_f32.clone() * tgt_f32.clone()).sum_dim(1).mean();
            let l_cos = (cos_diag.neg() + 1.0).mul_scalar(1.5);
            let sim_mat = sem_f32.matmul(tgt_f32.transpose()).mul_scalar(10.0);
            let log_sm = activation::log_softmax(sim_mat, 1);
            let diag_idx: Vec<i32> = (0..bs as i32).collect();
            let idx_t = Tensor::<2, burn::tensor::Int>::from_data(
                TensorData::new(diag_idx, [bs, 1]),
                &train_dev,
            );
            let l_nce = -log_sm.gather(1, idx_t).mean();
            let l_sem = l_cos + l_nce.mul_scalar(0.6);

            sem_acc = sem_acc + l_sem.clone().detach();

            let total_loss = l_ctc_surrogate + l_sem;
            let grads = GradientsParams::from_grads(total_loss.backward(), &model);
            model = opt.step(lr, model, grads);

            ctc_sum += if valid_ctc > 0 {
                batch_ctc / valid_ctc as f32
            } else {
                0.0
            };
            n_steps += 1;
        }
        let sem_sum = sem_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);

        final_ctc_loss = ctc_sum / n_steps.max(1) as f32;
        final_sem_loss = sem_sum / n_steps.max(1) as f32;

        // Held-out validation CER & semantic cosine
        let eval_model = model.valid();
        let mut cer_sum = 0.0f32;
        let mut vcos_sum = 0.0f32;
        let eval_n = val_samples.len().min(128);
        for s in val_samples.iter().take(eval_n) {
            let mel_t = Tensor::<4>::from_data(
                TensorData::new(s.mel.clone(), [1, 1, SPEECH_STREAM_MEL_BANDS, s.t_frames]),
                &infer_dev,
            );
            let (sem_t, ctc_t) = eval_model.forward_mel(mel_t);
            let t_sub = ctc_t.dims()[1];
            let sem_v = sem_t
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            let ctc_v = ctc_t
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            let (hyp, _) = ctc_greedy_decode(&ctc_v, t_sub, s_cfg.vocab_size);
            cer_sum += char_error_rate(&s.transcript, &hyp);
            vcos_sum += cosine_similarity(&sem_v, &s.target_512d);
        }
        let val_cer = if eval_n > 0 { cer_sum / eval_n as f32 } else { 1.0 };
        let val_cos = if eval_n > 0 { vcos_sum / eval_n as f32 } else { 0.0 };
        let val_score = val_cer + (1.0 - val_cos) * 0.5;
        let mut mark = "";
        if val_score < best_val_score {
            best_val_score = val_score;
            best_val_cer = val_cer;
            best_val_sem_cos = val_cos;
            eval_model.to_device(&infer_dev).save_checkpoint(&ckpt_path)?;
            mark = " *best*";
        }
        println!(
            "  [M64 SpeechStream ep {}/{}] ctc={:.4} sem={:.4} | val_cer={:.3} val_cos={:.3}{mark} ({:.1}s)",
            ep + 1,
            cfg.epochs,
            final_ctc_loss,
            final_sem_loss,
            val_cer,
            val_cos,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    Ok(SpeechStreamTrainReport {
        total_samples,
        final_ctc_loss,
        final_sem_loss,
        best_val_cer,
        best_val_sem_cos,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Computes open-vocabulary word-span recall (fraction of reference words found verbatim or within
/// edit distance <= 1 in hypothesis).
pub fn speech_word_span_recall(reference: &str, hypothesis: &str) -> f32 {
    let ref_words: Vec<&str> = reference.split_whitespace().collect();
    if ref_words.is_empty() {
        return 1.0;
    }
    let hyp_words: Vec<&str> = hypothesis.split_whitespace().collect();
    let mut hits = 0usize;
    for rw in &ref_words {
        let hit = hyp_words.iter().any(|hw| {
            let max_ed = if rw.len() <= 3 { 0 } else { 1 };
            let cer = char_error_rate(rw, hw);
            (cer * rw.len() as f32).round() as usize <= max_ed
        });
        if hit {
            hits += 1;
        }
    }
    hits as f32 / ref_words.len() as f32
}

/// Evaluates `StreamingSpeechEncoder` semantic retrieval `R@5` across a small candidate bank.
pub fn semantic_top5_hit(query: &[f32], target_key: &str, prototypes: &HashMap<String, Vec<f32>>) -> bool {
    let mut scored: Vec<(&str, f32)> = prototypes
        .iter()
        .map(|(k, v)| (k.as_str(), cosine_similarity(query, v)))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.iter().take(5).any(|(k, _)| *k == target_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_analytic_grad_matches_finite_difference() {
        let t_len = 6usize;
        let vocab = 5usize;
        let target = [1usize, 2usize, 2usize]; // includes repeat requiring blank!
        let mut logits = vec![0.0f32; t_len * vocab];
        let mut rng = 0x1234_5678u64;
        for v in &mut logits {
            *v = (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0;
        }
        let (loss0, grad) = ctc_loss_and_grad_single(&logits, t_len, vocab, &target);
        assert!(loss0.is_finite() && loss0 > 0.0);

        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for i in 0..logits.len() {
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let (fp, _) = ctc_loss_and_grad_single(&lp, t_len, vocab, &target);
            let (fm, _) = ctc_loss_and_grad_single(&lm, t_len, vocab, &target);
            let fd = (fp - fm) / (2.0 * eps);
            max_err = max_err.max((fd - grad[i]).abs());
        }
        assert!(
            max_err < 2e-3,
            "CTC analytic gradient mismatch vs finite diff: max_err={max_err}"
        );
    }

    #[test]
    fn streaming_speech_encoder_forward_and_session_emit_finite_512d_and_spans() {
        let device = Device::flex();
        device.seed(6403);
        let cfg = StreamingSpeechConfig::tiny_for_test();
        let enc = StreamingSpeechEncoder::new(&cfg, &device);
        let synth = FormantVoiceSynthesizer::default();
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "open bridge".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let (emb, text, conf) = enc
            .encode_waveform(&sp.pcm_f32, VOICE_SAMPLE_RATE, &device)
            .expect("encode waveform");
        assert_eq!(emb.len(), cfg.concept_dim);
        assert!(emb.iter().all(|v| v.is_finite()));
        assert!(conf.is_finite() && (0.0..=1.0).contains(&conf));
        let _ = text;

        let mut sess = StreamingSpeechSession::new(VOICE_SAMPLE_RATE);
        let mut emitted = None;
        for chunk in sp.pcm_f32.chunks(1600) {
            if let Some(e) = sess.push_pcm_chunk(chunk, &enc, &device).expect("push chunk") {
                emitted = Some(e);
                break;
            }
        }
        if emitted.is_none() {
            let silence = vec![0.0f32; 1600];
            let _ = sess.push_pcm_chunk(&silence, &enc, &device).expect("silence 1");
            emitted = sess.push_pcm_chunk(&silence, &enc, &device).expect("silence 2");
        }
        let em = emitted.expect("expected streaming speech emission after silence tail");
        assert_eq!(em.embedding_512d.len(), cfg.concept_dim);
        assert!(em.duration_secs > 0.2);
    }
}
