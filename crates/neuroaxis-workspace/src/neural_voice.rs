//! Compact Neural Flow-Matching Voice Synthesis (`M64`, `R-099`, `R-138`–`R-141`).
//!
//! Pure-Rust `burn` `~8.2M`-parameter neural speech synthesis stack with automatic zero-VRAM
//! failover to pure-Rust Klatt (`FormantVoiceSynthesizer`, `M45`):
//! 1. **`VoiceCfmModel` (`~4.4M`, `voice_cfm_16k.bpk`):** `Matcha-TTS` (`R-138`) Optimal-Transport
//!    Conditional Flow Matching (`OT-CFM`) acoustic mel synthesizer with `F5-TTS` (`R-139`) Sway
//!    Sampling (`6` Euler ODE steps), conditioned on `AffectSnapshot`, `DiscourseIntent`,
//!    `LanguageTag`, and Plane-3 `AcousticDetailEntry` timbre cues.
//! 2. **`VoiceVocosModel` (`~3.8M`, `voice_vocos_16k.bpk`):** `Vocos` (`R-140`, Siuzdak ICLR 2024)
//!    ConvNeXt Fourier-domain vocoder predicting `(log_mag, cos_phase, sin_phase)` directly for
//!    exact `16 kHz` Hann-windowed overlap-add `iSTFT` waveform synthesis (`0` checkerboard
//!    artifacts, `10×` faster than time-domain GAN vocoders).

use std::f32::consts::PI;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{FloatDType, Int, TensorData, activation};
use neuroaxis_core::{AffectSnapshot, LanguageTag};
use neuroaxis_grounding::{VocoderOptimizerKind, save_module_checkpoint_fp32};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::perceptual::{hz_to_mel, mel_to_hz, read_wav_mono};
use crate::speech_decoder::DiscourseIntent;
use crate::speech_stream::{M64_SPEECH_HOLDOUT_PHRASES, load_speechcmd_split_files};
use crate::voice_synth::{
    FormantVoiceSynthesizer, SynthesizedSpeech, VOICE_SAMPLE_RATE, VoiceProsodyConfig,
    VoiceSynthesisRequest,
};

pub const VOICE_FFT_SIZE: usize = 512;
pub const VOICE_N_BINS: usize = VOICE_FFT_SIZE / 2 + 1; // 257
pub const VOICE_HOP_SIZE: usize = 160; // 10 ms @ 16 kHz
pub const VOICE_MEL_BANDS: usize = 40;
pub const VOICE_CHAR_VOCAB: usize = 64;
pub const VOICE_COND_DIM: usize = 16;
pub const VOICE_MAX_MEL_FRAMES: usize = 160; // 1.60 s per synthesis chunk

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_standard_normal(state: &mut u64) -> f32 {
    let u1 = (((splitmix64_next(state) >> 40) as f32) / ((1u32 << 24) as f32)).clamp(1e-6, 1.0 - 1e-6);
    let u2 = ((splitmix64_next(state) >> 40) as f32) / ((1u32 << 24) as f32);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse = false`) or IFFT (`inverse = true`).
pub fn fft_radix2_complex_inplace(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    if n <= 1 || !n.is_power_of_two() || im.len() != n {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            let half = len / 2;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let vr = re[start + k + half];
                let vi = im[start + k + half];
                let v_re = vr * w_re - vi * w_im;
                let v_im = vr * w_im + vi * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f32);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

fn periodic_hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (n as f32)).cos()))
        .collect()
}

/// Builds the `[VOICE_MEL_BANDS, VOICE_N_BINS]` triangular mel filterbank matrix (`16 kHz`).
pub fn build_mel_filterbank_40x257() -> Vec<f32> {
    let mel_lo = hz_to_mel(60.0);
    let mel_hi = hz_to_mel((VOICE_SAMPLE_RATE as f32) * 0.48);
    let mut edges = Vec::with_capacity(VOICE_MEL_BANDS + 2);
    for m in 0..=(VOICE_MEL_BANDS + 1) {
        let frac = m as f32 / (VOICE_MEL_BANDS + 1) as f32;
        let hz = mel_to_hz(mel_lo + frac * (mel_hi - mel_lo));
        let bin = ((hz / (VOICE_SAMPLE_RATE as f32)) * (VOICE_FFT_SIZE as f32))
            .round()
            .clamp(0.0, (VOICE_N_BINS - 1) as f32) as usize;
        edges.push(bin);
    }
    let mut mat = vec![0.0f32; VOICE_MEL_BANDS * VOICE_N_BINS];
    for m in 0..VOICE_MEL_BANDS {
        let lo = edges[m];
        let mid = edges[m + 1].max(lo + 1);
        let hi = edges[m + 2].max(mid + 1).min(VOICE_N_BINS - 1);
        for k in lo..=hi {
            let w = if k <= mid {
                (k - lo) as f32 / (mid - lo).max(1) as f32
            } else {
                (hi - k) as f32 / (hi - mid).max(1) as f32
            };
            mat[m * VOICE_N_BINS + k] = w.max(0.0);
        }
    }
    mat
}

/// Forward STFT returning `(log_mag [T, 257], cos_p [T, 257], sin_p [T, 257], mel [T, 40], t_frames)`.
pub fn stft_features_16khz(
    pcm: &[f32],
    max_frames: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize) {
    let win = periodic_hann_window(VOICE_FFT_SIZE);
    let mel_fb = build_mel_filterbank_40x257();
    let n_frames = if pcm.len() <= VOICE_FFT_SIZE {
        1
    } else {
        ((pcm.len() - VOICE_FFT_SIZE) / VOICE_HOP_SIZE + 1).min(max_frames)
    };
    let mut log_mag = vec![0.0f32; n_frames * VOICE_N_BINS];
    let mut cos_p = vec![1.0f32; n_frames * VOICE_N_BINS];
    let mut sin_p = vec![0.0f32; n_frames * VOICE_N_BINS];
    let mut mel = vec![0.0f32; n_frames * VOICE_MEL_BANDS];

    let mut re = vec![0.0f32; VOICE_FFT_SIZE];
    let mut im = vec![0.0f32; VOICE_FFT_SIZE];
    let mut mag_sq = vec![0.0f32; VOICE_N_BINS];
    for t in 0..n_frames {
        let start = t * VOICE_HOP_SIZE;
        for i in 0..VOICE_FFT_SIZE {
            re[i] = pcm.get(start + i).copied().unwrap_or(0.0) * win[i];
            im[i] = 0.0;
        }
        fft_radix2_complex_inplace(&mut re, &mut im, false);
        for k in 0..VOICE_N_BINS {
            let m2 = re[k] * re[k] + im[k] * im[k];
            let m = m2.sqrt();
            mag_sq[k] = m2;
            log_mag[t * VOICE_N_BINS + k] = (m + 1e-5).ln().clamp(-10.0, 5.0);
            if m > 1e-6 {
                cos_p[t * VOICE_N_BINS + k] = re[k] / m;
                sin_p[t * VOICE_N_BINS + k] = im[k] / m;
            }
        }
        for m in 0..VOICE_MEL_BANDS {
            let row = &mel_fb[m * VOICE_N_BINS..(m + 1) * VOICE_N_BINS];
            let mut e = 0.0f32;
            for k in 0..VOICE_N_BINS {
                e += row[k] * mag_sq[k];
            }
            mel[t * VOICE_MEL_BANDS + m] = (e + 1e-6).ln().clamp(-10.0, 5.0);
        }
    }
    (log_mag, cos_p, sin_p, mel, n_frames)
}

/// Exact inverse STFT (`Vocos` `R-140` waveform synthesis): reconstructs `16 kHz` mono PCM from
/// `[t_frames, 257]` `(log_mag, cos_p, sin_p)` via conjugate-symmetric radix-2 IFFT + Hann OLA.
pub fn istft_16khz(log_mag: &[f32], cos_p: &[f32], sin_p: &[f32], t_frames: usize) -> Vec<f32> {
    if t_frames == 0 {
        return Vec::new();
    }
    let win = periodic_hann_window(VOICE_FFT_SIZE);
    let out_len = (t_frames - 1) * VOICE_HOP_SIZE + VOICE_FFT_SIZE;
    let mut out = vec![0.0f32; out_len];
    let mut win_sq = vec![0.0f32; out_len];

    let mut re = vec![0.0f32; VOICE_FFT_SIZE];
    let mut im = vec![0.0f32; VOICE_FFT_SIZE];
    for t in 0..t_frames {
        let base = t * VOICE_N_BINS;
        for k in 0..VOICE_N_BINS {
            let m = (log_mag[base + k].clamp(-10.0, 6.0)).exp();
            let cp = cos_p[base + k];
            let sp = sin_p[base + k];
            let norm = (cp * cp + sp * sp).sqrt().max(1e-6);
            re[k] = m * (cp / norm);
            im[k] = m * (sp / norm);
        }
        // Conjugate symmetry for real-valued time-domain signal.
        for k in 1..(VOICE_FFT_SIZE / 2) {
            re[VOICE_FFT_SIZE - k] = re[k];
            im[VOICE_FFT_SIZE - k] = -im[k];
        }
        im[0] = 0.0;
        im[VOICE_FFT_SIZE / 2] = 0.0;

        fft_radix2_complex_inplace(&mut re, &mut im, true);
        let start = t * VOICE_HOP_SIZE;
        for i in 0..VOICE_FFT_SIZE {
            let w = win[i];
            out[start + i] += re[i] * w;
            win_sq[start + i] += w * w;
        }
    }
    for i in 0..out_len {
        if win_sq[i] > 1e-4 {
            out[i] /= win_sq[i];
        }
        if !out[i].is_finite() {
            out[i] = 0.0;
        }
    }
    out
}

/// Computes Mel-Cepstral Distortion proxy (`MCD` in dB ↓) and STFT Spectral Convergence (`SC` ↓)
/// between a reference waveform and synthesized waveform of arbitrary length (aligned over overlap).
pub fn compute_voice_acoustic_metrics(ref_pcm: &[f32], syn_pcm: &[f32]) -> (f32, f32) {
    let (lm_r, _, _, mel_r, tr) = stft_features_16khz(ref_pcm, VOICE_MAX_MEL_FRAMES);
    let (lm_s, _, _, mel_s, ts) = stft_features_16khz(syn_pcm, VOICE_MAX_MEL_FRAMES);
    let t_min = tr.min(ts).max(1);

    // Frame-level Mel L2 distance scaled to dB (standard MCD scaling factor `10 / ln(10) * sqrt(2)`).
    let mut mel_dist_sum = 0.0f64;
    for t in 0..t_min {
        let mut sq = 0.0f64;
        for m in 0..VOICE_MEL_BANDS {
            let diff = (mel_r[t * VOICE_MEL_BANDS + m] - mel_s[t * VOICE_MEL_BANDS + m]) as f64;
            sq += diff * diff;
        }
        mel_dist_sum += (sq / VOICE_MEL_BANDS as f64).sqrt();
    }
    let mcd_db = ((mel_dist_sum / t_min as f64) * 4.342944819) as f32;

    // STFT magnitude Spectral Convergence `|| |S_ref| - |S_syn| ||_F / || |S_ref| ||_F`.
    let mut num_sq = 0.0f64;
    let mut den_sq = 0.0f64;
    for t in 0..t_min {
        for k in 0..VOICE_N_BINS {
            let mr = (lm_r[t * VOICE_N_BINS + k].clamp(-10.0, 6.0)).exp() as f64;
            let ms = (lm_s[t * VOICE_N_BINS + k].clamp(-10.0, 6.0)).exp() as f64;
            let d = mr - ms;
            num_sq += d * d;
            den_sq += mr * mr;
        }
    }
    let sc = (num_sq.sqrt() / den_sq.sqrt().max(1e-6)).min(2.0) as f32;
    (mcd_db, sc)
}

/// Encodes text into compact character/phoneme IDs (`0..VOICE_CHAR_VOCAB`).
pub fn encode_voice_chars(text: &str) -> Vec<i32> {
    let mut ids = Vec::with_capacity(text.len().min(96));
    for ch in text.to_lowercase().chars().take(96) {
        let id = match ch {
            'a'..='z' => 1 + (ch as u32 - 'a' as u32) as i32,
            '0'..='9' => 27 + (ch as u32 - '0' as u32) as i32,
            ' ' => 37,
            '.' => 38,
            '?' => 39,
            '!' => 40,
            ',' => 41,
            '-' => 42,
            'á' | 'à' | 'â' | 'ã' => 43,
            'é' | 'ê' => 44,
            'í' => 45,
            'ó' | 'ô' | 'õ' => 46,
            'ú' => 47,
            'ç' => 48,
            _ => 37,
        };
        ids.push(id.clamp(0, (VOICE_CHAR_VOCAB - 1) as i32));
    }
    if ids.is_empty() {
        ids.push(37);
    }
    ids
}

/// Builds the `[VOICE_COND_DIM]` conditioning vector from `VoiceSynthesisRequest`.
pub fn build_voice_cond_vec(req: &VoiceSynthesisRequest) -> [f32; VOICE_COND_DIM] {
    let mut out = [0.0f32; VOICE_COND_DIM];
    if req.lang.as_str().eq_ignore_ascii_case("pt") {
        out[1] = 1.0;
    } else if req.lang.as_str().eq_ignore_ascii_case("de") {
        out[2] = 1.0;
    } else {
        out[0] = 1.0;
    }
    let intent_idx = match req.intent {
        DiscourseIntent::CuriosityQuestion => 4,
        DiscourseIntent::RelationalAssertion => 5,
        DiscourseIntent::ProvisionalHypothesis => 6,
        DiscourseIntent::UncertainNameless => 7,
        _ => 3,
    };
    out[intent_idx] = 1.0;
    out[8] = req.affect.valence.clamp(-1.0, 1.0);
    out[9] = req.affect.arousal_load.clamp(0.0, 1.0);
    out[10] = req.affect.joy.clamp(0.0, 1.0);
    out[11] = req.affect.pain.clamp(0.0, 1.0);
    out[12] = req.affect.overload_pain.clamp(0.0, 1.0);
    if let Some(ref d) = req.detail_anchor {
        out[13] = 1.0;
        out[14] = d.azimuth_est.clamp(-1.0, 1.0);
        let mean_e = if d.fine_log_mel.is_empty() {
            0.0
        } else {
            (d.fine_log_mel.iter().sum::<f32>() / d.fine_log_mel.len() as f32).clamp(-4.0, 4.0) / 4.0
        };
        out[15] = mean_e;
    }
    out
}

/// ConvNeXt1d block implemented via battle-tested `Conv2d [1, k]` (`Vocos` `R-140`).
#[derive(Module, Debug)]
struct VocosConvNeXtBlock {
    conv: Conv2d,
    norm: LayerNorm,
    pw1: Linear,
    pw2: Linear,
    d_model: usize,
}

impl VocosConvNeXtBlock {
    fn new(d_model: usize, d_ff: usize, kernel: usize, device: &Device) -> Self {
        Self {
            conv: Conv2dConfig::new([d_model, d_model], [1, kernel])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            norm: LayerNormConfig::new(d_model).init(device),
            pw1: LinearConfig::new(d_model, d_ff).init(device),
            pw2: LinearConfig::new(d_ff, d_model).init(device),
            d_model,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let c_in = x.clone().swap_dims(1, 2).reshape([b, d, 1, t]);
        let c_out = self.conv.forward(c_in).reshape([b, d, t]).swap_dims(1, 2);
        let h = self.pw2.forward(activation::gelu(self.pw1.forward(self.norm.forward(c_out))));
        x + h.mul_scalar(0.5)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceVocosConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
}

impl Default for VoiceVocosConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            d_ff: 768,
            n_layers: 6,
        }
    }
}

impl VoiceVocosConfig {
    pub fn tiny_for_test() -> Self {
        Self {
            d_model: 64,
            d_ff: 128,
            n_layers: 2,
        }
    }
}

/// `Vocos` (`R-140`) ConvNeXt Fourier-domain neural vocoder (`~3.8M` params):
/// maps `[B, T, 40]` log-mel spectrograms -> `(log_mag [B, T, 257], cos_p [B, T, 257], sin_p [B, T, 257])`.
#[derive(Module, Debug)]
pub struct VoiceVocosModel {
    in_proj: Linear,
    in_norm: LayerNorm,
    blocks: Vec<VocosConvNeXtBlock>,
    out_norm: LayerNorm,
    head_mag: Linear,
    head_cos: Linear,
    head_sin: Linear,
}

impl VoiceVocosModel {
    pub fn new(cfg: &VoiceVocosConfig, device: &Device) -> Self {
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(VocosConvNeXtBlock::new(cfg.d_model, cfg.d_ff, 7, device));
        }
        Self {
            in_proj: LinearConfig::new(VOICE_MEL_BANDS, cfg.d_model).init(device),
            in_norm: LayerNormConfig::new(cfg.d_model).init(device),
            blocks,
            out_norm: LayerNormConfig::new(cfg.d_model).init(device),
            head_mag: LinearConfig::new(cfg.d_model, VOICE_N_BINS).init(device),
            head_cos: LinearConfig::new(cfg.d_model, VOICE_N_BINS).init(device),
            head_sin: LinearConfig::new(cfg.d_model, VOICE_N_BINS).init(device),
        }
    }

    pub fn forward(&self, mel: Tensor<3>) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let mut h = self.in_norm.forward(self.in_proj.forward(mel));
        for blk in &self.blocks {
            h = blk.forward(h);
        }
        let h = self.out_norm.forward(h);
        let log_mag = self.head_mag.forward(h.clone());
        let raw_c = self.head_cos.forward(h.clone());
        let raw_s = self.head_sin.forward(h);
        let norm = (raw_c.clone().powf_scalar(2.0) + raw_s.clone().powf_scalar(2.0) + 1e-6).sqrt();
        (log_mag, raw_c / norm.clone(), raw_s / norm)
    }

    pub fn vocode_mel_to_pcm(&self, mel_tf: &[f32], t_frames: usize, device: &Device) -> Result<Vec<f32>, WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let mel_t = Tensor::<3>::from_data(
            TensorData::new(mel_tf.to_vec(), [1, t_frames, VOICE_MEL_BANDS]),
            &infer_dev,
        );
        let (lm_t, c_t, s_t) = self.forward(mel_t);
        let lm = lm_t.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let cp = c_t.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let sp = s_t.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        Ok(istft_16khz(&lm, &cp, &sp, t_frames))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceCfmConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_enc_layers: usize,
    pub n_flow_layers: usize,
}

impl Default for VoiceCfmConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            d_ff: 768,
            n_enc_layers: 3,
            n_flow_layers: 4,
        }
    }
}

impl VoiceCfmConfig {
    pub fn tiny_for_test() -> Self {
        Self {
            d_model: 64,
            d_ff: 128,
            n_enc_layers: 1,
            n_flow_layers: 2,
        }
    }
}

fn sinusoidal_flow_t(t_vals: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; t_vals.len() * dim];
    for (bi, &t) in t_vals.iter().enumerate() {
        let off = bi * dim;
        for j in 0..half {
            let freq = (-(j as f32) * (10_000.0f32).ln() / (half.max(1) as f32)).exp();
            let a = t * 100.0 * freq;
            out[off + 2 * j] = a.sin();
            out[off + 2 * j + 1] = a.cos();
        }
    }
    out
}

/// `Matcha-TTS` (`R-138`) OT-CFM acoustic mel synthesizer (`~4.4M` params, `voice_cfm_16k.bpk`).
#[derive(Module, Debug)]
pub struct VoiceCfmModel {
    char_embed: Embedding,
    cond_proj: Linear,
    enc_blocks: Vec<VocosConvNeXtBlock>,
    prior_mel_head: Linear,
    dur_head: Linear,
    x_in_proj: Linear,
    t_fc1: Linear,
    t_fc2: Linear,
    flow_blocks: Vec<VocosConvNeXtBlock>,
    flow_norm: LayerNorm,
    vel_head: Linear,
    d_model: usize,
}

impl VoiceCfmModel {
    pub fn new(cfg: &VoiceCfmConfig, device: &Device) -> Self {
        let mut enc_blocks = Vec::with_capacity(cfg.n_enc_layers);
        for _ in 0..cfg.n_enc_layers {
            enc_blocks.push(VocosConvNeXtBlock::new(cfg.d_model, cfg.d_ff, 5, device));
        }
        let mut flow_blocks = Vec::with_capacity(cfg.n_flow_layers);
        for _ in 0..cfg.n_flow_layers {
            flow_blocks.push(VocosConvNeXtBlock::new(cfg.d_model, cfg.d_ff, 5, device));
        }
        Self {
            char_embed: EmbeddingConfig::new(VOICE_CHAR_VOCAB, cfg.d_model).init(device),
            cond_proj: LinearConfig::new(VOICE_COND_DIM, cfg.d_model).init(device),
            enc_blocks,
            prior_mel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            dur_head: LinearConfig::new(cfg.d_model, 1).init(device),
            x_in_proj: LinearConfig::new(VOICE_MEL_BANDS, cfg.d_model).init(device),
            t_fc1: LinearConfig::new(64, cfg.d_model).init(device),
            t_fc2: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            flow_blocks,
            flow_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            d_model: cfg.d_model,
        }
    }

    /// Encodes frame-aligned character IDs `[B, T]` + prosody conditioning `[B, 16]` into
    /// `(h_cond [B, T, d], prior_mel [B, T, 40], pred_dur [B, T])`.
    pub fn encode_aligned(&self, frame_char_ids: Tensor<2, Int>, cond: Tensor<2>) -> (Tensor<3>, Tensor<3>, Tensor<2>) {
        let [b, _t] = frame_char_ids.dims();
        let c = self.cond_proj.forward(cond).reshape([b, 1, self.d_model]);
        let mut h = self.char_embed.forward(frame_char_ids) + c;
        for blk in &self.enc_blocks {
            h = blk.forward(h);
        }
        let prior = self.prior_mel_head.forward(h.clone());
        let dur = activation::softplus(self.dur_head.forward(h.clone()).reshape([b, _t]), 1.0);
        (h, prior, dur)
    }

    /// Predicts OT-CFM velocity field `v_theta(x_t, t | h_cond)` -> `[B, T, 40]`.
    pub fn predict_velocity(&self, x_t: Tensor<3>, h_cond: &Tensor<3>, t_vals: &[f32]) -> Tensor<3> {
        let [b, _t, _f] = x_t.dims();
        let device = x_t.device();
        let t_sin = sinusoidal_flow_t(t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .t_fc2
            .forward(activation::gelu(self.t_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);
        let mut h = self.x_in_proj.forward(x_t) + h_cond.clone() + t_emb;
        for blk in &self.flow_blocks {
            h = blk.forward(h);
        }
        self.vel_head.forward(self.flow_norm.forward(h))
    }

    /// Synthesizes a `[t_frames, 40]` log-mel spectrogram via `n_steps` `F5-TTS` (`R-139`)
    /// Sway-sampled Euler ODE steps (`s = -0.5`) from `Matcha-TTS` (`R-138`) OT-CFM.
    pub fn sample_mel_sway(
        &self,
        char_ids: &[i32],
        cond: &[f32; VOICE_COND_DIM],
        t_frames: usize,
        n_steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let t_len = t_frames.clamp(16, VOICE_MAX_MEL_FRAMES);
        let mut aligned = Vec::with_capacity(t_len);
        for ti in 0..t_len {
            let ci = (ti * char_ids.len()) / t_len;
            aligned.push(char_ids[ci.min(char_ids.len() - 1)]);
        }
        let ids_t = Tensor::<2, Int>::from_data(TensorData::new(aligned, [1, t_len]), &infer_dev);
        let cond_t = Tensor::<2>::from_data(TensorData::new(cond.to_vec(), [1, VOICE_COND_DIM]), &infer_dev);
        let (h_cond, _prior_mel, _) = self.encode_aligned(ids_t, cond_t);

        let mut rng = seed ^ 0xCF14_6403;
        let noise: Vec<f32> = (0..(t_len * VOICE_MEL_BANDS))
            .map(|_| next_standard_normal(&mut rng) * 0.667)
            .collect();
        // Exact OT-CFM parity with Stage-2 training (`x_0 ~ N(0, 0.667^2 I)` at `t = 0`).
        let mut x = Tensor::<3>::from_data(
            TensorData::new(noise, [1, t_len, VOICE_MEL_BANDS]),
            &infer_dev,
        );

        let steps = n_steps.clamp(2, 16);
        let s_sway = -0.5f32;
        let sway = |u: f32| -> f32 { (u + s_sway * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0) };
        for k in 0..steps {
            let t0 = sway(k as f32 / steps as f32);
            let t1 = sway((k + 1) as f32 / steps as f32);
            let dt = (t1 - t0).max(1e-4);
            let v = self.predict_velocity(x.clone(), &h_cond, &[t0]);
            x = x + v.mul_scalar(dt);
        }
        let mut out = x
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for v in &mut out {
            *v = v.clamp(-10.0, 5.0);
        }
        Ok(out)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Unified neural Flow-Matching (`Matcha-TTS + Vocos`) voice synthesizer with automatic zero-VRAM
/// failover to pure-Rust Klatt (`FormantVoiceSynthesizer`, `M45`).
pub struct NeuralVoiceSynthesizer {
    cfm: Option<VoiceCfmModel>,
    vocos: Option<VoiceVocosModel>,
    device: Device,
    klatt_fallback: FormantVoiceSynthesizer,
    ode_steps: usize,
}

impl NeuralVoiceSynthesizer {
    /// Zero-VRAM Klatt-only instance (used when neural checkpoints are not loaded).
    pub fn klatt_only(cfg: VoiceProsodyConfig) -> Self {
        Self {
            cfm: None,
            vocos: None,
            device: Device::flex(),
            klatt_fallback: FormantVoiceSynthesizer::new(cfg),
            ode_steps: 6,
        }
    }

    /// Attempts to load `voice_cfm_16k.bpk` and `voice_vocos_16k.bpk` from `ckpt_dir`,
    /// seamlessly falling back to zero-VRAM Klatt if either file is absent.
    pub fn load_or_fallback(cfg: VoiceProsodyConfig, ckpt_dir: &Path, device: Device) -> Self {
        let infer_dev = device.without_autodiff();
        let cfm_path = ckpt_dir.join("voice_cfm_16k.bpk");
        let vocos_path = ckpt_dir.join("voice_vocos_16k.bpk");
        if cfm_path.is_file() && vocos_path.is_file() {
            let cfm_res = VoiceCfmModel::new(&VoiceCfmConfig::default(), &infer_dev)
                .load_checkpoint(&cfm_path);
            let vocos_res = VoiceVocosModel::new(&VoiceVocosConfig::default(), &infer_dev)
                .load_checkpoint(&vocos_path);
            if let (Ok(cfm), Ok(vocos)) = (cfm_res, vocos_res) {
                return Self {
                    cfm: Some(cfm),
                    vocos: Some(vocos),
                    device: infer_dev,
                    klatt_fallback: FormantVoiceSynthesizer::new(cfg),
                    ode_steps: 6,
                };
            }
        }
        Self::klatt_only(cfg)
    }

    pub fn is_neural_loaded(&self) -> bool {
        self.cfm.is_some() && self.vocos.is_some()
    }

    pub fn klatt_config(&self) -> &VoiceProsodyConfig {
        self.klatt_fallback.config()
    }

    /// Synthesizes `16 kHz` finite PCM speech using `Matcha-TTS OT-CFM + Vocos iSTFT` when loaded,
    /// failing over silently to Klatt `M45` if unloaded or non-finite. Strictly silent on Sleep.
    pub fn synthesize(&self, req: &VoiceSynthesisRequest) -> SynthesizedSpeech {
        if matches!(req.intent, DiscourseIntent::SleepConsolidation) || req.text.trim().is_empty() {
            return SynthesizedSpeech::silent();
        }
        // Compute prosody envelope via Klatt metadata (guarantees identical affect/intent F0 & rate).
        let klatt_ref = self.klatt_fallback.synthesize(req);
        let (Some(cfm), Some(vocos)) = (&self.cfm, &self.vocos) else {
            return klatt_ref;
        };

        let char_ids = encode_voice_chars(&req.text);
        let cond = build_voice_cond_vec(req);
        let rate_scale = klatt_ref.speaking_rate_scale.clamp(0.75, 1.30);
        let est_frames = (((char_ids.len() as f32) * 5.2 / rate_scale).round() as usize)
            .clamp(32, VOICE_MAX_MEL_FRAMES);
        let mut seed = 0x6403u64;
        for &c in &char_ids {
            seed = seed.wrapping_mul(131).wrapping_add(c as u64);
        }

        let Ok(mel) = cfm.sample_mel_sway(&char_ids, &cond, est_frames, self.ode_steps, seed, &self.device) else {
            return klatt_ref;
        };
        let Ok(mut pcm) = vocos.vocode_mel_to_pcm(&mel, est_frames, &self.device) else {
            return klatt_ref;
        };
        if pcm.is_empty() || !pcm.iter().all(|s| s.is_finite()) {
            return klatt_ref;
        }

        // Normalize peak cleanly into `[0.25, max_peak]` (never clip, never NaN).
        let raw_peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        if raw_peak < 1e-4 {
            return klatt_ref;
        }
        let target_peak = (self.klatt_fallback.config().energy * 0.95)
            .clamp(0.25, self.klatt_fallback.config().max_peak.min(0.95));
        let scale = target_peak / raw_peak;
        let mut peak_abs = 0.0f32;
        for s in &mut pcm {
            let v = (*s * scale).tanh() * target_peak;
            *s = v;
            peak_abs = peak_abs.max(v.abs());
        }
        let duration_secs = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
        SynthesizedSpeech {
            sample_rate: VOICE_SAMPLE_RATE,
            pcm_f32: pcm,
            duration_secs,
            mean_f0_hz: klatt_ref.mean_f0_hz,
            terminal_f0_hz: klatt_ref.terminal_f0_hz,
            speaking_rate_scale: klatt_ref.speaking_rate_scale,
            peak_abs,
            formant_shift_ratio: klatt_ref.formant_shift_ratio,
            phoneme_count: klatt_ref.phoneme_count,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NeuralVoiceTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub max_speechcmd_clips: usize,
    pub optimizer: VocoderOptimizerKind,
    pub seed: u64,
}

impl Default for NeuralVoiceTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 16,
            batch_size: 32,
            lr: 8.0e-4,
            max_speechcmd_clips: 2_800,
            optimizer: VocoderOptimizerKind::default(),
            seed: 6404,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NeuralVoiceTrainReport {
    pub num_clips: usize,
    pub best_vocos_loss: f32,
    pub best_cfm_loss: f32,
    pub val_mcd_db: f32,
    pub val_stft_sc: f32,
    pub elapsed_secs: f64,
}

struct VoiceTrainItem {
    mel: Vec<f32>,     // [T_FIXED * 40]
    log_mag: Vec<f32>, // [T_FIXED * 257]
    cos_p: Vec<f32>,   // [T_FIXED * 257]
    sin_p: Vec<f32>,   // [T_FIXED * 257]
    frame_chars: Vec<i32>,
    cond: [f32; VOICE_COND_DIM],
    raw_pcm: Vec<f32>,
    transcript: String,
}

/// Trains `VoiceVocosModel` (`voice_vocos_16k.bpk`) and `VoiceCfmModel` (`voice_cfm_16k.bpk`)
/// strictly on `SpeechCmd` train-split human speech (excluding `testing_list.txt` & `validation_list.txt`)
/// plus EN/PT prosody phrases (excluding `M64_SPEECH_HOLDOUT_PHRASES`).
pub fn train_neural_voice(
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &NeuralVoiceTrainConfig,
    device: &Device,
) -> Result<NeuralVoiceTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    const T_FIXED: usize = 80; // 0.80 s aligned training window

    let speech_root = datasets_root.join("speech_commands_v2");
    let wavs = load_speechcmd_split_files(&speech_root, false, 80);
    let mut items: Vec<VoiceTrainItem> = Vec::with_capacity(cfg.max_speechcmd_clips + 400);

    let pad_or_crop = |src: &[f32], t_src: usize, feat: usize, pad_val: f32| -> Vec<f32> {
        let mut dst = vec![pad_val; T_FIXED * feat];
        let copy_t = t_src.min(T_FIXED);
        dst[..copy_t * feat].copy_from_slice(&src[..copy_t * feat]);
        dst
    };

    for (word, path) in wavs.iter().take(cfg.max_speechcmd_clips) {
        let Ok((pcm, sr)) = read_wav_mono(path) else {
            continue;
        };
        if pcm.len() < 3_200 || sr != VOICE_SAMPLE_RATE {
            continue;
        }
        let (lm, cp, sp, mel, tf) = stft_features_16khz(&pcm, T_FIXED);
        let cids = encode_voice_chars(word);
        let mut fchars = Vec::with_capacity(T_FIXED);
        for ti in 0..T_FIXED {
            let ci = (ti * cids.len()) / T_FIXED;
            fchars.push(cids[ci.min(cids.len() - 1)]);
        }
        let req = VoiceSynthesisRequest {
            text: word.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        };
        items.push(VoiceTrainItem {
            mel: pad_or_crop(&mel, tf, VOICE_MEL_BANDS, -10.0),
            log_mag: pad_or_crop(&lm, tf, VOICE_N_BINS, -10.0),
            cos_p: pad_or_crop(&cp, tf, VOICE_N_BINS, 1.0),
            sin_p: pad_or_crop(&sp, tf, VOICE_N_BINS, 0.0),
            frame_chars: fchars,
            cond: build_voice_cond_vec(&req),
            raw_pcm: pcm,
            transcript: word.clone(),
        });
    }

    // Add EN/PT prosody phrases (excluding holdout phrases) so full sentences & PT accents work cleanly.
    let synth = FormantVoiceSynthesizer::default();
    let extra_phrases = [
        ("hello world", LanguageTag::en(), DiscourseIntent::RelationalAssertion),
        ("water is clear", LanguageTag::en(), DiscourseIntent::GroundedQaAnswer),
        ("where is it?", LanguageTag::en(), DiscourseIntent::CuriosityQuestion),
        ("system ready", LanguageTag::en(), DiscourseIntent::GroundedQaAnswer),
        ("olá tudo bem", LanguageTag::pt(), DiscourseIntent::RelationalAssertion),
        ("água limpa", LanguageTag::pt(), DiscourseIntent::GroundedQaAnswer),
        ("onde está?", LanguageTag::pt(), DiscourseIntent::CuriosityQuestion),
    ];
    for (phrase, lang, intent) in extra_phrases {
        if M64_SPEECH_HOLDOUT_PHRASES.contains(&phrase) {
            continue;
        }
        let req = VoiceSynthesisRequest {
            text: phrase.to_string(),
            lang,
            intent,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        };
        let sp_out = synth.synthesize(&req);
        let (lm, cp, sp, mel, tf) = stft_features_16khz(&sp_out.pcm_f32, T_FIXED);
        let cids = encode_voice_chars(phrase);
        let mut fchars = Vec::with_capacity(T_FIXED);
        for ti in 0..T_FIXED {
            let ci = (ti * cids.len()) / T_FIXED;
            fchars.push(cids[ci.min(cids.len() - 1)]);
        }
        items.push(VoiceTrainItem {
            mel: pad_or_crop(&mel, tf, VOICE_MEL_BANDS, -10.0),
            log_mag: pad_or_crop(&lm, tf, VOICE_N_BINS, -10.0),
            cos_p: pad_or_crop(&cp, tf, VOICE_N_BINS, 1.0),
            sin_p: pad_or_crop(&sp, tf, VOICE_N_BINS, 0.0),
            frame_chars: fchars,
            cond: build_voice_cond_vec(&req),
            raw_pcm: sp_out.pcm_f32,
            transcript: phrase.to_string(),
        });
    }

    if items.len() < cfg.batch_size * 2 {
        return Err(WorkspaceError::Store(format!(
            "insufficient neural voice training clips ({})",
            items.len()
        )));
    }
    let val_n = (items.len() / 16).clamp(16, 128);
    let train_n = items.len() - val_n;
    let bs = cfg.batch_size.max(8);
    let mut rng = cfg.seed ^ 0x70C0_6404;

    println!(
        "[M64 NeuralVoice] Stage 1 (Vocos) + Stage 2 (Matcha OT-CFM) | train={} val={} bs={} epochs={} optim={}",
        train_n,
        val_n,
        bs,
        cfg.epochs,
        cfg.optimizer.as_str()
    );

    // --- Stage 1: Train VoiceVocosModel (`voice_vocos_16k.bpk`) ---
    let vocos_path = ckpt_dir.join("voice_vocos_16k.bpk");
    let mut vocos = VoiceVocosModel::new(&VoiceVocosConfig::default(), &train_dev);
    let mut opt_v = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let mut best_vocos_loss = f32::INFINITY;
    let mut order: Vec<usize> = (0..train_n).collect();

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = cfg.lr * (0.08 + 0.92 * 0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / cfg.epochs.max(1) as f64).cos()));
        let mut loss_sum = 0.0f32;
        let mut n_st = 0usize;
        for chunk in order.chunks_exact(bs) {
            let mut m_flat = Vec::with_capacity(bs * T_FIXED * VOICE_MEL_BANDS);
            let mut lm_flat = Vec::with_capacity(bs * T_FIXED * VOICE_N_BINS);
            let mut cp_flat = Vec::with_capacity(bs * T_FIXED * VOICE_N_BINS);
            let mut sp_flat = Vec::with_capacity(bs * T_FIXED * VOICE_N_BINS);
            for &idx in chunk {
                m_flat.extend_from_slice(&items[idx].mel);
                lm_flat.extend_from_slice(&items[idx].log_mag);
                cp_flat.extend_from_slice(&items[idx].cos_p);
                sp_flat.extend_from_slice(&items[idx].sin_p);
            }
            let m_t = Tensor::<3>::from_data(TensorData::new(m_flat, [bs, T_FIXED, VOICE_MEL_BANDS]), &train_dev);
            let lm_t = Tensor::<3>::from_data(TensorData::new(lm_flat, [bs, T_FIXED, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);
            let cp_t = Tensor::<3>::from_data(TensorData::new(cp_flat, [bs, T_FIXED, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);
            let sp_t = Tensor::<3>::from_data(TensorData::new(sp_flat, [bs, T_FIXED, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);

            let (p_lm, p_cp, p_sp) = vocos.forward(m_t);
            let p_lm = p_lm.cast(FloatDType::F32);
            let p_cp = p_cp.cast(FloatDType::F32);
            let p_sp = p_sp.cast(FloatDType::F32);

            let l_mag = (p_lm - lm_t).abs().mean();
            let phase_cos = (p_cp * cp_t + p_sp * sp_t).mean();
            let l_phase = (phase_cos.neg() + 1.0).mul_scalar(0.25);
            let loss = l_mag + l_phase;
            let lv = loss
                .clone()
                .inner()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let grads = GradientsParams::from_grads(loss.backward(), &vocos);
            vocos = opt_v.step(lr, vocos, grads);
            loss_sum += lv;
            n_st += 1;
        }
        let ep_loss = loss_sum / n_st.max(1) as f32;
        if ep_loss < best_vocos_loss {
            best_vocos_loss = ep_loss;
            vocos.valid().to_device(&infer_dev).save_checkpoint(&vocos_path)?;
        }
        if (ep + 1) % 4 == 0 || ep + 1 == cfg.epochs {
            println!(
                "  [M64 Vocos ep {}/{}] loss={:.4} (best={:.4}) ({:.1}s)",
                ep + 1,
                cfg.epochs,
                ep_loss,
                best_vocos_loss,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    // --- Stage 2: Train VoiceCfmModel (`voice_cfm_16k.bpk`) ---
    let cfm_path = ckpt_dir.join("voice_cfm_16k.bpk");
    let mut cfm = VoiceCfmModel::new(&VoiceCfmConfig::default(), &train_dev);
    let mut opt_c = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let mut best_cfm_loss = f32::INFINITY;

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = cfg.lr * (0.08 + 0.92 * 0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / cfg.epochs.max(1) as f64).cos()));
        let mut loss_sum = 0.0f32;
        let mut n_st = 0usize;
        for chunk in order.chunks_exact(bs) {
            let mut ch_flat = Vec::with_capacity(bs * T_FIXED);
            let mut c_flat = Vec::with_capacity(bs * VOICE_COND_DIM);
            let mut x1_flat = Vec::with_capacity(bs * T_FIXED * VOICE_MEL_BANDS);
            let mut x0_flat = Vec::with_capacity(bs * T_FIXED * VOICE_MEL_BANDS);
            let mut t_vals = Vec::with_capacity(bs);
            let mut xt_flat = Vec::with_capacity(bs * T_FIXED * VOICE_MEL_BANDS);
            let mut ut_flat = Vec::with_capacity(bs * T_FIXED * VOICE_MEL_BANDS);
            let sigma_min = 1e-4f32;

            for &idx in chunk {
                let it = &items[idx];
                ch_flat.extend_from_slice(&it.frame_chars);
                c_flat.extend_from_slice(&it.cond);
                let t = (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32)).clamp(1e-3, 0.999);
                t_vals.push(t);
                for &x1 in &it.mel {
                    let x0 = next_standard_normal(&mut rng) * 0.667;
                    let xt = (1.0 - (1.0 - sigma_min) * t) * x0 + t * x1;
                    let ut = x1 - (1.0 - sigma_min) * x0;
                    x1_flat.push(x1);
                    x0_flat.push(x0);
                    xt_flat.push(xt);
                    ut_flat.push(ut);
                }
            }
            let _ = x0_flat;
            let ch_t = Tensor::<2, Int>::from_data(TensorData::new(ch_flat, [bs, T_FIXED]), &train_dev);
            let c_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOICE_COND_DIM]), &train_dev);
            let x1_t = Tensor::<3>::from_data(TensorData::new(x1_flat, [bs, T_FIXED, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);
            let xt_t = Tensor::<3>::from_data(TensorData::new(xt_flat, [bs, T_FIXED, VOICE_MEL_BANDS]), &train_dev);
            let ut_t = Tensor::<3>::from_data(TensorData::new(ut_flat, [bs, T_FIXED, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);

            let (h_cond, prior_mel, _) = cfm.encode_aligned(ch_t, c_t);
            let v_pred = cfm.predict_velocity(xt_t, &h_cond, &t_vals).cast(FloatDType::F32);
            let l_cfm = (v_pred - ut_t).powf_scalar(2.0).mean();
            let l_prior = (prior_mel.cast(FloatDType::F32) - x1_t).abs().mean().mul_scalar(0.5);
            let loss = l_cfm + l_prior;
            let lv = loss
                .clone()
                .inner()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            let grads = GradientsParams::from_grads(loss.backward(), &cfm);
            cfm = opt_c.step(lr, cfm, grads);
            loss_sum += lv;
            n_st += 1;
        }
        let ep_loss = loss_sum / n_st.max(1) as f32;
        if ep_loss < best_cfm_loss {
            best_cfm_loss = ep_loss;
            cfm.valid().to_device(&infer_dev).save_checkpoint(&cfm_path)?;
        }
        if (ep + 1) % 4 == 0 || ep + 1 == cfg.epochs {
            println!(
                "  [M64 VoiceCFM ep {}/{}] loss={:.4} (best={:.4}) ({:.1}s)",
                ep + 1,
                cfg.epochs,
                ep_loss,
                best_cfm_loss,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    // Quick validation MCD / SC check on held-out slice
    let eval_synth = NeuralVoiceSynthesizer::load_or_fallback(
        VoiceProsodyConfig::default(),
        ckpt_dir,
        infer_dev,
    );
    let mut mcd_sum = 0.0f32;
    let mut sc_sum = 0.0f32;
    let check_n = val_n.min(24);
    for it in items.iter().skip(train_n).take(check_n) {
        let sp = eval_synth.synthesize(&VoiceSynthesisRequest {
            text: it.transcript.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let (mcd, sc) = compute_voice_acoustic_metrics(&it.raw_pcm, &sp.pcm_f32);
        mcd_sum += mcd;
        sc_sum += sc;
    }
    let val_mcd_db = mcd_sum / check_n.max(1) as f32;
    let val_stft_sc = sc_sum / check_n.max(1) as f32;

    Ok(NeuralVoiceTrainReport {
        num_clips: items.len(),
        best_vocos_loss,
        best_cfm_loss,
        val_mcd_db,
        val_stft_sc,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_exact_roundtrip_16khz() {
        let n = 4096usize;
        let pcm: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / VOICE_SAMPLE_RATE as f32;
                0.4 * (2.0 * PI * 220.0 * t).sin() + 0.25 * (2.0 * PI * 660.0 * t).cos()
            })
            .collect();
        let (lm, cp, sp, _mel, tf) = stft_features_16khz(&pcm, VOICE_MAX_MEL_FRAMES);
        let recon = istft_16khz(&lm, &cp, &sp, tf);
        assert!(recon.len() >= n - VOICE_FFT_SIZE);
        let mut max_err = 0.0f32;
        for i in VOICE_FFT_SIZE..(n - VOICE_FFT_SIZE) {
            max_err = max_err.max((pcm[i] - recon[i]).abs());
        }
        assert!(
            max_err < 1e-3,
            "STFT -> iSTFT interior roundtrip error too large: {max_err}"
        );
    }

    #[test]
    fn neural_voice_tiny_cfm_vocos_and_klatt_failover_stay_finite() {
        let device = Device::flex();
        device.seed(6405);
        let cfm = VoiceCfmModel::new(&VoiceCfmConfig::tiny_for_test(), &device);
        let vocos = VoiceVocosModel::new(&VoiceVocosConfig::tiny_for_test(), &device);
        let synth = NeuralVoiceSynthesizer {
            cfm: Some(cfm),
            vocos: Some(vocos),
            device: device.clone(),
            klatt_fallback: FormantVoiceSynthesizer::default(),
            ode_steps: 4,
        };
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "Hello world!".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        assert!(!sp.pcm_f32.is_empty());
        assert!(sp.pcm_f32.iter().all(|s| s.is_finite()));
        assert!(sp.peak_abs <= 0.98);

        // Sleep must remain strictly silent (`0` audio leaks).
        let sleep_sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "Should be silent".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::SleepConsolidation,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        assert!(sleep_sp.pcm_f32.is_empty());

        // Missing checkpoint directory must transparently fail over to Klatt with zero panic.
        let fallback = NeuralVoiceSynthesizer::load_or_fallback(
            VoiceProsodyConfig::default(),
            Path::new("/nonexistent_neuroaxis_m64_dir"),
            device,
        );
        assert!(!fallback.is_neural_loaded());
        let fb_sp = fallback.synthesize(&VoiceSynthesisRequest {
            text: "Failover works cleanly.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        assert!(!fb_sp.pcm_f32.is_empty() && fb_sp.peak_abs <= 0.98);
    }
}
