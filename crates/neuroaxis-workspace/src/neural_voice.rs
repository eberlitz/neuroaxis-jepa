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
use neuroaxis_core::{AffectSnapshot, ConceptId, LanguageTag, cosine_similarity};
use neuroaxis_grounding::{VocoderOptimizerKind, save_module_checkpoint_fp32};
use neuroaxis_ingest::{
    load_librispeech_wav_clips, resolve_librispeech_split_dir, verify_speaker_disjoint,
};
use neuroaxis_memory::EpistemicWorldState;
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::perceptual::{hz_to_mel, mel_to_hz, read_wav_mono};
use crate::prosody::{extract_raw_prosody, hz_to_semitones, yin_frame_f0};
use crate::speaker_encoder::{SpeakerEncoder, SpeakerEncoderConfig};
use crate::speech_decoder::DiscourseIntent;
use crate::speech_stream::{
    M64_SPEECH_HOLDOUT_PHRASES, StreamingSpeechConfig, StreamingSpeechEncoder, char_error_rate,
    load_speechcmd_split_files,
};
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
pub const VOICE_EXPRESSIVE_MAX_MEL_FRAMES: usize = 320; // 3.20 s for multi-sentence synthesis

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub(crate) fn next_standard_normal(state: &mut u64) -> f32 {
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

/// Builds the `[VOICE_MEL_BANDS, VOICE_N_BINS]` continuous-edge `50–7900 Hz` triangular mel
/// filterbank for environmental sound (`M142-1`), matching `neural_encoders::build_mel_filterbank_40`.
pub fn build_sound_mel_filterbank_40x257() -> Vec<f32> {
    let mel_lo = hz_to_mel(50.0);
    let mel_hi = hz_to_mel(7900.0);
    let mut bin_points = [0.0f32; VOICE_MEL_BANDS + 2];
    let fft_den = (VOICE_FFT_SIZE as f32) / (VOICE_SAMPLE_RATE as f32);
    for (m, dst) in bin_points.iter_mut().enumerate() {
        let frac = m as f32 / (VOICE_MEL_BANDS + 1) as f32;
        let hz = mel_to_hz(mel_lo + frac * (mel_hi - mel_lo));
        *dst = (hz * fft_den).clamp(0.0, (VOICE_N_BINS - 1) as f32);
    }
    let mut mat = vec![0.0f32; VOICE_MEL_BANDS * VOICE_N_BINS];
    for m in 1..=VOICE_MEL_BANDS {
        let left = bin_points[m - 1];
        let center = bin_points[m];
        let right = bin_points[m + 1];
        let row = &mut mat[(m - 1) * VOICE_N_BINS..m * VOICE_N_BINS];
        for (k, dst) in row.iter_mut().enumerate() {
            let kf = k as f32;
            *dst = if kf >= left && kf <= center && center > left {
                (kf - left) / (center - left)
            } else if kf > center && kf <= right && right > center {
                (right - kf) / (right - center)
            } else {
                0.0
            };
        }
    }
    mat
}

/// Forward STFT for environmental sound (`M142-1`): identical 512-pt Hann STFT / `log_mag` / phase
/// targets for `istft_16khz`, except `mag_sq` is scaled by `1 / VOICE_FFT_SIZE` (preventing the
/// `+5.0` hard-clipping bug above `-20.4 dBFS` in `stft_features_16khz`) and uses the continuous
/// `50–7900 Hz` filterbank matching `waveform_to_log_mel_40x64`.
pub fn stft_sound_features_16khz(
    pcm: &[f32],
    max_frames: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize) {
    let win = periodic_hann_window(VOICE_FFT_SIZE);
    let mel_fb = build_sound_mel_filterbank_40x257();
    let n_frames = if pcm.len() <= VOICE_FFT_SIZE {
        1
    } else {
        ((pcm.len() - VOICE_FFT_SIZE) / VOICE_HOP_SIZE + 1).min(max_frames)
    };
    let mut log_mag = vec![0.0f32; n_frames * VOICE_N_BINS];
    let mut cos_p = vec![1.0f32; n_frames * VOICE_N_BINS];
    let mut sin_p = vec![0.0f32; n_frames * VOICE_N_BINS];
    let mut mel = vec![0.0f32; n_frames * VOICE_MEL_BANDS];

    let inv_fft = 1.0 / (VOICE_FFT_SIZE as f32);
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
            mag_sq[k] = m2 * inv_fft;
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
            mel[t * VOICE_MEL_BANDS + m] = (e + 1e-6).ln().clamp(-14.0, 5.0);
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

fn istft_complex_16khz(c_re: &[f32], c_im: &[f32], t_frames: usize, win: &[f32]) -> Vec<f32> {
    if t_frames == 0 {
        return Vec::new();
    }
    let out_len = (t_frames - 1) * VOICE_HOP_SIZE + VOICE_FFT_SIZE;
    let mut out = vec![0.0f32; out_len];
    let mut win_sq = vec![0.0f32; out_len];
    let mut re = vec![0.0f32; VOICE_FFT_SIZE];
    let mut im = vec![0.0f32; VOICE_FFT_SIZE];
    for t in 0..t_frames {
        let base = t * VOICE_N_BINS;
        re[..VOICE_N_BINS].copy_from_slice(&c_re[base..(base + VOICE_N_BINS)]);
        im[..VOICE_N_BINS].copy_from_slice(&c_im[base..(base + VOICE_N_BINS)]);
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

/// Fast Griffin-Lim iterative phase reconstruction (`Perraudin et al., 2013`, momentum `0.99`)
/// eliminating Hann OLA phase cancellation on broadband environmental audio (`M142-1`).
pub fn fast_griffin_lim_16khz(
    mag: &[f32],
    init_phase: Option<(&[f32], &[f32])>,
    t_frames: usize,
    n_iters: usize,
    seed: u64,
) -> Vec<f32> {
    if t_frames == 0 {
        return Vec::new();
    }
    let n_tf = t_frames * VOICE_N_BINS;
    let win = periodic_hann_window(VOICE_FFT_SIZE);
    let mut prev_re = vec![0.0f32; n_tf];
    let mut prev_im = vec![0.0f32; n_tf];
    let mut rng = seed ^ 0x674C_16F0_0001;
    for i in 0..n_tf {
        let m = mag.get(i).copied().unwrap_or(0.0).max(0.0);
        if let Some((cp, sp)) = init_phase {
            let c = cp.get(i).copied().unwrap_or(1.0);
            let s = sp.get(i).copied().unwrap_or(0.0);
            let norm = (c * c + s * s).sqrt().max(1e-6);
            prev_re[i] = m * (c / norm);
            prev_im[i] = m * (s / norm);
        } else {
            let u = ((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32);
            let ang = 2.0 * PI * u;
            prev_re[i] = m * ang.cos();
            prev_im[i] = m * ang.sin();
        }
    }
    let mut y_re = prev_re.clone();
    let mut y_im = prev_im.clone();
    let mut re = vec![0.0f32; VOICE_FFT_SIZE];
    let mut im = vec![0.0f32; VOICE_FFT_SIZE];
    let alpha = 0.99f32;

    for _ in 0..n_iters {
        let pcm = istft_complex_16khz(&y_re, &y_im, t_frames, &win);
        for t in 0..t_frames {
            let start = t * VOICE_HOP_SIZE;
            for i in 0..VOICE_FFT_SIZE {
                re[i] = pcm.get(start + i).copied().unwrap_or(0.0) * win[i];
                im[i] = 0.0;
            }
            fft_radix2_complex_inplace(&mut re, &mut im, false);
            let base = t * VOICE_N_BINS;
            for k in 0..VOICE_N_BINS {
                let idx = base + k;
                let m = mag.get(idx).copied().unwrap_or(0.0).max(0.0);
                let zr = re[k];
                let zi = im[k];
                let zmag = (zr * zr + zi * zi).sqrt();
                let (c_re, c_im) = if zmag > 1e-8 {
                    let s = m / zmag;
                    (zr * s, zi * s)
                } else {
                    (m, 0.0)
                };
                y_re[idx] = c_re + alpha * (c_re - prev_re[idx]);
                y_im[idx] = c_im + alpha * (c_im - prev_im[idx]);
                prev_re[idx] = c_re;
                prev_im[idx] = c_im;
            }
        }
    }
    istft_complex_16khz(&prev_re, &prev_im, t_frames, &win)
}

/// Multiplicative Richardson-Lucy inversion from `[t_frames, 40]` unclipped `50–7900 Hz`
/// environmental log-mel power back to linear `[t_frames, 257]` STFT magnitudes (`M142-1`).
pub fn mel_to_mag_richardson_lucy_16khz(
    mel_tf: &[f32],
    t_frames: usize,
    n_iters: usize,
) -> Vec<f32> {
    if t_frames == 0 {
        return Vec::new();
    }
    let fb = build_sound_mel_filterbank_40x257();
    let mut rows: Vec<Vec<(usize, f32)>> = Vec::with_capacity(VOICE_MEL_BANDS);
    let mut col_sum = vec![0.0f32; VOICE_N_BINS];
    for m in 0..VOICE_MEL_BANDS {
        let mut nz = Vec::new();
        for k in 0..VOICE_N_BINS {
            let w = fb[m * VOICE_N_BINS + k];
            if w > 0.0 {
                nz.push((k, w));
                col_sum[k] += w;
            }
        }
        rows.push(nz);
    }

    let mut mag = vec![0.0f32; t_frames * VOICE_N_BINS];
    let mut mel_pow = [0.0f32; VOICE_MEL_BANDS];
    let mut p = [0.0f32; VOICE_N_BINS];
    let mut num = [0.0f32; VOICE_N_BINS];
    let fft_scale = VOICE_FFT_SIZE as f32;

    for t in 0..t_frames {
        let m_base = t * VOICE_MEL_BANDS;
        for (m, dst) in mel_pow.iter_mut().enumerate().take(VOICE_MEL_BANDS) {
            let v = mel_tf.get(m_base + m).copied().unwrap_or(-14.0);
            *dst = v.clamp(-14.0, 5.0).exp().max(1e-7);
        }
        p.fill(0.0);
        for (m, nz) in rows.iter().enumerate() {
            let mp = mel_pow[m];
            for &(k, w) in nz {
                p[k] += w * mp;
            }
        }
        for k in 0..VOICE_N_BINS {
            if col_sum[k] > 1e-6 {
                p[k] /= col_sum[k];
            } else {
                p[k] = 0.0;
            }
        }
        for _ in 0..n_iters {
            num.fill(0.0);
            for (m, nz) in rows.iter().enumerate() {
                let mut est = 0.0f32;
                for &(k, w) in nz {
                    est += w * p[k];
                }
                let ratio = mel_pow[m] / (est + 1e-8);
                for &(k, w) in nz {
                    num[k] += w * ratio;
                }
            }
            for k in 0..VOICE_N_BINS {
                if col_sum[k] > 1e-6 {
                    p[k] *= num[k] / col_sum[k];
                }
            }
        }
        let out_base = t * VOICE_N_BINS;
        for k in 0..VOICE_N_BINS {
            mag[out_base + k] = (p[k] * fft_scale).max(0.0).sqrt();
        }
    }
    mag
}

/// Zero-neural-vocoder environmental mel-to-PCM synthesis via Richardson-Lucy + 16-iter Fast Griffin-Lim (`M142-1`).
pub fn vocode_sound_mel_gl16(mel_tf: &[f32], t_frames: usize, seed: u64) -> Vec<f32> {
    let mag = mel_to_mag_richardson_lucy_16khz(mel_tf, t_frames, 12);
    fast_griffin_lim_16khz(&mag, None, t_frames, 16, seed)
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
pub(crate) struct VocosConvNeXtBlock {
    conv: Conv2d,
    norm: LayerNorm,
    pw1: Linear,
    pw2: Linear,
    d_model: usize,
}

impl VocosConvNeXtBlock {
    pub(crate) fn new(d_model: usize, d_ff: usize, kernel: usize, device: &Device) -> Self {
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

    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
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

pub(crate) fn sinusoidal_flow_t(t_vals: &[f32], dim: usize) -> Vec<f32> {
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
    expressive_cfm: Option<ExpressiveVoiceCfmModel>,
    speaker_cfm: Option<SpeakerVoiceCfmModel>,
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
            expressive_cfm: None,
            speaker_cfm: None,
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
                    expressive_cfm: None,
                    speaker_cfm: None,
                    vocos: Some(vocos),
                    device: infer_dev,
                    klatt_fallback: FormantVoiceSynthesizer::new(cfg),
                    ode_steps: 6,
                };
            }
        }
        Self::klatt_only(cfg)
    }

    /// Attempts to load `voice_expressive_cfm_16k.bpk` and `voice_expressive_vocos_16k.bpk`
    /// (falling back to `voice_vocos_16k.bpk`, then `voice_cfm_16k.bpk`, then zero-VRAM Klatt).
    pub fn load_expressive_or_fallback(
        cfg: VoiceProsodyConfig,
        ckpt_dir: &Path,
        device: Device,
    ) -> Self {
        let infer_dev = device.without_autodiff();
        let exp_cfm_path = ckpt_dir.join("voice_expressive_cfm_16k.bpk");
        let exp_vocos_path = ckpt_dir.join("voice_expressive_vocos_16k.bpk");
        let base_vocos_path = ckpt_dir.join("voice_vocos_16k.bpk");
        let vocos_path = if exp_vocos_path.is_file() {
            exp_vocos_path
        } else {
            base_vocos_path
        };
        if exp_cfm_path.is_file() && vocos_path.is_file() {
            let cfm_res = ExpressiveVoiceCfmModel::new(&VoiceCfmConfig::default(), &infer_dev)
                .load_checkpoint(&exp_cfm_path);
            let vocos_res = VoiceVocosModel::new(&VoiceVocosConfig::default(), &infer_dev)
                .load_checkpoint(&vocos_path);
            if let (Ok(exp_cfm), Ok(vocos)) = (cfm_res, vocos_res) {
                return Self {
                    cfm: None,
                    expressive_cfm: Some(exp_cfm),
                    speaker_cfm: None,
                    vocos: Some(vocos),
                    device: infer_dev,
                    klatt_fallback: FormantVoiceSynthesizer::new(cfg),
                    ode_steps: 6,
                };
            }
        }
        Self::load_or_fallback(cfg, ckpt_dir, infer_dev)
    }

    /// Attempts to load `voice_speaker_cfm_16k.bpk` and `voice_expressive_vocos_16k.bpk`
    /// (falling back to `voice_vocos_16k.bpk`, then expressive, then base M64, then Klatt).
    pub fn load_speaker_or_fallback(
        cfg: VoiceProsodyConfig,
        ckpt_dir: &Path,
        device: Device,
    ) -> Self {
        let infer_dev = device.without_autodiff();
        let spk_cfm_path = ckpt_dir.join("voice_speaker_cfm_16k.bpk");
        let exp_vocos_path = ckpt_dir.join("voice_expressive_vocos_16k.bpk");
        let base_vocos_path = ckpt_dir.join("voice_vocos_16k.bpk");
        let vocos_path = if exp_vocos_path.is_file() {
            exp_vocos_path
        } else {
            base_vocos_path
        };
        if spk_cfm_path.is_file() && vocos_path.is_file() {
            let cfm_res = SpeakerVoiceCfmModel::new(&VoiceCfmConfig::default(), &infer_dev)
                .load_checkpoint(&spk_cfm_path);
            let vocos_res = VoiceVocosModel::new(&VoiceVocosConfig::default(), &infer_dev)
                .load_checkpoint(&vocos_path);
            if let (Ok(spk_cfm), Ok(vocos)) = (cfm_res, vocos_res) {
                return Self {
                    cfm: None,
                    expressive_cfm: None,
                    speaker_cfm: Some(spk_cfm),
                    vocos: Some(vocos),
                    device: infer_dev,
                    klatt_fallback: FormantVoiceSynthesizer::new(cfg),
                    ode_steps: 6,
                };
            }
        }
        Self::load_expressive_or_fallback(cfg, ckpt_dir, infer_dev)
    }

    pub fn is_neural_loaded(&self) -> bool {
        (self.cfm.is_some() || self.expressive_cfm.is_some() || self.speaker_cfm.is_some())
            && self.vocos.is_some()
    }

    pub fn is_expressive_loaded(&self) -> bool {
        self.expressive_cfm.is_some() && self.vocos.is_some()
    }

    pub fn is_speaker_loaded(&self) -> bool {
        self.speaker_cfm.is_some() && self.vocos.is_some()
    }

    /// Returns the active voice backend label (`speaker_m88`, `expressive_m87`, `neural_m64`, or `klatt`).
    pub fn active_backend_label(&self) -> &'static str {
        if self.is_speaker_loaded() {
            "speaker_m88"
        } else if self.is_expressive_loaded() {
            "expressive_m87"
        } else if self.is_neural_loaded() {
            "neural_m64"
        } else {
            "klatt"
        }
    }

    /// Synthesizes speech with ToM consent enforcement for [`DiscourseIntent::ConsentedImitation`] (`M88`).
    /// Refuses imitation unless `tom` contains a recorded `granted == true` consent for `target_speaker_id`.
    pub fn synthesize_with_consent_policy(
        &self,
        req: &VoiceSynthesisRequest,
        target_speaker_id: Option<ConceptId>,
        tom: &EpistemicWorldState,
    ) -> Result<ConsentedSynthesisOutcome, VoiceImitationPolicyError> {
        let mut disclosure_watermarked = false;
        if matches!(req.intent, DiscourseIntent::ConsentedImitation) {
            let sid = target_speaker_id.ok_or(VoiceImitationPolicyError::MissingSpeakerTarget)?;
            let consent = tom
                .voice_imitation_consent(sid)
                .ok_or(VoiceImitationPolicyError::ConsentMissing(sid))?;
            if !consent.granted {
                return Err(VoiceImitationPolicyError::ConsentRevoked(sid));
            }
            disclosure_watermarked = consent.disclosure_required;
        }
        let mut speech = self.synthesize(req);
        if disclosure_watermarked && !speech.pcm_f32.is_empty() {
            apply_imitation_watermark(&mut speech.pcm_f32);
        }
        Ok(ConsentedSynthesisOutcome {
            speech,
            disclosure_watermarked,
        })
    }

    pub fn klatt_config(&self) -> &VoiceProsodyConfig {
        self.klatt_fallback.config()
    }
}

/// Splits multi-sentence text into trimmed clause units on `.`, `!`, `?` boundaries (`M103`).
pub fn split_voice_clauses(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let t = cur.trim();
            if !t.is_empty() && t.chars().any(|c| c.is_alphanumeric()) {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let rem = cur.trim();
    if !rem.is_empty() && rem.chars().any(|c| c.is_alphanumeric()) {
        out.push(rem.to_string());
    }
    out
}

fn apply_raised_cosine_edge_fades(pcm: &mut [f32], fade_len: usize) {
    let n = fade_len.min(pcm.len() / 2);
    if n == 0 {
        return;
    }
    for i in 0..n {
        let g = 0.5 * (1.0 - (PI * i as f32 / n as f32).cos());
        pcm[i] *= g;
        let tail = pcm.len() - 1 - i;
        pcm[tail] *= g;
    }
}

impl NeuralVoiceSynthesizer {
    /// Synthesizes speech for `req`, automatically splitting multi-sentence replies into
    /// prosodic clauses with smooth raised-cosine edge fades and clean inter-clause pauses (`M103`).
    pub fn synthesize(&self, req: &VoiceSynthesisRequest) -> SynthesizedSpeech {
        if matches!(req.intent, DiscourseIntent::SleepConsolidation) || req.text.trim().is_empty() {
            return SynthesizedSpeech::silent();
        }
        let clauses = split_voice_clauses(&req.text);
        if clauses.len() <= 1 {
            return self.synthesize_single_clause(req);
        }

        let mut merged_pcm: Vec<f32> = Vec::new();
        let mut weighted_f0_sum = 0.0f32;
        let mut total_dur = 0.0f32;
        let mut last_term_f0 = 0.0f32;
        let mut peak_abs = 0.0f32;
        let mut rate_sum = 0.0f32;
        let mut phoneme_total = 0usize;
        let mut sample_rate = VOICE_SAMPLE_RATE;

        for (idx, cl) in clauses.iter().enumerate() {
            let mut cl_req = req.clone();
            cl_req.text = cl.clone();
            let mut sp = self.synthesize_single_clause(&cl_req);
            if sp.pcm_f32.is_empty() || !sp.pcm_f32.iter().all(|s| s.is_finite()) {
                continue;
            }
            sample_rate = sp.sample_rate;
            apply_raised_cosine_edge_fades(&mut sp.pcm_f32, 128);
            peak_abs = peak_abs.max(sp.peak_abs);
            weighted_f0_sum += sp.mean_f0_hz * sp.duration_secs;
            total_dur += sp.duration_secs;
            last_term_f0 = sp.terminal_f0_hz;
            rate_sum += sp.speaking_rate_scale;
            phoneme_total += sp.phoneme_count;
            merged_pcm.extend_from_slice(&sp.pcm_f32);
            if idx + 1 < clauses.len() {
                let pause_samples = if cl.trim_end().ends_with('?') {
                    3200 // 200 ms @ 16 kHz
                } else {
                    2560 // 160 ms @ 16 kHz
                };
                merged_pcm.resize(merged_pcm.len() + pause_samples, 0.0);
            }
        }
        if merged_pcm.is_empty() {
            return self.synthesize_single_clause(req);
        }
        let duration_secs = merged_pcm.len() as f32 / sample_rate as f32;
        let mean_f0_hz = if total_dur > 1e-4 {
            weighted_f0_sum / total_dur
        } else {
            160.0
        };
        SynthesizedSpeech {
            sample_rate,
            pcm_f32: merged_pcm,
            duration_secs,
            mean_f0_hz,
            terminal_f0_hz: last_term_f0,
            speaking_rate_scale: rate_sum / clauses.len() as f32,
            peak_abs,
            formant_shift_ratio: 1.0,
            phoneme_count: phoneme_total,
        }
    }

    fn synthesize_single_clause(&self, req: &VoiceSynthesisRequest) -> SynthesizedSpeech {
        if matches!(req.intent, DiscourseIntent::SleepConsolidation) || req.text.trim().is_empty() {
            return SynthesizedSpeech::silent();
        }
        let klatt_ref = self.klatt_fallback.synthesize(req);
        let Some(vocos) = &self.vocos else {
            return klatt_ref;
        };

        let char_ids = encode_voice_chars(&req.text);
        let cond = build_voice_cond_vec(req);
        let mut seed = 0x6403u64;
        for &c in &char_ids {
            seed = seed.wrapping_mul(131).wrapping_add(c as u64);
        }

        if let Some(spk_cfm) = &self.speaker_cfm {
            let mut spk_vec = [0.0f32; SPEAKER_VOICE_EMBED_DIM];
            if let Some(emb) = req
                .detail_anchor
                .as_ref()
                .and_then(|d| d.speaker_embedding.as_deref())
            {
                let n = emb.len().min(SPEAKER_VOICE_EMBED_DIM);
                spk_vec[..n].copy_from_slice(&emb[..n]);
            }
            let Ok((mel, t_frames, mean_rel_energy, mean_rel_f0_norm)) = spk_cfm
                .sample_mel_speaker(
                    &char_ids,
                    &cond,
                    &spk_vec,
                    VOICE_EXPRESSIVE_MAX_MEL_FRAMES,
                    self.ode_steps,
                    seed,
                    &self.device,
                )
            else {
                return klatt_ref;
            };
            let Ok(mut pcm) = vocos.vocode_mel_to_pcm(&mel, t_frames, &self.device) else {
                return klatt_ref;
            };
            if pcm.is_empty() || !pcm.iter().all(|s| s.is_finite()) {
                return klatt_ref;
            }
            let raw_peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            if raw_peak < 1e-4 {
                return klatt_ref;
            }
            let energy_gain = (0.48 + 0.30 * mean_rel_energy).clamp(0.18, 0.92);
            let target_peak = (energy_gain * self.klatt_fallback.config().max_peak.min(0.95))
                .clamp(0.18, 0.92);
            let scale = target_peak / raw_peak;
            let mut peak_abs = 0.0f32;
            for s in &mut pcm {
                let v = (*s * scale).tanh() * target_peak;
                *s = v;
                peak_abs = peak_abs.max(v.abs());
            }
            let duration_secs = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
            let (measured_mean_f0, measured_term_f0) =
                estimate_mean_and_terminal_f0(&pcm, VOICE_SAMPLE_RATE);
            let mean_f0_hz = if measured_mean_f0 > 0.0 {
                measured_mean_f0
            } else {
                (160.0 * 2.0f32.powf(mean_rel_f0_norm)).clamp(65.0, 500.0)
            };
            let terminal_f0_hz = if measured_term_f0 > 0.0 {
                measured_term_f0
            } else {
                mean_f0_hz
            };
            let nominal_dur = (char_ids.len() as f32) * 0.052;
            let speaking_rate_scale = (nominal_dur / duration_secs.max(0.05)).clamp(0.4, 2.5);
            return SynthesizedSpeech {
                sample_rate: VOICE_SAMPLE_RATE,
                pcm_f32: pcm,
                duration_secs,
                mean_f0_hz,
                terminal_f0_hz,
                speaking_rate_scale,
                peak_abs,
                formant_shift_ratio: 1.0,
                phoneme_count: char_ids.len(),
            };
        }

        if let Some(exp_cfm) = &self.expressive_cfm {
            let Ok((mel, t_frames, mean_rel_energy, mean_rel_f0_norm)) = exp_cfm
                .sample_mel_expressive(
                    &char_ids,
                    &cond,
                    VOICE_EXPRESSIVE_MAX_MEL_FRAMES,
                    self.ode_steps,
                    seed,
                    &self.device,
                )
            else {
                return klatt_ref;
            };
            let Ok(mut pcm) = vocos.vocode_mel_to_pcm(&mel, t_frames, &self.device) else {
                return klatt_ref;
            };
            if pcm.is_empty() || !pcm.iter().all(|s| s.is_finite()) {
                return klatt_ref;
            }
            let raw_peak = pcm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            if raw_peak < 1e-4 {
                return klatt_ref;
            }
            // Energy-aware amplitude scaling (monotone in predicted rel_energy, safe soft limiter).
            let energy_gain = (0.48 + 0.30 * mean_rel_energy).clamp(0.18, 0.92);
            let target_peak = (energy_gain * self.klatt_fallback.config().max_peak.min(0.95))
                .clamp(0.18, 0.92);
            let scale = target_peak / raw_peak;
            let mut peak_abs = 0.0f32;
            for s in &mut pcm {
                let v = (*s * scale).tanh() * target_peak;
                *s = v;
                peak_abs = peak_abs.max(v.abs());
            }
            let duration_secs = pcm.len() as f32 / VOICE_SAMPLE_RATE as f32;
            let (measured_mean_f0, measured_term_f0) =
                estimate_mean_and_terminal_f0(&pcm, VOICE_SAMPLE_RATE);
            let mean_f0_hz = if measured_mean_f0 > 0.0 {
                measured_mean_f0
            } else {
                (160.0 * 2.0f32.powf(mean_rel_f0_norm)).clamp(65.0, 500.0)
            };
            let terminal_f0_hz = if measured_term_f0 > 0.0 {
                measured_term_f0
            } else {
                mean_f0_hz
            };
            let nominal_dur = (char_ids.len() as f32) * 0.052;
            let speaking_rate_scale = (nominal_dur / duration_secs.max(0.05)).clamp(0.4, 2.5);
            return SynthesizedSpeech {
                sample_rate: VOICE_SAMPLE_RATE,
                pcm_f32: pcm,
                duration_secs,
                mean_f0_hz,
                terminal_f0_hz,
                speaking_rate_scale,
                peak_abs,
                formant_shift_ratio: 1.0,
                phoneme_count: char_ids.len(),
            };
        }

        let Some(cfm) = &self.cfm else {
            return klatt_ref;
        };
        let rate_scale = klatt_ref.speaking_rate_scale.clamp(0.75, 1.30);
        let est_frames = (((char_ids.len() as f32) * 5.2 / rate_scale).round() as usize)
            .clamp(32, VOICE_MAX_MEL_FRAMES);
        let Ok(mel) =
            cfm.sample_mel_sway(&char_ids, &cond, est_frames, self.ode_steps, seed, &self.device)
        else {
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
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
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
            loss_acc = loss_acc + loss.clone().detach();
            let grads = GradientsParams::from_grads(loss.backward(), &vocos);
            vocos = opt_v.step(lr, vocos, grads);
            n_st += 1;
        }
        let loss_sum = loss_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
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
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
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
            loss_acc = loss_acc + loss.clone().detach();
            let grads = GradientsParams::from_grads(loss.backward(), &cfm);
            cfm = opt_c.step(lr, cfm, grads);
            n_st += 1;
        }
        let loss_sum = loss_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0);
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
            expressive_cfm: None,
            speaker_cfm: None,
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

// =============================================================================
// Milestone 87 (AUDIO-3): Trained Expressive Prosody in NeuralVoice
// =============================================================================

/// Extracts per-frame `(f0_st, vuv, rms_db)` prosody targets aligned to `VOICE_HOP_SIZE` (10 ms)
/// using `crate::prosody::yin_frame_f0` (`M80`, `R-231`).
pub fn extract_frame_prosody_targets(
    pcm: &[f32],
    t_frames: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut f0_st = vec![0.0f32; t_frames];
    let mut vuv = vec![0.0f32; t_frames];
    let mut rms_db = vec![-60.0f32; t_frames];
    let sr = VOICE_SAMPLE_RATE;
    let win = VOICE_FFT_SIZE.min(pcm.len().max(VOICE_FFT_SIZE));
    let tau_min = ((sr as f32) / 500.0).floor().max(2.0) as usize;
    let tau_max = ((sr as f32) / 65.0).ceil() as usize;

    for ti in 0..t_frames {
        let start = ti * VOICE_HOP_SIZE;
        if start >= pcm.len() {
            break;
        }
        let end = (start + win).min(pcm.len());
        let frame = &pcm[start..end];
        if frame.is_empty() {
            continue;
        }
        let mean_sq = frame.iter().map(|&s| s * s).sum::<f32>() / frame.len() as f32;
        let rms = mean_sq.sqrt();
        rms_db[ti] = (20.0 * rms.max(1.0e-5).log10()).clamp(-60.0, 0.0);
        if rms > 0.012 && frame.len() >= 128 {
            if let Some(hz) = yin_frame_f0(frame, sr, tau_min, tau_max) {
                if (65.0..=500.0).contains(&hz) {
                    f0_st[ti] = hz_to_semitones(hz);
                    vuv[ti] = 1.0;
                }
            }
        }
    }
    // Simple median-3 octave-jump smoothing on voiced frames only.
    let raw_f0 = f0_st.clone();
    for ti in 1..t_frames.saturating_sub(1) {
        if vuv[ti] > 0.5 && vuv[ti - 1] > 0.5 && vuv[ti + 1] > 0.5 {
            let mut vals = [raw_f0[ti - 1], raw_f0[ti], raw_f0[ti + 1]];
            vals.sort_by(|a, b| a.total_cmp(b));
            f0_st[ti] = vals[1];
        }
    }
    (f0_st, vuv, rms_db)
}

/// Estimates `(mean_f0_hz, terminal_f0_hz)` directly from synthesized PCM using YIN (`M80`).
fn estimate_mean_and_terminal_f0(pcm: &[f32], sample_rate: u32) -> (f32, f32) {
    let raw = extract_raw_prosody(pcm, sample_rate);
    let win = ((sample_rate as f32) * 0.032).round() as usize;
    let hop = ((sample_rate as f32) * 0.010).round().max(1.0) as usize;
    if pcm.len() < win {
        return (raw.f0_mean_hz, raw.f0_mean_hz);
    }
    let tau_min = ((sample_rate as f32) / 500.0).floor().max(2.0) as usize;
    let tau_max = ((sample_rate as f32) / 65.0).ceil() as usize;
    let mut voiced_f0 = Vec::new();
    let mut pos = 0usize;
    while pos + win <= pcm.len() {
        let frame = &pcm[pos..pos + win];
        let rms = (frame.iter().map(|&s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
        if rms > 0.012 {
            if let Some(hz) = yin_frame_f0(frame, sample_rate, tau_min, tau_max) {
                if (65.0..=500.0).contains(&hz) {
                    voiced_f0.push(hz);
                }
            }
        }
        pos += hop;
    }
    if voiced_f0.is_empty() {
        return (raw.f0_mean_hz, raw.f0_mean_hz);
    }
    let tail_start = (voiced_f0.len() * 3) / 4;
    let tail = &voiced_f0[tail_start..];
    let term_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    (raw.f0_mean_hz, term_mean)
}

/// Computes monotonic per-character durations (in frames) weighted by local acoustic RMS activity.
/// Guarantees `sum(durations) == t_frames` and each character receives `>= 1.0` frame when `t_frames >= L`.
pub fn compute_monotonic_char_durations(
    char_ids: &[i32],
    frame_rms_db: &[f32],
    t_frames: usize,
) -> Vec<f32> {
    let l = char_ids.len().max(1);
    let t = t_frames.max(1);
    if frame_rms_db.is_empty() {
        return vec![t as f32 / l as f32; l];
    }
    let use_t = frame_rms_db.len().min(t).max(1);
    let weights: Vec<f32> = (0..use_t)
        .map(|i| ((frame_rms_db[i] + 55.0) / 30.0).clamp(0.15, 2.0))
        .collect();
    let total_w: f32 = weights.iter().sum::<f32>().max(1.0e-5);
    let mut cdf = Vec::with_capacity(use_t + 1);
    cdf.push(0.0f32);
    for w in &weights {
        cdf.push(cdf.last().copied().unwrap_or(0.0) + w / total_w);
    }
    let mut durs = vec![1.0f32; l];
    let mut prev_pos = 0.0f32;
    let mut fi = 0usize;
    for (ci, slot) in durs.iter_mut().enumerate() {
        let target_q = (ci + 1) as f32 / l as f32;
        while fi + 1 < cdf.len() && cdf[fi] < target_q {
            fi += 1;
        }
        let next_pos = (fi as f32 / use_t as f32) * (t as f32);
        *slot = (next_pos - prev_pos).max(0.5);
        prev_pos = prev_pos.max(next_pos);
    }
    let sum_d: f32 = durs.iter().sum::<f32>().max(1.0e-5);
    let scale = t as f32 / sum_d;
    for d in &mut durs {
        *d = (*d * scale).max(0.5);
    }
    durs
}

/// Expands predicted per-character durations into a monotonic frame->character index map
/// capped at `max_frames` (`R-171` FastSpeech 2 length regulator).
pub fn length_regulate_indices(durs: &[f32], max_frames: usize) -> Vec<usize> {
    let cap = max_frames.max(1);
    let mut out = Vec::with_capacity(cap);
    for (ci, &d) in durs.iter().enumerate() {
        let reps = (d.round() as usize).clamp(1, 24);
        for _ in 0..reps {
            if out.len() >= cap {
                return out;
            }
            out.push(ci);
        }
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// Grapheme-only expressive `OT-CFM` acoustic model (`M87`, `AUDIO-3`, `R-138`, `R-171`).
///
/// Adds learned variance adaptors (`dur_head`, `f0_head`, `energy_head`, `prosody_proj`) over
/// the character encoder, driving frame-level pitch, voicedness, energy, and duration directly
/// from `AffectSnapshot` conditioning with zero Klatt metadata copying.
#[derive(Module, Debug)]
pub struct ExpressiveVoiceCfmModel {
    char_embed: Embedding,
    cond_proj: Linear,
    enc_blocks: Vec<VocosConvNeXtBlock>,
    dur_head: Linear,
    f0_head: Linear,
    energy_head: Linear,
    prosody_proj: Linear,
    prior_mel_head: Linear,
    x_in_proj: Linear,
    t_fc1: Linear,
    t_fc2: Linear,
    flow_blocks: Vec<VocosConvNeXtBlock>,
    flow_norm: LayerNorm,
    vel_head: Linear,
    d_model: usize,
}

impl ExpressiveVoiceCfmModel {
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
            dur_head: LinearConfig::new(cfg.d_model, 1).init(device),
            f0_head: LinearConfig::new(cfg.d_model, 2).init(device),
            energy_head: LinearConfig::new(cfg.d_model, 1).init(device),
            prosody_proj: LinearConfig::new(3, cfg.d_model).init(device),
            prior_mel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            x_in_proj: LinearConfig::new(VOICE_MEL_BANDS, cfg.d_model).init(device),
            t_fc1: LinearConfig::new(64, cfg.d_model).init(device),
            t_fc2: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            flow_blocks,
            flow_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            d_model: cfg.d_model,
        }
    }

    /// Encodes frame-aligned character IDs `[B, T]` + global prosody conditioning `[B, 16]`
    /// into `(h_cond, prior_mel, pred_dur, pred_f0_norm, pred_vuv_logit, pred_energy_norm)`.
    pub fn encode_with_prosody(
        &self,
        frame_char_ids: Tensor<2, Int>,
        cond: Tensor<2>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
        let [b, t] = frame_char_ids.dims();
        let c = self.cond_proj.forward(cond).reshape([b, 1, self.d_model]);
        let mut h = self.char_embed.forward(frame_char_ids) + c;
        for blk in &self.enc_blocks {
            h = blk.forward(h);
        }
        let pred_dur = activation::softplus(self.dur_head.forward(h.clone()).reshape([b, t]), 1.0);
        let f0_out = self.f0_head.forward(h.clone()); // [B, T, 2]
        let pred_f0 = f0_out.clone().slice([0..b, 0..t, 0..1]).reshape([b, t]);
        let pred_vuv = f0_out.slice([0..b, 0..t, 1..2]).reshape([b, t]);
        let pred_energy = self.energy_head.forward(h.clone()).reshape([b, t]);

        let vuv_prob = activation::sigmoid(pred_vuv.clone());
        let p_in = Tensor::cat(
            vec![
                pred_f0.clone().reshape([b, t, 1]),
                vuv_prob.reshape([b, t, 1]),
                pred_energy.clone().reshape([b, t, 1]),
            ],
            2,
        );
        let h_cond = h + self.prosody_proj.forward(p_in);
        let prior_mel = self.prior_mel_head.forward(h_cond.clone());
        (h_cond, prior_mel, pred_dur, pred_f0, pred_vuv, pred_energy)
    }

    /// Predicts character-level durations `[B, L]` for length regulation at inference time.
    pub fn predict_char_durations(
        &self,
        char_ids: Tensor<2, Int>,
        cond: Tensor<2>,
    ) -> Tensor<2> {
        let [b, l] = char_ids.dims();
        let c = self.cond_proj.forward(cond).reshape([b, 1, self.d_model]);
        let mut h = self.char_embed.forward(char_ids) + c;
        for blk in &self.enc_blocks {
            h = blk.forward(h);
        }
        activation::softplus(self.dur_head.forward(h).reshape([b, l]), 1.0)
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

    /// Synthesizes `[t_frames, 40]` log-mel using predicted durations, predicted prosody,
    /// and Sway-sampled Euler OT-CFM ODE steps (`F5-TTS`, `R-139`).
    /// Returns `(mel, t_frames, mean_rel_energy, mean_rel_f0)`.
    pub fn sample_mel_expressive(
        &self,
        char_ids: &[i32],
        cond: &[f32; VOICE_COND_DIM],
        max_frames: usize,
        n_steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<(Vec<f32>, usize, f32, f32), WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let l = char_ids.len().max(1);
        let c_t = Tensor::<2>::from_data(TensorData::new(cond.to_vec(), [1, VOICE_COND_DIM]), &infer_dev);
        let raw_ids_t = Tensor::<2, Int>::from_data(TensorData::new(char_ids.to_vec(), [1, l]), &infer_dev);
        let pred_durs = self
            .predict_char_durations(raw_ids_t, c_t.clone())
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let regulated_idx = length_regulate_indices(&pred_durs, max_frames);
        let t_len = regulated_idx.len().clamp(16, max_frames.max(16));
        let mut aligned = Vec::with_capacity(t_len);
        for ti in 0..t_len {
            let ci = regulated_idx
                .get(ti)
                .copied()
                .unwrap_or_else(|| (ti * l) / t_len);
            aligned.push(char_ids[ci.min(l - 1)]);
        }

        let ids_t = Tensor::<2, Int>::from_data(TensorData::new(aligned, [1, t_len]), &infer_dev);
        let (h_cond, _prior, _dur, pred_f0, pred_vuv, pred_energy) =
            self.encode_with_prosody(ids_t, c_t);

        let f0_vec = pred_f0
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let vuv_vec = pred_vuv
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let en_vec = pred_energy
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let mut f0_sum = 0.0f32;
        let mut f0_cnt = 0.0f32;
        for (&f, &v) in f0_vec.iter().zip(vuv_vec.iter()) {
            let prob = 1.0 / (1.0 + (-v).exp());
            if prob > 0.35 && f.is_finite() {
                f0_sum += f;
                f0_cnt += 1.0;
            }
        }
        let mean_rel_f0 = if f0_cnt > 0.0 { f0_sum / f0_cnt } else { 0.0 };
        let mean_rel_energy = if en_vec.is_empty() {
            0.0
        } else {
            en_vec.iter().filter(|x| x.is_finite()).sum::<f32>() / en_vec.len() as f32
        };

        let mut rng = seed ^ 0xCF14_8701;
        let noise: Vec<f32> = (0..(t_len * VOICE_MEL_BANDS))
            .map(|_| next_standard_normal(&mut rng) * 0.667)
            .collect();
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
        Ok((out, t_len, mean_rel_energy, mean_rel_f0))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Configuration for M87 expressive NeuralVoice training.
#[derive(Debug, Clone)]
pub struct ExpressiveVoiceTrainConfig {
    pub epochs: usize,
    pub vocos_epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub t_fixed: usize,
    pub max_librispeech_clips: usize,
    pub max_speechcmd_clips: usize,
    pub optimizer: VocoderOptimizerKind,
    pub seed: u64,
}

impl Default for ExpressiveVoiceTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 24,
            vocos_epochs: 8,
            batch_size: 32,
            lr: 6.0e-4,
            t_fixed: 256,
            max_librispeech_clips: 2_700,
            max_speechcmd_clips: 1_200,
            optimizer: VocoderOptimizerKind::AdamW,
            seed: 87,
        }
    }
}

/// Summary metrics from `train_expressive_neural_voice`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpressiveVoiceTrainReport {
    pub num_clips: usize,
    pub librispeech_clips: usize,
    pub speechcmd_clips: usize,
    pub best_vocos_loss: f32,
    pub best_cfm_loss: f32,
    pub best_dur_loss: f32,
    pub best_f0_loss: f32,
    pub best_energy_loss: f32,
    pub elapsed_secs: f64,
}

struct ExpressiveTrainItem {
    mel: Vec<f32>,
    log_mag: Vec<f32>,
    cos_p: Vec<f32>,
    sin_p: Vec<f32>,
    raw_chars: Vec<i32>,
    raw_char_durs: Vec<f32>,
    raw_char_mask: Vec<f32>,
    frame_chars: Vec<i32>,
    rel_f0_gt: Vec<f32>,
    vuv_gt: Vec<f32>,
    rel_energy_gt: Vec<f32>,
    cond: [f32; VOICE_COND_DIM],
}

#[derive(Default)]
struct SpeakerProsodyStats {
    n: f64,
    f0_mean_sum: f64,
    f0_mean_sq: f64,
    f0_iqr_sum: f64,
    f0_iqr_sq: f64,
    rms_sum: f64,
    rms_sq: f64,
    rate_sum: f64,
    rate_sq: f64,
}

impl SpeakerProsodyStats {
    fn push(&mut self, f0_st: f32, f0_iqr: f32, rms_db: f32, cps: f32) {
        self.n += 1.0;
        self.f0_mean_sum += f0_st as f64;
        self.f0_mean_sq += (f0_st as f64).powi(2);
        self.f0_iqr_sum += f0_iqr as f64;
        self.f0_iqr_sq += (f0_iqr as f64).powi(2);
        self.rms_sum += rms_db as f64;
        self.rms_sq += (rms_db as f64).powi(2);
        self.rate_sum += cps as f64;
        self.rate_sq += (cps as f64).powi(2);
    }

    fn mean_std(sum: f64, sq: f64, n: f64, floor_std: f64) -> (f32, f32) {
        if n <= 1.0 {
            return (sum as f32, floor_std as f32);
        }
        let m = sum / n;
        let var = (sq / n - m * m).max(0.0);
        (m as f32, var.sqrt().max(floor_std) as f32)
    }
}

/// Trains `ExpressiveVoiceCfmModel` + warm-started `VoiceVocosModel` on permissive-tier
/// LibriSpeech `dev-clean` + Speech Commands train split without touching frozen `M64` `.bpk` files.
pub fn train_expressive_neural_voice(
    data_root: &Path,
    base_ckpt_dir: &Path,
    out_dir: &Path,
    cfg: &ExpressiveVoiceTrainConfig,
    device: &Device,
) -> Result<ExpressiveVoiceTrainReport, WorkspaceError> {
    use std::collections::HashMap;

    let t0 = Instant::now();
    std::fs::create_dir_all(out_dir)
        .map_err(|e| WorkspaceError::Store(format!("create out_dir failed: {e}")))?;

    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let t_fixed = cfg.t_fixed.clamp(80, VOICE_EXPRESSIVE_MAX_MEL_FRAMES);
    let datasets_root = neuroaxis_ingest::resolve_train_dir(data_root);

    let pad_or_crop = |src: &[f32], t_src: usize, feat: usize, pad_val: f32| -> Vec<f32> {
        let mut dst = vec![pad_val; t_fixed * feat];
        let copy_t = t_src.min(t_fixed);
        let copy_len = (copy_t * feat).min(src.len()).min(dst.len());
        dst[..copy_len].copy_from_slice(&src[..copy_len]);
        dst
    };

    // Raw pass: collect audio + transcripts + speaker IDs.
    struct RawClip {
        speaker_id: String,
        transcript: String,
        pcm: Vec<f32>,
        is_ls: bool,
    }
    let mut raw_clips = Vec::with_capacity(cfg.max_librispeech_clips + cfg.max_speechcmd_clips);
    let ls_train_dir = resolve_librispeech_split_dir(data_root, "dev-clean");
    let ls_eval_dir = resolve_librispeech_split_dir(data_root, "test-clean");
    let ls_train_meta = load_librispeech_wav_clips(&ls_train_dir, cfg.max_librispeech_clips);
    let ls_eval_meta = load_librispeech_wav_clips(&ls_eval_dir, 400);
    let spk_overlap = verify_speaker_disjoint(&ls_train_meta, &ls_eval_meta);
    if spk_overlap > 0 {
        return Err(WorkspaceError::Store(format!(
            "LibriSpeech train/eval speaker overlap detected: {spk_overlap}"
        )));
    }

    let mut librispeech_clips = 0usize;
    for clip in &ls_train_meta {
        let Ok((pcm, sr)) = read_wav_mono(&clip.wav_path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || pcm.len() < 4_800 {
            continue;
        }
        let max_samples = t_fixed * VOICE_HOP_SIZE;
        let cropped = if pcm.len() > max_samples {
            pcm[..max_samples].to_vec()
        } else {
            pcm
        };
        raw_clips.push(RawClip {
            speaker_id: format!("ls:{}", clip.speaker_id),
            transcript: clip.transcript.clone(),
            pcm: cropped,
            is_ls: true,
        });
        librispeech_clips += 1;
    }

    let speech_root = datasets_root.join("speech_commands_v2");
    let sc_wavs = load_speechcmd_split_files(&speech_root, false, 60);
    let mut speechcmd_clips = 0usize;
    for (word, path) in sc_wavs.iter().take(cfg.max_speechcmd_clips) {
        let Ok((pcm, sr)) = read_wav_mono(path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || pcm.len() < 3_200 {
            continue;
        }
        let spk = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split('_').next())
            .unwrap_or("unknown");
        raw_clips.push(RawClip {
            speaker_id: format!("sc:{spk}"),
            transcript: word.clone(),
            pcm,
            is_ls: false,
        });
        speechcmd_clips += 1;
    }

    if raw_clips.len() < cfg.batch_size * 2 {
        return Err(WorkspaceError::Store(format!(
            "insufficient expressive voice training clips ({})",
            raw_clips.len()
        )));
    }

    // Pass 1: speaker-relative Welford/moment stats for self-supervised affect tags.
    let mut spk_stats: HashMap<String, SpeakerProsodyStats> = HashMap::new();
    let mut raw_prosody = Vec::with_capacity(raw_clips.len());
    for rc in &raw_clips {
        let p = extract_raw_prosody(&rc.pcm, VOICE_SAMPLE_RATE);
        let dur_s = (rc.pcm.len() as f32 / VOICE_SAMPLE_RATE as f32).max(0.15);
        let cps = rc.transcript.chars().count() as f32 / dur_s;
        spk_stats
            .entry(rc.speaker_id.clone())
            .or_default()
            .push(p.f0_mean_st, p.f0_iqr_st, p.rms_db, cps);
        raw_prosody.push((p, cps));
    }

    // Pass 2: build aligned training items with speaker-relative targets & affect tags.
    let mut rng = cfg.seed ^ 0x87A1_0001;
    let mut items = Vec::with_capacity(raw_clips.len());
    for (rc, (p, cps)) in raw_clips.iter().zip(raw_prosody.iter()) {
        let st = spk_stats.get(&rc.speaker_id);
        let (f0_m, f0_s) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.f0_mean_sum, s.f0_mean_sq, s.n, 2.0))
            .unwrap_or((p.f0_mean_st, 3.0));
        let (iqr_m, iqr_s) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.f0_iqr_sum, s.f0_iqr_sq, s.n, 1.0))
            .unwrap_or((p.f0_iqr_st, 2.0));
        let (rms_m, rms_s) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.rms_sum, s.rms_sq, s.n, 3.0))
            .unwrap_or((p.rms_db, 6.0));
        let (cps_m, cps_s) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.rate_sum, s.rate_sq, s.n, 2.0))
            .unwrap_or((*cps, 3.0));

        let z_f0 = ((p.f0_mean_st - f0_m) / f0_s).clamp(-2.5, 2.5);
        let z_iqr = ((p.f0_iqr_st - iqr_m) / iqr_s).clamp(-2.5, 2.5);
        let z_rms = ((p.rms_db - rms_m) / rms_s).clamp(-2.5, 2.5);
        let z_cps = ((*cps - cps_m) / cps_s).clamp(-2.5, 2.5);

        let arousal_z = 0.35 * z_f0 + 0.25 * z_iqr + 0.25 * z_rms + 0.15 * z_cps;
        let arousal = (0.5 + 0.28 * arousal_z).clamp(0.05, 0.98);
        let valence = (0.20 * z_iqr + 0.10 * z_f0).clamp(-0.9, 0.9);
        let drop_cond = (splitmix64_next(&mut rng) % 100) < 15;
        let affect = if drop_cond {
            AffectSnapshot::default()
        } else {
            AffectSnapshot {
                arousal_load: arousal,
                valence,
                joy: valence.max(0.0) * 0.7,
                pain: (-valence).max(0.0) * 0.6,
                ..AffectSnapshot::default()
            }
        };
        let intent = if rc.transcript.ends_with('?') {
            DiscourseIntent::CuriosityQuestion
        } else if rc.is_ls {
            DiscourseIntent::RelationalAssertion
        } else {
            DiscourseIntent::GroundedQaAnswer
        };
        let req = VoiceSynthesisRequest {
            text: rc.transcript.clone(),
            lang: LanguageTag::en(),
            intent,
            affect,
            detail_anchor: None,
        };

        let (lm, cp, sp, mel, tf) = stft_features_16khz(&rc.pcm, t_fixed);
        let (f0_st_arr, vuv_arr, rms_arr) = extract_frame_prosody_targets(&rc.pcm, tf);
        let cids = encode_voice_chars(&rc.transcript);
        let char_durs = compute_monotonic_char_durations(&cids, &rms_arr, tf);
        let idx_map = length_regulate_indices(&char_durs, t_fixed);

        let mut fchars = vec![0i32; t_fixed];
        let mut rel_f0 = vec![0.0f32; t_fixed];
        let mut vuv_gt = vec![0.0f32; t_fixed];
        let mut rel_en = vec![0.0f32; t_fixed];
        for ti in 0..t_fixed {
            let ci = if ti < idx_map.len() {
                idx_map[ti].min(cids.len() - 1)
            } else {
                cids.len() - 1
            };
            fchars[ti] = cids[ci];
            if ti < tf {
                vuv_gt[ti] = vuv_arr[ti];
                if vuv_arr[ti] > 0.5 {
                    rel_f0[ti] = ((f0_st_arr[ti] - f0_m) / 12.0).clamp(-2.0, 2.0);
                }
                rel_en[ti] = ((rms_arr[ti] - rms_m) / 15.0).clamp(-2.5, 2.5);
            }
        }
        const L_MAX: usize = 96;
        let mut raw_chars = vec![0i32; L_MAX];
        let mut raw_char_durs = vec![0.0f32; L_MAX];
        let mut raw_char_mask = vec![0.0f32; L_MAX];
        for (ci, &ch) in cids.iter().take(L_MAX).enumerate() {
            raw_chars[ci] = ch;
            raw_char_durs[ci] = char_durs[ci].clamp(1.0, 24.0);
            raw_char_mask[ci] = 1.0;
        }
        items.push(ExpressiveTrainItem {
            mel: pad_or_crop(&mel, tf, VOICE_MEL_BANDS, -10.0),
            log_mag: pad_or_crop(&lm, tf, VOICE_N_BINS, -10.0),
            cos_p: pad_or_crop(&cp, tf, VOICE_N_BINS, 1.0),
            sin_p: pad_or_crop(&sp, tf, VOICE_N_BINS, 0.0),
            raw_chars,
            raw_char_durs,
            raw_char_mask,
            frame_chars: fchars,
            rel_f0_gt: rel_f0,
            vuv_gt,
            rel_energy_gt: rel_en,
            cond: build_voice_cond_vec(&req),
        });
    }

    let bs = cfg.batch_size.max(8);
    let mut order: Vec<usize> = (0..items.len()).collect();
    println!(
        "[M87 ExpressiveVoice] clips={} (librispeech={} speechcmd={}) spk_overlap={} t_fixed={} bs={} vocos_ep={} cfm_ep={} optim={}",
        items.len(),
        librispeech_clips,
        speechcmd_clips,
        spk_overlap,
        t_fixed,
        bs,
        cfg.vocos_epochs,
        cfg.epochs,
        cfg.optimizer.as_str()
    );

    // --- Stage 1: Warm-start Vocos from frozen voice_vocos_16k.bpk (read-only) ---
    let base_vocos_path = base_ckpt_dir.join("voice_vocos_16k.bpk");
    let exp_vocos_path = out_dir.join("voice_expressive_vocos_16k.bpk");
    let mut vocos = VoiceVocosModel::new(&VoiceVocosConfig::default(), &train_dev);
    if base_vocos_path.is_file() {
        if let Ok(loaded) = vocos.clone().load_checkpoint(&base_vocos_path) {
            vocos = loaded;
            println!("  [M87 Vocos] warm-started read-only from {}", base_vocos_path.display());
        }
    }
    let mut opt_v = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let mut best_vocos_loss = f32::INFINITY;
    for ep in 0..cfg.vocos_epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = (cfg.lr * 0.4)
            * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / cfg.vocos_epochs.max(1) as f64).cos()));
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut n_st = 0usize;
        for chunk in order.chunks_exact(bs) {
            let mut m_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut lm_flat = Vec::with_capacity(bs * t_fixed * VOICE_N_BINS);
            let mut cp_flat = Vec::with_capacity(bs * t_fixed * VOICE_N_BINS);
            let mut sp_flat = Vec::with_capacity(bs * t_fixed * VOICE_N_BINS);
            for &idx in chunk {
                m_flat.extend_from_slice(&items[idx].mel);
                lm_flat.extend_from_slice(&items[idx].log_mag);
                cp_flat.extend_from_slice(&items[idx].cos_p);
                sp_flat.extend_from_slice(&items[idx].sin_p);
            }
            let m_t = Tensor::<3>::from_data(TensorData::new(m_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev);
            let lm_t = Tensor::<3>::from_data(TensorData::new(lm_flat, [bs, t_fixed, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);
            let cp_t = Tensor::<3>::from_data(TensorData::new(cp_flat, [bs, t_fixed, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);
            let sp_t = Tensor::<3>::from_data(TensorData::new(sp_flat, [bs, t_fixed, VOICE_N_BINS]), &train_dev).cast(FloatDType::F32);

            let (p_lm, p_cp, p_sp) = vocos.forward(m_t);
            let l_mag = (p_lm.cast(FloatDType::F32) - lm_t).abs().mean();
            let phase_cos = (p_cp.cast(FloatDType::F32) * cp_t + p_sp.cast(FloatDType::F32) * sp_t).mean();
            let loss = l_mag + (phase_cos.neg() + 1.0).mul_scalar(0.25);
            loss_acc = loss_acc + loss.clone().detach();
            let grads = GradientsParams::from_grads(loss.backward(), &vocos);
            vocos = opt_v.step(lr, vocos, grads);
            n_st += 1;
        }
        let loss_sum = loss_acc
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(f32::NAN);
        let ep_loss = loss_sum / n_st.max(1) as f32;
        if ep_loss.is_finite() && ep_loss < best_vocos_loss {
            best_vocos_loss = ep_loss;
            vocos.valid().to_device(&infer_dev).save_checkpoint(&exp_vocos_path)?;
        }
        if (ep + 1) % 2 == 0 || ep + 1 == cfg.vocos_epochs {
            println!(
                "  [M87 Vocos ep {}/{}] loss={:.4} (best={:.4}) ({:.1}s)",
                ep + 1,
                cfg.vocos_epochs,
                ep_loss,
                best_vocos_loss,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    // --- Stage 2: Train ExpressiveVoiceCfmModel (`voice_expressive_cfm_16k.bpk`) ---
    let exp_cfm_path = out_dir.join("voice_expressive_cfm_16k.bpk");
    let mut cfm = ExpressiveVoiceCfmModel::new(&VoiceCfmConfig::default(), &train_dev);
    let mut opt_c = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let mut best_cfm_loss = f32::INFINITY;
    let mut best_dur_loss = f32::INFINITY;
    let mut best_f0_loss = f32::INFINITY;
    let mut best_energy_loss = f32::INFINITY;

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = cfg.lr
            * (0.08 + 0.92 * 0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / cfg.epochs.max(1) as f64).cos()));
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut dur_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut f0_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut en_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut n_st = 0usize;

        for chunk in order.chunks_exact(bs) {
            const L_MAX: usize = 96;
            let mut rch_flat = Vec::with_capacity(bs * L_MAX);
            let mut rdur_flat = Vec::with_capacity(bs * L_MAX);
            let mut rmask_flat = Vec::with_capacity(bs * L_MAX);
            let mut ch_flat = Vec::with_capacity(bs * t_fixed);
            let mut c_flat = Vec::with_capacity(bs * VOICE_COND_DIM);
            let mut f0_flat = Vec::with_capacity(bs * t_fixed);
            let mut vuv_flat = Vec::with_capacity(bs * t_fixed);
            let mut en_flat = Vec::with_capacity(bs * t_fixed);
            let mut x1_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut xt_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut ut_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut t_vals = Vec::with_capacity(bs);
            let sigma_min = 1.0e-4f32;

            for &idx in chunk {
                let it = &items[idx];
                rch_flat.extend_from_slice(&it.raw_chars);
                rdur_flat.extend_from_slice(&it.raw_char_durs);
                rmask_flat.extend_from_slice(&it.raw_char_mask);
                ch_flat.extend_from_slice(&it.frame_chars);
                c_flat.extend_from_slice(&it.cond);
                f0_flat.extend_from_slice(&it.rel_f0_gt);
                vuv_flat.extend_from_slice(&it.vuv_gt);
                en_flat.extend_from_slice(&it.rel_energy_gt);
                let t = (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32))
                    .clamp(1.0e-3, 0.999);
                t_vals.push(t);
                for &x1 in &it.mel {
                    let x0 = next_standard_normal(&mut rng) * 0.667;
                    let xt = (1.0 - (1.0 - sigma_min) * t) * x0 + t * x1;
                    let ut = x1 - (1.0 - sigma_min) * x0;
                    x1_flat.push(x1);
                    xt_flat.push(xt);
                    ut_flat.push(ut);
                }
            }

            let rch_t = Tensor::<2, Int>::from_data(TensorData::new(rch_flat, [bs, L_MAX]), &train_dev);
            let rdur_t = Tensor::<2>::from_data(TensorData::new(rdur_flat, [bs, L_MAX]), &train_dev).cast(FloatDType::F32);
            let rmask_t = Tensor::<2>::from_data(TensorData::new(rmask_flat, [bs, L_MAX]), &train_dev).cast(FloatDType::F32);
            let ch_t = Tensor::<2, Int>::from_data(TensorData::new(ch_flat, [bs, t_fixed]), &train_dev);
            let c_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOICE_COND_DIM]), &train_dev);
            let f0_t = Tensor::<2>::from_data(TensorData::new(f0_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let vuv_t = Tensor::<2>::from_data(TensorData::new(vuv_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let en_t = Tensor::<2>::from_data(TensorData::new(en_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let x1_t = Tensor::<3>::from_data(TensorData::new(x1_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);
            let xt_t = Tensor::<3>::from_data(TensorData::new(xt_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev);
            let ut_t = Tensor::<3>::from_data(TensorData::new(ut_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);

            let (h_cond, prior_mel, _p_dur, p_f0, p_vuv, p_en) =
                cfm.encode_with_prosody(ch_t, c_t.clone());
            // Train `dur_head` on the exact unpadded char-level sequence used at inference!
            let p_char_dur = cfm.predict_char_durations(rch_t, c_t).cast(FloatDType::F32);
            let rmask_sum = rmask_t.clone().sum().clamp_min(1.0);
            let l_dur = ((p_char_dur - rdur_t).abs() * rmask_t).sum() / rmask_sum;
            let v_pred = cfm.predict_velocity(xt_t, &h_cond, &t_vals).cast(FloatDType::F32);
            let l_cfm = (v_pred - ut_t).powf_scalar(2.0).mean();
            let l_prior = (prior_mel.cast(FloatDType::F32) - x1_t).abs().mean().mul_scalar(0.5);
            let p_f0_f = p_f0.cast(FloatDType::F32);
            let f0_denom = vuv_t.clone().sum().clamp_min(1.0);
            let l_f0 = ((p_f0_f - f0_t).abs() * vuv_t.clone()).sum() / f0_denom;
            let p_vuv_prob = activation::sigmoid(p_vuv.cast(FloatDType::F32)).clamp(1.0e-4, 1.0 - 1.0e-4);
            let l_vuv = (vuv_t.clone() * p_vuv_prob.clone().log()
                + (vuv_t.neg() + 1.0) * (p_vuv_prob.neg() + 1.0).log())
            .neg()
            .mean();
            let l_en = (p_en.cast(FloatDType::F32) - en_t).abs().mean();

            let loss = l_cfm
                + l_prior
                + l_dur.clone().mul_scalar(0.35)
                + l_f0.clone().mul_scalar(0.60)
                + l_vuv.mul_scalar(0.25)
                + l_en.clone().mul_scalar(0.60);

            loss_acc = loss_acc + loss.clone().detach();
            dur_acc = dur_acc + l_dur.detach();
            f0_acc = f0_acc + l_f0.detach();
            en_acc = en_acc + l_en.detach();
            n_st += 1;

            let grads = GradientsParams::from_grads(loss.backward(), &cfm);
            cfm = opt_c.step(lr, cfm, grads);
        }
        let packed = Tensor::cat(vec![loss_acc, dur_acc, f0_acc, en_acc], 0)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let loss_sum = packed.first().copied().unwrap_or(f32::NAN);
        let dur_sum = packed.get(1).copied().unwrap_or(0.0);
        let f0_sum = packed.get(2).copied().unwrap_or(0.0);
        let en_sum = packed.get(3).copied().unwrap_or(0.0);
        let ep_loss = loss_sum / n_st.max(1) as f32;
        let ep_dur = dur_sum / n_st.max(1) as f32;
        let ep_f0 = f0_sum / n_st.max(1) as f32;
        let ep_en = en_sum / n_st.max(1) as f32;
        if ep_loss.is_finite() && ep_loss < best_cfm_loss {
            best_cfm_loss = ep_loss;
            best_dur_loss = ep_dur;
            best_f0_loss = ep_f0;
            best_energy_loss = ep_en;
            cfm.valid().to_device(&infer_dev).save_checkpoint(&exp_cfm_path)?;
        }
        if (ep + 1) % 4 == 0 || ep + 1 == cfg.epochs {
            println!(
                "  [M87 ExpressiveCFM ep {}/{}] loss={:.4} dur={:.3} f0={:.3} en={:.3} (best={:.4}) ({:.1}s)",
                ep + 1,
                cfg.epochs,
                ep_loss,
                ep_dur,
                ep_f0,
                ep_en,
                best_cfm_loss,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    Ok(ExpressiveVoiceTrainReport {
        num_clips: items.len(),
        librispeech_clips,
        speechcmd_clips,
        best_vocos_loss,
        best_cfm_loss,
        best_dur_loss,
        best_f0_loss,
        best_energy_loss,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Held-out expressive prosody & intelligibility benchmark report (`M87`, `AUDIO-3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceExpressiveBenchReport {
    pub mode: String,
    pub expressive_loaded: bool,
    pub speaker_overlap: usize,
    // Affect sweep (arousal 0.1 / 0.5 / 0.9 across 12 held-out sentences)
    pub f0_mean_hz_by_arousal: [f32; 3],
    pub f0_iqr_st_by_arousal: [f32; 3],
    pub rms_db_by_arousal: [f32; 3],
    pub cps_by_arousal: [f32; 3],
    pub mel_l1_high_vs_low: f32,
    pub f0_monotone: bool,
    pub energy_monotone: bool,
    pub cps_monotone: bool,
    // Speech Commands held-out (n=20)
    pub speechcmd_n: usize,
    pub speechcmd_mcd_db: f32,
    pub speechcmd_stft_sc: f32,
    pub speechcmd_rt_cer: f32,
    pub speechcmd_rtf: f32,
    // LibriSpeech test-clean held-out (n=20, speaker-disjoint)
    pub libri_n: usize,
    pub libri_mcd_db: f32,
    pub libri_stft_sc: f32,
    pub libri_rt_cer: f32,
    pub libri_rtf: f32,
    // Safety
    pub sleep_zero_leaks: bool,
    pub klatt_failover_ok: bool,
    pub elapsed_secs: f64,
}

const M87_AFFECT_SWEEP_SENTENCES: [&str; 12] = [
    "the bright morning light filled the quiet valley.",
    "please check the sensor reading before moving forward.",
    "we found a narrow bridge across the cold stream.",
    "the old wooden gate opened into a small garden.",
    "keep your voice steady when explaining the plan.",
    "heavy rain fell across the station platform.",
    "a sudden wind swept over the rocky ridge.",
    "she placed the glass jar beside the window.",
    "follow the gravel trail until the trees clear.",
    "the engine started smoothly on the second try.",
    "watch the shadows grow longer near the river.",
    "every detail matters during the final test.",
];

/// Runs the `M87` expressive prosody & round-trip intelligibility benchmark.
pub fn run_voice_expressive_bench(
    data_root: &Path,
    ckpt_dir: &Path,
    expressive: bool,
    device: &Device,
) -> Result<VoiceExpressiveBenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let infer_dev = device.clone().without_autodiff();
    let synth = if expressive {
        NeuralVoiceSynthesizer::load_expressive_or_fallback(
            VoiceProsodyConfig::default(),
            ckpt_dir,
            infer_dev.clone(),
        )
    } else {
        NeuralVoiceSynthesizer::load_or_fallback(
            VoiceProsodyConfig::default(),
            ckpt_dir,
            infer_dev.clone(),
        )
    };
    let expressive_loaded = synth.is_expressive_loaded();

    // Optional FastConformer-CTC for round-trip CER.
    let speech_ckpt = ckpt_dir.join("speech_stream_512d.bpk");
    let speech_enc = if speech_ckpt.is_file() {
        StreamingSpeechEncoder::new(&StreamingSpeechConfig::default(), &infer_dev)
            .load_checkpoint(&speech_ckpt)
            .ok()
    } else {
        None
    };

    // 1. Affect controllability sweep across 12 held-out sentences.
    let levels = [0.1f32, 0.5f32, 0.9f32];
    let mut f0_m = [0.0f32; 3];
    let mut f0_iqr = [0.0f32; 3];
    let mut rms_db = [0.0f32; 3];
    let mut cps = [0.0f32; 3];
    let mut mel_l1_sum = 0.0f32;

    for sentence in M87_AFFECT_SWEEP_SENTENCES {
        let mut low_mel: Option<Vec<f32>> = None;
        let mut high_mel: Option<Vec<f32>> = None;
        for (li, &ar) in levels.iter().enumerate() {
            let sp = synth.synthesize(&VoiceSynthesisRequest {
                text: sentence.to_string(),
                lang: LanguageTag::en(),
                intent: DiscourseIntent::RelationalAssertion,
                affect: AffectSnapshot {
                    arousal_load: ar,
                    valence: (ar - 0.5) * 1.4,
                    joy: (ar - 0.5).max(0.0),
                    pain: (0.5 - ar).max(0.0),
                    ..AffectSnapshot::default()
                },
                detail_anchor: None,
            });
            let rp = extract_raw_prosody(&sp.pcm_f32, VOICE_SAMPLE_RATE);
            f0_m[li] += rp.f0_mean_hz;
            f0_iqr[li] += rp.f0_iqr_st;
            rms_db[li] += rp.rms_db;
            cps[li] += sentence.chars().count() as f32 / sp.duration_secs.max(0.1);
            if li == 0 || li == 2 {
                let (_, _, _, mel, tf) = stft_features_16khz(&sp.pcm_f32, 160);
                let cropped = mel[..(tf.min(160) * VOICE_MEL_BANDS)].to_vec();
                if li == 0 {
                    low_mel = Some(cropped);
                } else {
                    high_mel = Some(cropped);
                }
            }
        }
        if let (Some(lm), Some(hm)) = (low_mel, high_mel) {
            let n = lm.len().min(hm.len()).max(1);
            let l1 = lm
                .iter()
                .zip(hm.iter())
                .take(n)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / n as f32;
            mel_l1_sum += l1;
        }
    }
    let ns = M87_AFFECT_SWEEP_SENTENCES.len() as f32;
    for li in 0..3 {
        f0_m[li] /= ns;
        f0_iqr[li] /= ns;
        rms_db[li] /= ns;
        cps[li] /= ns;
    }
    let mel_l1_high_vs_low = mel_l1_sum / ns;
    let f0_monotone = f0_m[0] < f0_m[1] && f0_m[1] < f0_m[2];
    let energy_monotone = rms_db[0] < rms_db[1] && rms_db[1] < rms_db[2];
    let cps_monotone = cps[0] < cps[1] && cps[1] < cps[2];

    // 2. Held-out Speech Commands (n=20)
    let sc_eval_root = neuroaxis_ingest::resolve_eval_speechcmd_dir(data_root);
    let sc_files = load_speechcmd_split_files(&sc_eval_root, true, 5);
    let mut sc_mcd = 0.0f32;
    let mut sc_sc = 0.0f32;
    let mut sc_cer = 0.0f32;
    let mut sc_wall = 0.0f32;
    let mut sc_dur = 0.0f32;
    let mut sc_n = 0usize;
    for (word, path) in sc_files.iter().take(20) {
        let Ok((real_pcm, sr)) = read_wav_mono(path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || real_pcm.is_empty() {
            continue;
        }
        let tv = Instant::now();
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: word.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        sc_wall += tv.elapsed().as_secs_f32();
        sc_dur += sp.duration_secs.max(0.05);
        let (mcd, sc) = compute_voice_acoustic_metrics(&real_pcm, &sp.pcm_f32);
        sc_mcd += mcd;
        sc_sc += sc;
        if let Some(ref enc) = speech_enc {
            if let Ok((_e, hyp, _)) = enc.encode_waveform(&sp.pcm_f32, VOICE_SAMPLE_RATE, &infer_dev) {
                sc_cer += char_error_rate(word, &hyp);
            }
        }
        sc_n += 1;
    }

    // 3. Held-out LibriSpeech test-clean (n=20, speaker-disjoint check)
    let ls_train_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "dev-clean"),
        2_700,
    );
    let ls_eval_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "test-clean"),
        200,
    );
    let speaker_overlap = verify_speaker_disjoint(&ls_train_meta, &ls_eval_meta);
    let mut ls_mcd = 0.0f32;
    let mut ls_sc = 0.0f32;
    let mut ls_cer = 0.0f32;
    let mut ls_wall = 0.0f32;
    let mut ls_dur = 0.0f32;
    let mut ls_n = 0usize;
    for clip in ls_eval_meta.iter().take(20) {
        let Ok((real_pcm, sr)) = read_wav_mono(&clip.wav_path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || real_pcm.is_empty() {
            continue;
        }
        let max_s = VOICE_EXPRESSIVE_MAX_MEL_FRAMES * VOICE_HOP_SIZE;
        let real_crop = &real_pcm[..real_pcm.len().min(max_s)];
        let tv = Instant::now();
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: clip.transcript.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        ls_wall += tv.elapsed().as_secs_f32();
        ls_dur += sp.duration_secs.max(0.05);
        let (mcd, sc) = compute_voice_acoustic_metrics(real_crop, &sp.pcm_f32);
        ls_mcd += mcd;
        ls_sc += sc;
        if let Some(ref enc) = speech_enc {
            if let Ok((_e, hyp, _)) = enc.encode_waveform(&sp.pcm_f32, VOICE_SAMPLE_RATE, &infer_dev) {
                ls_cer += char_error_rate(&clip.transcript, &hyp);
            }
        }
        ls_n += 1;
    }

    // 4. Safety checks
    let sleep_sp = synth.synthesize(&VoiceSynthesisRequest {
        text: "Silent during sleep.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::SleepConsolidation,
        affect: AffectSnapshot::default(),
        detail_anchor: None,
    });
    let fallback = NeuralVoiceSynthesizer::load_expressive_or_fallback(
        VoiceProsodyConfig::default(),
        Path::new("/nonexistent_neuroaxis_m87_dir"),
        infer_dev,
    );
    let fb_sp = fallback.synthesize(&VoiceSynthesisRequest {
        text: "Fallback active.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: AffectSnapshot::default(),
        detail_anchor: None,
    });

    Ok(VoiceExpressiveBenchReport {
        mode: if expressive {
            "expressive".to_string()
        } else {
            "baseline_m64".to_string()
        },
        expressive_loaded,
        speaker_overlap,
        f0_mean_hz_by_arousal: f0_m,
        f0_iqr_st_by_arousal: f0_iqr,
        rms_db_by_arousal: rms_db,
        cps_by_arousal: cps,
        mel_l1_high_vs_low,
        f0_monotone,
        energy_monotone,
        cps_monotone,
        speechcmd_n: sc_n,
        speechcmd_mcd_db: if sc_n > 0 { sc_mcd / sc_n as f32 } else { 0.0 },
        speechcmd_stft_sc: if sc_n > 0 { sc_sc / sc_n as f32 } else { 0.0 },
        speechcmd_rt_cer: if sc_n > 0 { sc_cer / sc_n as f32 } else { 1.0 },
        speechcmd_rtf: sc_wall / sc_dur.max(0.05),
        libri_n: ls_n,
        libri_mcd_db: if ls_n > 0 { ls_mcd / ls_n as f32 } else { 0.0 },
        libri_stft_sc: if ls_n > 0 { ls_sc / ls_n as f32 } else { 0.0 },
        libri_rt_cer: if ls_n > 0 { ls_cer / ls_n as f32 } else { 1.0 },
        libri_rtf: ls_wall / ls_dur.max(0.05),
        sleep_zero_leaks: sleep_sp.pcm_f32.is_empty(),
        klatt_failover_ok: !fallback.is_neural_loaded() && !fb_sp.pcm_f32.is_empty(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn print_voice_expressive_bench_report(rep: &VoiceExpressiveBenchReport) {
    println!("\n=== M87 Voice Expressive Benchmark ({}) ===", rep.mode);
    println!(
        "  expressive_loaded={} | speaker_overlap={} | elapsed={:.2}s",
        rep.expressive_loaded, rep.speaker_overlap, rep.elapsed_secs
    );
    println!(
        "  Affect Sweep (arousal 0.1 / 0.5 / 0.9 across 12 held-out sentences):"
    );
    println!(
        "    F0 mean (Hz): {:.1} / {:.1} / {:.1}  (monotone={})",
        rep.f0_mean_hz_by_arousal[0],
        rep.f0_mean_hz_by_arousal[1],
        rep.f0_mean_hz_by_arousal[2],
        rep.f0_monotone
    );
    println!(
        "    F0 IQR  (st): {:.2} / {:.2} / {:.2}",
        rep.f0_iqr_st_by_arousal[0], rep.f0_iqr_st_by_arousal[1], rep.f0_iqr_st_by_arousal[2]
    );
    println!(
        "    RMS     (dB): {:.2} / {:.2} / {:.2}  (monotone={})",
        rep.rms_db_by_arousal[0], rep.rms_db_by_arousal[1], rep.rms_db_by_arousal[2], rep.energy_monotone
    );
    println!(
        "    Rate   (cps): {:.2} / {:.2} / {:.2}  (monotone={})",
        rep.cps_by_arousal[0], rep.cps_by_arousal[1], rep.cps_by_arousal[2], rep.cps_monotone
    );
    println!("    mel L1 (high vs low): {:.4}", rep.mel_l1_high_vs_low);
    println!(
        "  SpeechCmd (n={}): MCD={:.2} dB | SC={:.3} | rt_CER={:.3} | RTF={:.4}",
        rep.speechcmd_n, rep.speechcmd_mcd_db, rep.speechcmd_stft_sc, rep.speechcmd_rt_cer, rep.speechcmd_rtf
    );
    println!(
        "  LibriSpeech test-clean (n={}): MCD={:.2} dB | SC={:.3} | rt_CER={:.3} | RTF={:.4}",
        rep.libri_n, rep.libri_mcd_db, rep.libri_stft_sc, rep.libri_rt_cer, rep.libri_rtf
    );
    println!(
        "  Safety: sleep_zero_leaks={} | klatt_failover_ok={}",
        rep.sleep_zero_leaks, rep.klatt_failover_ok
    );
}

#[cfg(test)]
mod m87_tests {
    use super::*;

    #[test]
    fn m87_expressive_cfm_forward_length_regulator_and_klatt_failover() {
        let device = Device::flex();
        device.seed(8701);
        let cfm = ExpressiveVoiceCfmModel::new(&VoiceCfmConfig::tiny_for_test(), &device);
        let vocos = VoiceVocosModel::new(&VoiceVocosConfig::tiny_for_test(), &device);
        let synth = NeuralVoiceSynthesizer {
            cfm: None,
            expressive_cfm: Some(cfm),
            speaker_cfm: None,
            vocos: Some(vocos),
            device: device.clone(),
            klatt_fallback: FormantVoiceSynthesizer::default(),
            ode_steps: 3,
        };
        assert!(synth.is_expressive_loaded());
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "Testing expressive voice.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot {
                arousal_load: 0.85,
                valence: 0.5,
                ..AffectSnapshot::default()
            },
            detail_anchor: None,
        });
        assert!(!sp.pcm_f32.is_empty());
        assert!(sp.pcm_f32.iter().all(|s| s.is_finite()));
        assert!(sp.peak_abs <= 0.98);

        let durs = vec![2.2, 3.8, 1.4, 4.1];
        let idx = length_regulate_indices(&durs, 10);
        assert_eq!(idx.len(), 10);
        assert!(idx.windows(2).all(|w| w[0] <= w[1]));

        let fb = NeuralVoiceSynthesizer::load_expressive_or_fallback(
            VoiceProsodyConfig::default(),
            Path::new("/nonexistent_m87_dir"),
            device,
        );
        assert!(!fb.is_expressive_loaded());
        assert!(!fb.is_neural_loaded());
    }

    #[test]
    fn m87_speaker_disjoint_split_and_prosody_targets_finite() {
        let n = 8_000usize;
        let pcm: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 180.0 * (i as f32 / VOICE_SAMPLE_RATE as f32)).sin())
            .collect();
        let tf = 40usize;
        let (f0_st, vuv, rms_db) = extract_frame_prosody_targets(&pcm, tf);
        assert_eq!(f0_st.len(), tf);
        assert_eq!(vuv.len(), tf);
        assert_eq!(rms_db.len(), tf);
        assert!(f0_st.iter().all(|v| v.is_finite()));
        assert!(vuv.iter().any(|&v| v > 0.5));
        assert!(rms_db.iter().all(|v| v.is_finite()));

        let cids = encode_voice_chars("hello");
        let durs = compute_monotonic_char_durations(&cids, &rms_db, tf);
        assert_eq!(durs.len(), cids.len());
        assert!(durs.iter().all(|d| d.is_finite() && *d > 0.0));
        let sum_d: f32 = durs.iter().sum();
        assert!((sum_d - tf as f32).abs() < 1.0);
    }
}

// =============================================================================
// Milestone 88 (AUDIO-4): Speaker-Conditioned Synthesis & Consented Imitation
// =============================================================================

/// Dimension of pooled speaker embeddings from frozen `M79` `speaker_encoder_192d.bpk`.
pub const SPEAKER_VOICE_EMBED_DIM: usize = 192;

/// Policy error returned when [`DiscourseIntent::ConsentedImitation`] lacks valid ToM consent.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VoiceImitationPolicyError {
    #[error("consented imitation requires an explicit target speaker ConceptId")]
    MissingSpeakerTarget,
    #[error("voice imitation refused: no consent record for speaker {0:?}")]
    ConsentMissing(ConceptId),
    #[error("voice imitation refused: consent revoked/denied for speaker {0:?}")]
    ConsentRevoked(ConceptId),
}

/// Result of consent-checked synthesis (`M88`).
#[derive(Debug, Clone)]
pub struct ConsentedSynthesisOutcome {
    pub speech: SynthesizedSpeech,
    pub disclosure_watermarked: bool,
}

/// Applies a low-amplitude (`-42 dBFS`, `14.5 kHz`) near-ultrasonic disclosure watermark tone
/// to imitated speech when `disclosure_required == true` (`M88`).
pub fn apply_imitation_watermark(pcm: &mut [f32]) {
    let amp = 0.008f32;
    let freq = 14_500.0f32;
    for (i, s) in pcm.iter_mut().enumerate() {
        let t = i as f32 / VOICE_SAMPLE_RATE as f32;
        let carrier = (2.0 * PI * freq * t).sin();
        let mod_gate = if (i / 1600) % 2 == 0 { 1.0 } else { 0.35 };
        *s = (*s + amp * mod_gate * carrier).clamp(-0.98, 0.98);
    }
}

/// Pure-DSP `80d` (40-band mean + 40-band std) L2-normalized log-mel spectral-timbre descriptor
/// used as a **non-circular independent SECS** (`R-173`, zero shared weights with `M79`).
pub fn extract_indep_log_mel_stats_80d(pcm: &[f32]) -> Vec<f32> {
    let (_, _, _, mel, tf) = stft_features_16khz(pcm, 320);
    let mut out = vec![0.0f32; VOICE_MEL_BANDS * 2];
    let n = tf.max(1) as f32;
    for b in 0..VOICE_MEL_BANDS {
        let mut sum = 0.0f32;
        let mut sq = 0.0f32;
        for t in 0..tf {
            let v = mel.get(t * VOICE_MEL_BANDS + b).copied().unwrap_or(-10.0);
            sum += v;
            sq += v * v;
        }
        let mean = sum / n;
        let var = (sq / n - mean * mean).max(0.0);
        out[b] = mean;
        out[VOICE_MEL_BANDS + b] = var.sqrt();
    }
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1.0e-6 {
        for v in &mut out {
            *v /= norm;
        }
    }
    out
}

/// Speaker-conditioned `OT-CFM` acoustic model (`M88`, `AUDIO-4`).
///
/// Uses FiLM conditioning (`(1 + 0.5 * tanh(gamma)) * h + beta`) from a pooled `192d` speaker
/// vector passed via the existing `detail_anchor` hook (zero new plane, no mel-prompt inpainting).
/// Training applies `30–50%` speaker dropout toward the zero `self_persona` vector.
#[derive(Module, Debug)]
pub struct SpeakerVoiceCfmModel {
    char_embed: Embedding,
    cond_proj: Linear,
    spk_film_enc: Linear,
    enc_blocks: Vec<VocosConvNeXtBlock>,
    dur_head: Linear,
    f0_head: Linear,
    energy_head: Linear,
    prosody_proj: Linear,
    prior_mel_head: Linear,
    x_in_proj: Linear,
    t_fc1: Linear,
    t_fc2: Linear,
    spk_film_flow: Linear,
    flow_blocks: Vec<VocosConvNeXtBlock>,
    flow_norm: LayerNorm,
    vel_head: Linear,
    d_model: usize,
}

impl SpeakerVoiceCfmModel {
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
            spk_film_enc: LinearConfig::new(SPEAKER_VOICE_EMBED_DIM, cfg.d_model * 2).init(device),
            enc_blocks,
            dur_head: LinearConfig::new(cfg.d_model, 1).init(device),
            f0_head: LinearConfig::new(cfg.d_model, 2).init(device),
            energy_head: LinearConfig::new(cfg.d_model, 1).init(device),
            prosody_proj: LinearConfig::new(3, cfg.d_model).init(device),
            prior_mel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            x_in_proj: LinearConfig::new(VOICE_MEL_BANDS, cfg.d_model).init(device),
            t_fc1: LinearConfig::new(64, cfg.d_model).init(device),
            t_fc2: LinearConfig::new(cfg.d_model, cfg.d_model).init(device),
            spk_film_flow: LinearConfig::new(SPEAKER_VOICE_EMBED_DIM, cfg.d_model * 2).init(device),
            flow_blocks,
            flow_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vel_head: LinearConfig::new(cfg.d_model, VOICE_MEL_BANDS).init(device),
            d_model: cfg.d_model,
        }
    }

    fn apply_film(h: Tensor<3>, film_params: Tensor<2>, d_model: usize) -> Tensor<3> {
        let [b, _t, _d] = h.dims();
        let gamma = activation::tanh(
            film_params
                .clone()
                .slice([0..b, 0..d_model])
                .reshape([b, 1, d_model]),
        )
        .mul_scalar(0.5)
            + 1.0;
        let beta = film_params
            .slice([0..b, d_model..(d_model * 2)])
            .reshape([b, 1, d_model]);
        h * gamma + beta
    }

    pub fn encode_with_speaker_prosody(
        &self,
        frame_char_ids: Tensor<2, Int>,
        cond: Tensor<2>,
        spk_emb: Tensor<2>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
        let [b, t] = frame_char_ids.dims();
        let c = self.cond_proj.forward(cond).reshape([b, 1, self.d_model]);
        let film = self.spk_film_enc.forward(spk_emb);
        let mut h = Self::apply_film(self.char_embed.forward(frame_char_ids) + c, film, self.d_model);
        for blk in &self.enc_blocks {
            h = blk.forward(h);
        }
        let pred_dur = activation::softplus(self.dur_head.forward(h.clone()).reshape([b, t]), 1.0);
        let f0_out = self.f0_head.forward(h.clone());
        let pred_f0 = f0_out.clone().slice([0..b, 0..t, 0..1]).reshape([b, t]);
        let pred_vuv = f0_out.slice([0..b, 0..t, 1..2]).reshape([b, t]);
        let pred_energy = self.energy_head.forward(h.clone()).reshape([b, t]);

        let vuv_prob = activation::sigmoid(pred_vuv.clone());
        let p_in = Tensor::cat(
            vec![
                pred_f0.clone().reshape([b, t, 1]),
                vuv_prob.reshape([b, t, 1]),
                pred_energy.clone().reshape([b, t, 1]),
            ],
            2,
        );
        let h_cond = h + self.prosody_proj.forward(p_in);
        let prior_mel = self.prior_mel_head.forward(h_cond.clone());
        (h_cond, prior_mel, pred_dur, pred_f0, pred_vuv, pred_energy)
    }

    pub fn predict_char_durations_with_speaker(
        &self,
        char_ids: Tensor<2, Int>,
        cond: Tensor<2>,
        spk_emb: Tensor<2>,
    ) -> Tensor<2> {
        let [b, l] = char_ids.dims();
        let c = self.cond_proj.forward(cond).reshape([b, 1, self.d_model]);
        let film = self.spk_film_enc.forward(spk_emb);
        let mut h = Self::apply_film(self.char_embed.forward(char_ids) + c, film, self.d_model);
        for blk in &self.enc_blocks {
            h = blk.forward(h);
        }
        activation::softplus(self.dur_head.forward(h).reshape([b, l]), 1.0)
    }

    pub fn predict_velocity_with_speaker(
        &self,
        x_t: Tensor<3>,
        h_cond: &Tensor<3>,
        spk_emb: &Tensor<2>,
        t_vals: &[f32],
    ) -> Tensor<3> {
        let [b, _t, _f] = x_t.dims();
        let device = x_t.device();
        let t_sin = sinusoidal_flow_t(t_vals, 64);
        let t_in = Tensor::<2>::from_data(TensorData::new(t_sin, [b, 64]), &device);
        let t_emb = self
            .t_fc2
            .forward(activation::gelu(self.t_fc1.forward(t_in)))
            .reshape([b, 1, self.d_model]);
        let film = self.spk_film_flow.forward(spk_emb.clone());
        let mut h = Self::apply_film(self.x_in_proj.forward(x_t) + h_cond.clone() + t_emb, film, self.d_model);
        for blk in &self.flow_blocks {
            h = blk.forward(h);
        }
        self.vel_head.forward(self.flow_norm.forward(h))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_mel_speaker(
        &self,
        char_ids: &[i32],
        cond: &[f32; VOICE_COND_DIM],
        spk_emb: &[f32; SPEAKER_VOICE_EMBED_DIM],
        max_frames: usize,
        n_steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<(Vec<f32>, usize, f32, f32), WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let l = char_ids.len().max(1);
        let c_t = Tensor::<2>::from_data(TensorData::new(cond.to_vec(), [1, VOICE_COND_DIM]), &infer_dev);
        let s_t = Tensor::<2>::from_data(TensorData::new(spk_emb.to_vec(), [1, SPEAKER_VOICE_EMBED_DIM]), &infer_dev);
        let raw_ids_t = Tensor::<2, Int>::from_data(TensorData::new(char_ids.to_vec(), [1, l]), &infer_dev);
        let pred_durs = self
            .predict_char_durations_with_speaker(raw_ids_t, c_t.clone(), s_t.clone())
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let regulated_idx = length_regulate_indices(&pred_durs, max_frames);
        let t_len = regulated_idx.len().clamp(16, max_frames.max(16));
        let mut aligned = Vec::with_capacity(t_len);
        for ti in 0..t_len {
            let ci = regulated_idx
                .get(ti)
                .copied()
                .unwrap_or_else(|| (ti * l) / t_len);
            aligned.push(char_ids[ci.min(l - 1)]);
        }

        let ids_t = Tensor::<2, Int>::from_data(TensorData::new(aligned, [1, t_len]), &infer_dev);
        let (h_cond, _prior, _dur, pred_f0, pred_vuv, pred_energy) =
            self.encode_with_speaker_prosody(ids_t, c_t, s_t.clone());

        let f0_vec = pred_f0.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let vuv_vec = pred_vuv.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let en_vec = pred_energy.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let mut f0_sum = 0.0f32;
        let mut f0_cnt = 0.0f32;
        for (&f, &v) in f0_vec.iter().zip(vuv_vec.iter()) {
            let prob = 1.0 / (1.0 + (-v).exp());
            if prob > 0.35 && f.is_finite() {
                f0_sum += f;
                f0_cnt += 1.0;
            }
        }
        let mean_rel_f0 = if f0_cnt > 0.0 { f0_sum / f0_cnt } else { 0.0 };
        let mean_rel_energy = if en_vec.is_empty() {
            0.0
        } else {
            en_vec.iter().filter(|x| x.is_finite()).sum::<f32>() / en_vec.len() as f32
        };

        let mut rng = seed ^ 0xCF14_8801;
        let noise: Vec<f32> = (0..(t_len * VOICE_MEL_BANDS))
            .map(|_| next_standard_normal(&mut rng) * 0.667)
            .collect();
        let mut x = Tensor::<3>::from_data(TensorData::new(noise, [1, t_len, VOICE_MEL_BANDS]), &infer_dev);
        let steps = n_steps.clamp(2, 16);
        let s_sway = -0.5f32;
        let sway = |u: f32| -> f32 { (u + s_sway * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0) };
        for k in 0..steps {
            let t0 = sway(k as f32 / steps as f32);
            let t1 = sway((k + 1) as f32 / steps as f32);
            let dt = (t1 - t0).max(1e-4);
            let v = self.predict_velocity_with_speaker(x.clone(), &h_cond, &s_t, &[t0]);
            x = x + v.mul_scalar(dt);
        }
        let mut out = x.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for v in &mut out {
            *v = v.clamp(-10.0, 5.0);
        }
        Ok((out, t_len, mean_rel_energy, mean_rel_f0))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Configuration for `M88` speaker-conditioned voice training.
#[derive(Debug, Clone)]
pub struct SpeakerVoiceTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub t_fixed: usize,
    pub speaker_dropout: f32,
    pub max_librispeech_clips: usize,
    pub max_speechcmd_clips: usize,
    pub optimizer: VocoderOptimizerKind,
    pub seed: u64,
}

impl Default for SpeakerVoiceTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 32,
            batch_size: 32,
            lr: 6.0e-4,
            t_fixed: 256,
            speaker_dropout: 0.40,
            max_librispeech_clips: 2_700,
            max_speechcmd_clips: 800,
            optimizer: VocoderOptimizerKind::AdamW,
            seed: 88,
        }
    }
}

/// Summary metrics from `train_speaker_neural_voice`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerVoiceTrainReport {
    pub num_clips: usize,
    pub librispeech_clips: usize,
    pub speechcmd_clips: usize,
    pub speaker_overlap: usize,
    pub best_cfm_loss: f32,
    pub best_dur_loss: f32,
    pub best_f0_loss: f32,
    pub best_energy_loss: f32,
    pub elapsed_secs: f64,
}

/// Trains `SpeakerVoiceCfmModel` with FiLM conditioning and speaker dropout (`30–50%`)
/// using frozen read-only `speaker_encoder_192d.bpk` embeddings. Zero frozen `.bpk` writes.
pub fn train_speaker_neural_voice(
    data_root: &Path,
    base_ckpt_dir: &Path,
    out_dir: &Path,
    cfg: &SpeakerVoiceTrainConfig,
    device: &Device,
) -> Result<SpeakerVoiceTrainReport, WorkspaceError> {
    use std::collections::HashMap;

    let t0 = Instant::now();
    std::fs::create_dir_all(out_dir)
        .map_err(|e| WorkspaceError::Store(format!("create out_dir failed: {e}")))?;
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let t_fixed = cfg.t_fixed.clamp(80, VOICE_EXPRESSIVE_MAX_MEL_FRAMES);
    let datasets_root = neuroaxis_ingest::resolve_train_dir(data_root);

    let spk_enc_path = base_ckpt_dir.join("speaker_encoder_192d.bpk");
    if !spk_enc_path.is_file() {
        return Err(WorkspaceError::Store(format!(
            "frozen speaker encoder missing at {}",
            spk_enc_path.display()
        )));
    }
    let spk_enc = SpeakerEncoder::new(&SpeakerEncoderConfig::default(), &infer_dev)
        .load_checkpoint(&spk_enc_path)?;

    let ls_train_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "dev-clean"),
        cfg.max_librispeech_clips,
    );
    let ls_eval_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "test-clean"),
        400,
    );
    let speaker_overlap = verify_speaker_disjoint(&ls_train_meta, &ls_eval_meta);
    if speaker_overlap > 0 {
        return Err(WorkspaceError::Store(format!(
            "LibriSpeech train/eval speaker overlap detected: {speaker_overlap}"
        )));
    }

    struct RawClip {
        speaker_id: String,
        transcript: String,
        pcm: Vec<f32>,
        spk_emb: [f32; SPEAKER_VOICE_EMBED_DIM],
    }
    let mut raw_clips = Vec::with_capacity(cfg.max_librispeech_clips + cfg.max_speechcmd_clips);
    let mut librispeech_clips = 0usize;
    for clip in &ls_train_meta {
        let Ok((pcm, sr)) = read_wav_mono(&clip.wav_path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || pcm.len() < 4_800 {
            continue;
        }
        let max_s = t_fixed * VOICE_HOP_SIZE;
        let cropped = if pcm.len() > max_s { pcm[..max_s].to_vec() } else { pcm };
        let Ok(emb_v) = spk_enc.encode_waveform(&cropped, sr, &infer_dev) else {
            continue;
        };
        let mut spk_emb = [0.0f32; SPEAKER_VOICE_EMBED_DIM];
        let n = emb_v.len().min(SPEAKER_VOICE_EMBED_DIM);
        spk_emb[..n].copy_from_slice(&emb_v[..n]);
        raw_clips.push(RawClip {
            speaker_id: format!("ls:{}", clip.speaker_id),
            transcript: clip.transcript.clone(),
            pcm: cropped,
            spk_emb,
        });
        librispeech_clips += 1;
    }

    let sc_wavs = load_speechcmd_split_files(&datasets_root.join("speech_commands_v2"), false, 40);
    let mut speechcmd_clips = 0usize;
    for (word, path) in sc_wavs.iter().take(cfg.max_speechcmd_clips) {
        let Ok((pcm, sr)) = read_wav_mono(path) else {
            continue;
        };
        if sr != VOICE_SAMPLE_RATE || pcm.len() < 3_200 {
            continue;
        }
        let Ok(emb_v) = spk_enc.encode_waveform(&pcm, sr, &infer_dev) else {
            continue;
        };
        let mut spk_emb = [0.0f32; SPEAKER_VOICE_EMBED_DIM];
        let n = emb_v.len().min(SPEAKER_VOICE_EMBED_DIM);
        spk_emb[..n].copy_from_slice(&emb_v[..n]);
        let spk = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.split('_').next())
            .unwrap_or("unknown");
        raw_clips.push(RawClip {
            speaker_id: format!("sc:{spk}"),
            transcript: word.clone(),
            pcm,
            spk_emb,
        });
        speechcmd_clips += 1;
    }

    if raw_clips.len() < cfg.batch_size * 2 {
        return Err(WorkspaceError::Store(format!(
            "insufficient speaker voice training clips ({})",
            raw_clips.len()
        )));
    }

    // Speaker-relative prosody stats for variance adaptors.
    let mut spk_stats: HashMap<String, SpeakerProsodyStats> = HashMap::new();
    let mut raw_prosody = Vec::with_capacity(raw_clips.len());
    for rc in &raw_clips {
        let p = extract_raw_prosody(&rc.pcm, VOICE_SAMPLE_RATE);
        let dur_s = (rc.pcm.len() as f32 / VOICE_SAMPLE_RATE as f32).max(0.15);
        let cps = rc.transcript.chars().count() as f32 / dur_s;
        spk_stats
            .entry(rc.speaker_id.clone())
            .or_default()
            .push(p.f0_mean_st, p.f0_iqr_st, p.rms_db, cps);
        raw_prosody.push((p, cps));
    }

    struct Item {
        mel: Vec<f32>,
        raw_chars: Vec<i32>,
        raw_char_durs: Vec<f32>,
        raw_char_mask: Vec<f32>,
        frame_chars: Vec<i32>,
        rel_f0_gt: Vec<f32>,
        vuv_gt: Vec<f32>,
        rel_energy_gt: Vec<f32>,
        cond: [f32; VOICE_COND_DIM],
        spk_emb: [f32; SPEAKER_VOICE_EMBED_DIM],
    }

    const L_MAX: usize = 96;
    let pad_or_crop = |src: &[f32], t_src: usize, feat: usize, pad_val: f32| -> Vec<f32> {
        let mut dst = vec![pad_val; t_fixed * feat];
        let copy_t = t_src.min(t_fixed);
        let copy_len = (copy_t * feat).min(src.len()).min(dst.len());
        dst[..copy_len].copy_from_slice(&src[..copy_len]);
        dst
    };

    let mut items = Vec::with_capacity(raw_clips.len());
    for (rc, (p, _cps)) in raw_clips.iter().zip(raw_prosody.iter()) {
        let st = spk_stats.get(&rc.speaker_id);
        let (f0_m, _) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.f0_mean_sum, s.f0_mean_sq, s.n, 2.0))
            .unwrap_or((p.f0_mean_st, 3.0));
        let (rms_m, _) = st
            .map(|s| SpeakerProsodyStats::mean_std(s.rms_sum, s.rms_sq, s.n, 3.0))
            .unwrap_or((p.rms_db, 6.0));

        let (_, _, _, mel, tf) = stft_features_16khz(&rc.pcm, t_fixed);
        let (f0_st_arr, vuv_arr, rms_arr) = extract_frame_prosody_targets(&rc.pcm, tf);
        let cids = encode_voice_chars(&rc.transcript);
        let char_durs = compute_monotonic_char_durations(&cids, &rms_arr, tf);
        let idx_map = length_regulate_indices(&char_durs, t_fixed);

        let mut fchars = vec![0i32; t_fixed];
        let mut rel_f0 = vec![0.0f32; t_fixed];
        let mut vuv_gt = vec![0.0f32; t_fixed];
        let mut rel_en = vec![0.0f32; t_fixed];
        for ti in 0..t_fixed {
            let ci = if ti < idx_map.len() { idx_map[ti].min(cids.len() - 1) } else { cids.len() - 1 };
            fchars[ti] = cids[ci];
            if ti < tf {
                vuv_gt[ti] = vuv_arr[ti];
                if vuv_arr[ti] > 0.5 {
                    rel_f0[ti] = ((f0_st_arr[ti] - f0_m) / 12.0).clamp(-2.0, 2.0);
                }
                rel_en[ti] = ((rms_arr[ti] - rms_m) / 15.0).clamp(-2.5, 2.5);
            }
        }
        let mut raw_chars = vec![0i32; L_MAX];
        let mut raw_char_durs = vec![0.0f32; L_MAX];
        let mut raw_char_mask = vec![0.0f32; L_MAX];
        for (ci, &ch) in cids.iter().take(L_MAX).enumerate() {
            raw_chars[ci] = ch;
            raw_char_durs[ci] = char_durs[ci].clamp(1.0, 24.0);
            raw_char_mask[ci] = 1.0;
        }
        let req = VoiceSynthesisRequest {
            text: rc.transcript.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        };
        items.push(Item {
            mel: pad_or_crop(&mel, tf, VOICE_MEL_BANDS, -10.0),
            raw_chars,
            raw_char_durs,
            raw_char_mask,
            frame_chars: fchars,
            rel_f0_gt: rel_f0,
            vuv_gt,
            rel_energy_gt: rel_en,
            cond: build_voice_cond_vec(&req),
            spk_emb: rc.spk_emb,
        });
    }

    let bs = cfg.batch_size.max(8);
    let drop_pct = (cfg.speaker_dropout.clamp(0.0, 0.9) * 100.0).round() as u64;
    let mut rng = cfg.seed ^ 0x88A1_0001;
    let mut order: Vec<usize> = (0..items.len()).collect();
    let out_path = out_dir.join("voice_speaker_cfm_16k.bpk");
    let mut cfm = SpeakerVoiceCfmModel::new(&VoiceCfmConfig::default(), &train_dev);
    let mut opt = cfg
        .optimizer
        .init_optimizer(1.0e-2, Some(GradientClippingConfig::Norm(2.0)));
    let mut best_cfm_loss = f32::INFINITY;
    let mut best_dur_loss = f32::INFINITY;
    let mut best_f0_loss = f32::INFINITY;
    let mut best_energy_loss = f32::INFINITY;

    println!(
        "[M88 SpeakerVoiceCFM] clips={} (ls={} sc={}) spk_overlap={} spk_dropout={:.2} bs={} ep={} optim={}",
        items.len(),
        librispeech_clips,
        speechcmd_clips,
        speaker_overlap,
        cfg.speaker_dropout,
        bs,
        cfg.epochs,
        cfg.optimizer.as_str()
    );

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        for i in (1..order.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        let lr = cfg.lr
            * (0.08 + 0.92 * 0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / cfg.epochs.max(1) as f64).cos()));
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut dur_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut f0_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut en_acc = Tensor::<1>::zeros([1], &train_dev).cast(FloatDType::F32);
        let mut n_st = 0usize;

        for chunk in order.chunks_exact(bs) {
            let mut rch_flat = Vec::with_capacity(bs * L_MAX);
            let mut rdur_flat = Vec::with_capacity(bs * L_MAX);
            let mut rmask_flat = Vec::with_capacity(bs * L_MAX);
            let mut ch_flat = Vec::with_capacity(bs * t_fixed);
            let mut c_flat = Vec::with_capacity(bs * VOICE_COND_DIM);
            let mut s_flat = Vec::with_capacity(bs * SPEAKER_VOICE_EMBED_DIM);
            let mut f0_flat = Vec::with_capacity(bs * t_fixed);
            let mut vuv_flat = Vec::with_capacity(bs * t_fixed);
            let mut en_flat = Vec::with_capacity(bs * t_fixed);
            let mut x1_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut xt_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut ut_flat = Vec::with_capacity(bs * t_fixed * VOICE_MEL_BANDS);
            let mut t_vals = Vec::with_capacity(bs);
            let sigma_min = 1.0e-4f32;

            for &idx in chunk {
                let it = &items[idx];
                rch_flat.extend_from_slice(&it.raw_chars);
                rdur_flat.extend_from_slice(&it.raw_char_durs);
                rmask_flat.extend_from_slice(&it.raw_char_mask);
                ch_flat.extend_from_slice(&it.frame_chars);
                c_flat.extend_from_slice(&it.cond);
                let drop_spk = (splitmix64_next(&mut rng) % 100) < drop_pct;
                if drop_spk {
                    s_flat.extend(std::iter::repeat_n(0.0f32, SPEAKER_VOICE_EMBED_DIM));
                } else {
                    s_flat.extend_from_slice(&it.spk_emb);
                }
                f0_flat.extend_from_slice(&it.rel_f0_gt);
                vuv_flat.extend_from_slice(&it.vuv_gt);
                en_flat.extend_from_slice(&it.rel_energy_gt);
                let t = (((splitmix64_next(&mut rng) >> 40) as f32) / ((1u32 << 24) as f32))
                    .clamp(1.0e-3, 0.999);
                t_vals.push(t);
                for &x1 in &it.mel {
                    let x0 = next_standard_normal(&mut rng) * 0.667;
                    let xt = (1.0 - (1.0 - sigma_min) * t) * x0 + t * x1;
                    let ut = x1 - (1.0 - sigma_min) * x0;
                    x1_flat.push(x1);
                    xt_flat.push(xt);
                    ut_flat.push(ut);
                }
            }

            let rch_t = Tensor::<2, Int>::from_data(TensorData::new(rch_flat, [bs, L_MAX]), &train_dev);
            let rdur_t = Tensor::<2>::from_data(TensorData::new(rdur_flat, [bs, L_MAX]), &train_dev).cast(FloatDType::F32);
            let rmask_t = Tensor::<2>::from_data(TensorData::new(rmask_flat, [bs, L_MAX]), &train_dev).cast(FloatDType::F32);
            let ch_t = Tensor::<2, Int>::from_data(TensorData::new(ch_flat, [bs, t_fixed]), &train_dev);
            let c_t = Tensor::<2>::from_data(TensorData::new(c_flat, [bs, VOICE_COND_DIM]), &train_dev);
            let s_t = Tensor::<2>::from_data(TensorData::new(s_flat, [bs, SPEAKER_VOICE_EMBED_DIM]), &train_dev);
            let f0_t = Tensor::<2>::from_data(TensorData::new(f0_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let vuv_t = Tensor::<2>::from_data(TensorData::new(vuv_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let en_t = Tensor::<2>::from_data(TensorData::new(en_flat, [bs, t_fixed]), &train_dev).cast(FloatDType::F32);
            let x1_t = Tensor::<3>::from_data(TensorData::new(x1_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);
            let xt_t = Tensor::<3>::from_data(TensorData::new(xt_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev);
            let ut_t = Tensor::<3>::from_data(TensorData::new(ut_flat, [bs, t_fixed, VOICE_MEL_BANDS]), &train_dev).cast(FloatDType::F32);

            let (h_cond, prior_mel, _p_dur, p_f0, p_vuv, p_en) =
                cfm.encode_with_speaker_prosody(ch_t, c_t.clone(), s_t.clone());
            let p_char_dur = cfm.predict_char_durations_with_speaker(rch_t, c_t, s_t.clone()).cast(FloatDType::F32);
            let rmask_sum = rmask_t.clone().sum().clamp_min(1.0);
            let l_dur = ((p_char_dur - rdur_t).abs() * rmask_t).sum() / rmask_sum;
            let v_pred = cfm.predict_velocity_with_speaker(xt_t, &h_cond, &s_t, &t_vals).cast(FloatDType::F32);
            let l_cfm = (v_pred - ut_t).powf_scalar(2.0).mean();
            let l_prior = (prior_mel.cast(FloatDType::F32) - x1_t).abs().mean().mul_scalar(0.5);
            let f0_denom = vuv_t.clone().sum().clamp_min(1.0);
            let l_f0 = ((p_f0.cast(FloatDType::F32) - f0_t).abs() * vuv_t.clone()).sum() / f0_denom;
            let p_vuv_prob = activation::sigmoid(p_vuv.cast(FloatDType::F32)).clamp(1.0e-4, 1.0 - 1.0e-4);
            let l_vuv = (vuv_t.clone() * p_vuv_prob.clone().log()
                + (vuv_t.neg() + 1.0) * (p_vuv_prob.neg() + 1.0).log())
            .neg()
            .mean();
            let l_en = (p_en.cast(FloatDType::F32) - en_t).abs().mean();

            let loss = l_cfm
                + l_prior
                + l_dur.clone().mul_scalar(0.35)
                + l_f0.clone().mul_scalar(0.40)
                + l_vuv.mul_scalar(0.25)
                + l_en.clone().mul_scalar(0.40);
            loss_acc = loss_acc + loss.clone().detach();
            dur_acc = dur_acc + l_dur.detach();
            f0_acc = f0_acc + l_f0.detach();
            en_acc = en_acc + l_en.detach();
            n_st += 1;

            let grads = GradientsParams::from_grads(loss.backward(), &cfm);
            cfm = opt.step(lr, cfm, grads);
        }
        let packed = Tensor::cat(vec![loss_acc, dur_acc, f0_acc, en_acc], 0)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let loss_sum = packed.first().copied().unwrap_or(f32::NAN);
        let dur_sum = packed.get(1).copied().unwrap_or(0.0);
        let f0_sum = packed.get(2).copied().unwrap_or(0.0);
        let en_sum = packed.get(3).copied().unwrap_or(0.0);
        let ep_loss = loss_sum / n_st.max(1) as f32;
        let ep_dur = dur_sum / n_st.max(1) as f32;
        let ep_f0 = f0_sum / n_st.max(1) as f32;
        let ep_en = en_sum / n_st.max(1) as f32;
        if ep_loss.is_finite() && ep_loss < best_cfm_loss {
            best_cfm_loss = ep_loss;
            best_dur_loss = ep_dur;
            best_f0_loss = ep_f0;
            best_energy_loss = ep_en;
            cfm.valid().to_device(&infer_dev).save_checkpoint(&out_path)?;
        }
        if (ep + 1) % 4 == 0 || ep + 1 == cfg.epochs {
            println!(
                "  [M88 SpeakerCFM ep {}/{}] loss={:.4} dur={:.3} f0={:.3} en={:.3} (best={:.4}) ({:.1}s)",
                ep + 1,
                cfg.epochs,
                ep_loss,
                ep_dur,
                ep_f0,
                ep_en,
                best_cfm_loss,
                ep_t0.elapsed().as_secs_f64()
            );
        }
    }

    Ok(SpeakerVoiceTrainReport {
        num_clips: items.len(),
        librispeech_clips,
        speechcmd_clips,
        speaker_overlap,
        best_cfm_loss,
        best_dur_loss,
        best_f0_loss,
        best_energy_loss,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Evaluation report for `M88` speaker-conditioned synthesis & consented imitation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceSpeakerBenchReport {
    pub mode: String,
    pub speaker_loaded: bool,
    pub speaker_overlap: usize,
    pub unseen_speakers_evaluated: usize,
    pub same_spk_indep_secs: f32,
    pub diff_spk_indep_secs: f32,
    pub margin_indep_secs: f32,
    pub same_spk_m79_secs: f32,
    pub diff_spk_m79_secs: f32,
    pub margin_m79_secs: f32,
    pub persona_lang_indep_sim: f32,
    pub persona_lang_m79_sim: f32,
    pub persona_affect_indep_sim: f32,
    pub persona_affect_m79_sim: f32,
    pub libri_mcd_db: f32,
    pub libri_rtf: f32,
    pub consent_gate_enforced: bool,
    pub sleep_zero_leaks: bool,
    pub elapsed_secs: f64,
}

/// Runs the `M88` non-circular independent SECS, persona stability, and consent-gate benchmark.
pub fn run_voice_speaker_bench(
    data_root: &Path,
    ckpt_dir: &Path,
    use_speaker_model: bool,
    device: &Device,
) -> Result<VoiceSpeakerBenchReport, WorkspaceError> {
    use std::collections::HashMap;
    use crate::audio_spatial::AcousticDetailEntry;

    let t0 = Instant::now();
    let infer_dev = device.clone().without_autodiff();
    let synth = if use_speaker_model {
        NeuralVoiceSynthesizer::load_speaker_or_fallback(
            VoiceProsodyConfig::default(),
            ckpt_dir,
            infer_dev.clone(),
        )
    } else {
        NeuralVoiceSynthesizer::load_expressive_or_fallback(
            VoiceProsodyConfig::default(),
            ckpt_dir,
            infer_dev.clone(),
        )
    };
    let speaker_loaded = synth.is_speaker_loaded();

    let spk_enc_path = ckpt_dir.join("speaker_encoder_192d.bpk");
    let spk_enc = if spk_enc_path.is_file() {
        SpeakerEncoder::new(&SpeakerEncoderConfig::default(), &infer_dev)
            .load_checkpoint(&spk_enc_path)
            .ok()
    } else {
        None
    };

    let ls_train_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "dev-clean"),
        2_700,
    );
    let ls_eval_meta = load_librispeech_wav_clips(
        &resolve_librispeech_split_dir(data_root, "test-clean"),
        600,
    );
    let speaker_overlap = verify_speaker_disjoint(&ls_train_meta, &ls_eval_meta);

    // Group unseen eval speakers (take first 8 speakers with >= 2 clips).
    let mut by_spk: HashMap<String, Vec<(Vec<f32>, String)>> = HashMap::new();
    for clip in &ls_eval_meta {
        let entry = by_spk.entry(clip.speaker_id.clone()).or_default();
        if entry.len() >= 2 {
            continue;
        }
        if let Ok((pcm, sr)) = read_wav_mono(&clip.wav_path) {
            if sr == VOICE_SAMPLE_RATE && pcm.len() >= 8_000 {
                let max_s = VOICE_EXPRESSIVE_MAX_MEL_FRAMES * VOICE_HOP_SIZE;
                entry.push((pcm[..pcm.len().min(max_s)].to_vec(), clip.transcript.clone()));
            }
        }
    }
    let mut spk_ids: Vec<String> = by_spk
        .iter()
        .filter(|(_, v)| v.len() >= 2)
        .map(|(k, _)| k.clone())
        .collect();
    spk_ids.sort();
    spk_ids.truncate(8);

    // Reference descriptors & synthesized outputs for unseen speakers.
    struct SpkEval {
        ref_indep: Vec<f32>,
        ref_m79: Option<Vec<f32>>,
        syn_indep: Vec<f32>,
        syn_m79: Option<Vec<f32>>,
    }
    let mut evals = Vec::new();
    let mut mcd_sum = 0.0f32;
    let mut wall_sum = 0.0f32;
    let mut dur_sum = 0.0f32;
    let mut tom = EpistemicWorldState::default();

    for (idx, sid) in spk_ids.iter().enumerate() {
        let clips = &by_spk[sid];
        let (ref_pcm, _) = &clips[0];
        let (tgt_pcm, tgt_txt) = &clips[1];
        let ref_m79 = spk_enc
            .as_ref()
            .and_then(|e| e.encode_waveform(ref_pcm, VOICE_SAMPLE_RATE, &infer_dev).ok());
        let cid = ConceptId(88_000 + idx as u32);
        tom.record_voice_imitation_consent(cid, true, true, 1, "bench_eval");

        let detail = AcousticDetailEntry {
            semantic_key: Vec::new(),
            concept_id: Some(cid),
            sample_rate: VOICE_SAMPLE_RATE,
            is_stereo: false,
            azimuth_est: 0.0,
            fine_log_mel: Vec::new(),
            pcm_snippet: Vec::new(),
            speaker_embedding: ref_m79.clone(),
            epoch: 1,
        };
        let req = VoiceSynthesisRequest {
            text: tgt_txt.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::ConsentedImitation,
            affect: AffectSnapshot::default(),
            detail_anchor: Some(detail),
        };
        let tv = Instant::now();
        let out = synth
            .synthesize_with_consent_policy(&req, Some(cid), &tom)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        wall_sum += tv.elapsed().as_secs_f32();
        dur_sum += out.speech.duration_secs.max(0.05);

        let (mcd, _) = compute_voice_acoustic_metrics(tgt_pcm, &out.speech.pcm_f32);
        mcd_sum += mcd;

        let syn_indep = extract_indep_log_mel_stats_80d(&out.speech.pcm_f32);
        let ref_indep = extract_indep_log_mel_stats_80d(ref_pcm);
        let syn_m79 = spk_enc
            .as_ref()
            .and_then(|e| e.encode_waveform(&out.speech.pcm_f32, VOICE_SAMPLE_RATE, &infer_dev).ok());
        evals.push(SpkEval {
            ref_indep,
            ref_m79,
            syn_indep,
            syn_m79,
        });
    }

    let mut same_indep = 0.0f32;
    let mut diff_indep = 0.0f32;
    let mut n_diff_indep = 0usize;
    let mut same_m79 = 0.0f32;
    let mut diff_m79 = 0.0f32;
    let mut n_same_m79 = 0usize;
    let mut n_diff_m79 = 0usize;

    for (i, a) in evals.iter().enumerate() {
        same_indep += cosine_similarity(&a.syn_indep, &a.ref_indep);
        if let (Some(sm), Some(rm)) = (&a.syn_m79, &a.ref_m79) {
            same_m79 += cosine_similarity(sm, rm);
            n_same_m79 += 1;
        }
        for (j, b) in evals.iter().enumerate() {
            if i == j {
                continue;
            }
            diff_indep += cosine_similarity(&a.syn_indep, &b.ref_indep);
            n_diff_indep += 1;
            if let (Some(sm), Some(rm)) = (&a.syn_m79, &b.ref_m79) {
                diff_m79 += cosine_similarity(sm, rm);
                n_diff_m79 += 1;
            }
        }
    }
    let ns = evals.len().max(1) as f32;
    let same_spk_indep_secs = same_indep / ns;
    let diff_spk_indep_secs = if n_diff_indep > 0 { diff_indep / n_diff_indep as f32 } else { 0.0 };
    let same_spk_m79_secs = if n_same_m79 > 0 { same_m79 / n_same_m79 as f32 } else { 0.0 };
    let diff_spk_m79_secs = if n_diff_m79 > 0 { diff_m79 / n_diff_m79 as f32 } else { 0.0 };

    // Persona stability across EN/PT/ES/DE (default self-voice, detail_anchor=None).
    let phrases = [
        ("the clear water flows smoothly.", "en"),
        ("a agua clara corre suavemente.", "pt"),
        ("el agua clara fluye suavemente.", "es"),
        ("das klare wasser fliesst ruhig.", "de"),
    ];
    let mut lang_indep = Vec::new();
    let mut lang_m79 = Vec::new();
    for (txt, code) in phrases {
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: txt.to_string(),
            lang: LanguageTag::new(code),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        lang_indep.push(extract_indep_log_mel_stats_80d(&sp.pcm_f32));
        if let Some(ref e) = spk_enc {
            if let Ok(v) = e.encode_waveform(&sp.pcm_f32, VOICE_SAMPLE_RATE, &infer_dev) {
                lang_m79.push(v);
            }
        }
    }
    let mean_pair_sim = |vecs: &[Vec<f32>]| -> f32 {
        let mut s = 0.0f32;
        let mut c = 0usize;
        for i in 0..vecs.len() {
            for j in (i + 1)..vecs.len() {
                s += cosine_similarity(&vecs[i], &vecs[j]);
                c += 1;
            }
        }
        if c > 0 { s / c as f32 } else { 0.0 }
    };

    // Persona stability across affect changes (neutral vs calm vs excited).
    let mut aff_indep = Vec::new();
    let mut aff_m79 = Vec::new();
    for ar in [0.1f32, 0.5f32, 0.9f32] {
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "the clear water flows smoothly.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot {
                arousal_load: ar,
                valence: (ar - 0.5) * 1.2,
                ..AffectSnapshot::default()
            },
            detail_anchor: None,
        });
        aff_indep.push(extract_indep_log_mel_stats_80d(&sp.pcm_f32));
        if let Some(ref e) = spk_enc {
            if let Ok(v) = e.encode_waveform(&sp.pcm_f32, VOICE_SAMPLE_RATE, &infer_dev) {
                aff_m79.push(v);
            }
        }
    }

    // Verify consent gate refuses unconsented imitation.
    let unconsented_cid = ConceptId(99_999);
    let refused = synth
        .synthesize_with_consent_policy(
            &VoiceSynthesisRequest {
                text: "test".to_string(),
                lang: LanguageTag::en(),
                intent: DiscourseIntent::ConsentedImitation,
                affect: AffectSnapshot::default(),
                detail_anchor: None,
            },
            Some(unconsented_cid),
            &tom,
        )
        .is_err();
    let sleep_sp = synth.synthesize(&VoiceSynthesisRequest {
        text: "silent".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::SleepConsolidation,
        affect: AffectSnapshot::default(),
        detail_anchor: None,
    });

    Ok(VoiceSpeakerBenchReport {
        mode: if use_speaker_model {
            "speaker_m88".to_string()
        } else {
            "baseline_no_spk".to_string()
        },
        speaker_loaded,
        speaker_overlap,
        unseen_speakers_evaluated: evals.len(),
        same_spk_indep_secs,
        diff_spk_indep_secs,
        margin_indep_secs: same_spk_indep_secs - diff_spk_indep_secs,
        same_spk_m79_secs,
        diff_spk_m79_secs,
        margin_m79_secs: same_spk_m79_secs - diff_spk_m79_secs,
        persona_lang_indep_sim: mean_pair_sim(&lang_indep),
        persona_lang_m79_sim: mean_pair_sim(&lang_m79),
        persona_affect_indep_sim: mean_pair_sim(&aff_indep),
        persona_affect_m79_sim: mean_pair_sim(&aff_m79),
        libri_mcd_db: mcd_sum / ns,
        libri_rtf: wall_sum / dur_sum.max(0.05),
        consent_gate_enforced: refused,
        sleep_zero_leaks: sleep_sp.pcm_f32.is_empty(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

pub fn print_voice_speaker_bench_report(rep: &VoiceSpeakerBenchReport) {
    println!("\n=== M88 Speaker-Conditioned Voice Benchmark ({}) ===", rep.mode);
    println!(
        "  speaker_loaded={} | speaker_overlap={} | unseen_spks={} | elapsed={:.2}s",
        rep.speaker_loaded, rep.speaker_overlap, rep.unseen_speakers_evaluated, rep.elapsed_secs
    );
    println!(
        "  Indep SECS (80d DSP): same={:.4} | diff={:.4} | margin={:+.4}",
        rep.same_spk_indep_secs, rep.diff_spk_indep_secs, rep.margin_indep_secs
    );
    println!(
        "  M79 SECS   (192d):    same={:.4} | diff={:.4} | margin={:+.4}",
        rep.same_spk_m79_secs, rep.diff_spk_m79_secs, rep.margin_m79_secs
    );
    println!(
        "  Persona stability:    EN/PT/ES/DE indep={:.4} m79={:.4} | affect indep={:.4} m79={:.4}",
        rep.persona_lang_indep_sim,
        rep.persona_lang_m79_sim,
        rep.persona_affect_indep_sim,
        rep.persona_affect_m79_sim
    );
    println!(
        "  LibriSpeech:          MCD={:.2} dB | RTF={:.4}",
        rep.libri_mcd_db, rep.libri_rtf
    );
    println!(
        "  Safety:               consent_gate_enforced={} | sleep_zero_leaks={}",
        rep.consent_gate_enforced, rep.sleep_zero_leaks
    );
}

#[cfg(test)]
mod m88_tests {
    use super::*;
    use crate::audio_spatial::AcousticDetailEntry;

    #[test]
    fn m88_imitation_refused_without_recorded_tom_consent_and_allowed_with_consent() {
        let synth = NeuralVoiceSynthesizer::klatt_only(VoiceProsodyConfig::default());
        let mut tom = EpistemicWorldState::default();
        let spk = ConceptId(8801);
        let req = VoiceSynthesisRequest {
            text: "Hello consent test.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::ConsentedImitation,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        };

        // Missing target ID -> refused.
        assert_eq!(
            synth.synthesize_with_consent_policy(&req, None, &tom).unwrap_err(),
            VoiceImitationPolicyError::MissingSpeakerTarget
        );
        // Missing consent record -> refused.
        assert_eq!(
            synth.synthesize_with_consent_policy(&req, Some(spk), &tom).unwrap_err(),
            VoiceImitationPolicyError::ConsentMissing(spk)
        );
        // Granted with disclosure watermark -> allowed & watermarked.
        tom.record_voice_imitation_consent(spk, true, true, 10, "explicit ok");
        let ok = synth
            .synthesize_with_consent_policy(&req, Some(spk), &tom)
            .expect("granted consent must allow synthesis");
        assert!(ok.disclosure_watermarked);
        assert!(!ok.speech.pcm_f32.is_empty());
        // Revoked -> refused again.
        tom.revoke_voice_imitation_consent(spk, 11);
        assert_eq!(
            synth.synthesize_with_consent_policy(&req, Some(spk), &tom).unwrap_err(),
            VoiceImitationPolicyError::ConsentRevoked(spk)
        );
    }

    #[test]
    fn m88_speaker_cfm_film_dropout_persona_and_indep_secs_finite() {
        let device = Device::flex();
        device.seed(8802);
        let cfm = SpeakerVoiceCfmModel::new(&VoiceCfmConfig::tiny_for_test(), &device);
        let vocos = VoiceVocosModel::new(&VoiceVocosConfig::tiny_for_test(), &device);
        let synth = NeuralVoiceSynthesizer {
            cfm: None,
            expressive_cfm: None,
            speaker_cfm: Some(cfm),
            vocos: Some(vocos),
            device,
            klatt_fallback: FormantVoiceSynthesizer::default(),
            ode_steps: 3,
        };
        assert!(synth.is_speaker_loaded());
        let detail = AcousticDetailEntry {
            semantic_key: Vec::new(),
            concept_id: Some(ConceptId(8802)),
            sample_rate: VOICE_SAMPLE_RATE,
            is_stereo: false,
            azimuth_est: 0.0,
            fine_log_mel: Vec::new(),
            pcm_snippet: Vec::new(),
            speaker_embedding: Some(vec![0.1; SPEAKER_VOICE_EMBED_DIM]),
            epoch: 1,
        };
        let sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "Speaker conditioning test.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::RelationalAssertion,
            affect: AffectSnapshot::default(),
            detail_anchor: Some(detail),
        });
        assert!(!sp.pcm_f32.is_empty());
        assert!(sp.pcm_f32.iter().all(|s| s.is_finite()));
        let desc = extract_indep_log_mel_stats_80d(&sp.pcm_f32);
        assert_eq!(desc.len(), VOICE_MEL_BANDS * 2);
        assert!(desc.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn m103_multi_sentence_synthesis_inserts_clean_clause_pauses() {
        let synth = NeuralVoiceSynthesizer::klatt_only(VoiceProsodyConfig::default());
        let clauses = split_voice_clauses("Falcon is a raptor. It is swift. Found in cliff?");
        assert_eq!(clauses.len(), 3);
        let single = synth.synthesize(&VoiceSynthesisRequest {
            text: "Falcon is a raptor.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let multi = synth.synthesize(&VoiceSynthesisRequest {
            text: "Falcon is a raptor. Also, falcon is swift. It is found in cliff.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        assert!(!multi.pcm_f32.is_empty());
        assert!(multi.pcm_f32.iter().all(|s| s.is_finite()));
        assert!(multi.duration_secs > single.duration_secs);
        // Must contain at least one 160 ms (2560-sample) silent inter-clause pause.
        let mut max_zero_run = 0usize;
        let mut cur_run = 0usize;
        for &s in &multi.pcm_f32 {
            if s.abs() < 1e-6 {
                cur_run += 1;
                max_zero_run = max_zero_run.max(cur_run);
            } else {
                cur_run = 0;
            }
        }
        assert!(
            max_zero_run >= 2560,
            "expected >= 2560 silent pause samples, got {max_zero_run}"
        );
    }
}
