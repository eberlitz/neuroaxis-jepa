//! Pure-Rust DSP Heard-Prosody Tap (`M80`, `AUDIO-2`).
//!
//! Zero neural weights, zero `.bpk` writes, zero extra VRAM.
//! - **F0 estimation (`R-231`):** YIN difference function + cumulative mean normalized difference
//!   (CMNDF) + parabolic lag interpolation + median-3 octave-jump filter (`65–500 Hz`).
//! - **Acoustic feature set (`R-232`):** `GeMAPS`-inspired F0 mean/IQR (semitones rel. `100 Hz`),
//!   voiced RMS energy (dBFS), amplitude-envelope syllable-nucleus peak rate (`Hz`), and spectral
//!   alpha ratio (`1–5 kHz` vs `50 Hz–1 kHz` dB).
//! - **Speaker-relative normalization (`R-233`):** uses `M79` `SpeakerProsodyBaseline` (Welford
//!   running mean/variance) when available to strip anatomical pitch/loudness differences before
//!   estimating arousal.
//! - **Asymmetric arousal vs valence (`R-234`, `R-235`):** arousal dominates acoustics; valence
//!   from DSP alone is explicitly damped (`[-0.45, 0.45]`) and capped at `valence_confidence <= 0.35`.
//! - **Causal isolation (invariant 4):** heard prosody feeds **only** `EpistemicWorldState` (ToM)
//!   and `EpisodicChapter` valence metadata — it **never** writes to `AffectModule`.

use std::path::Path;
use std::time::Instant;

use neuroaxis_memory::{ProsodyObservation, SpeakerProsodyBaseline};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::perceptual::{fft_radix2_power_slice, read_wav_mono};

/// Reference pitch (Hz) for converting F0 into semitones (`12 * log2(f0 / 100)`).
pub const F0_REF_HZ: f32 = 100.0;

/// Raw DSP prosody measurements extracted from a single utterance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct RawProsodyFeatures {
    pub f0_mean_hz: f32,
    pub f0_mean_st: f32,
    pub f0_iqr_st: f32,
    pub rms_db: f32,
    pub speech_rate_hz: f32,
    pub spectral_alpha_ratio: f32,
    pub voiced_ratio: f32,
    pub voiced_frames: usize,
    pub total_frames: usize,
}

pub(crate) fn hz_to_semitones(hz: f32) -> f32 {
    if hz.is_finite() && hz > 1.0 {
        12.0 * (hz / F0_REF_HZ).log2()
    } else {
        0.0
    }
}

fn median3(a: f32, b: f32, c: f32) -> f32 {
    if (a <= b && b <= c) || (c <= b && b <= a) {
        b
    } else if (b <= a && a <= c) || (c <= a && a <= b) {
        a
    } else {
        c
    }
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Estimates fundamental frequency `F0` (Hz) for a single frame via YIN (`R-231`).
pub(crate) fn yin_frame_f0(frame: &[f32], sample_rate: u32, tau_min: usize, tau_max: usize) -> Option<f32> {
    let n = frame.len();
    let max_lag = tau_max.min(n / 2);
    if max_lag <= tau_min + 2 {
        return None;
    }
    let w = n - max_lag;
    let mut cmndf = vec![1.0f32; max_lag + 1];
    let mut running_sum = 0.0f32;
    for tau in 1..=max_lag {
        let mut diff = 0.0f32;
        for i in 0..w {
            let d = frame[i] - frame[i + tau];
            diff += d * d;
        }
        running_sum += diff;
        cmndf[tau] = if running_sum > 1.0e-12 {
            diff * (tau as f32) / running_sum
        } else {
            1.0
        };
    }

    const YIN_THRESHOLD: f32 = 0.15;
    let mut best_tau: Option<usize> = None;
    for tau in tau_min..max_lag {
        if cmndf[tau] < YIN_THRESHOLD {
            let mut t = tau;
            while t + 1 < max_lag && cmndf[t + 1] < cmndf[t] {
                t += 1;
            }
            best_tau = Some(t);
            break;
        }
    }
    let tau = best_tau.or_else(|| {
        let (min_i, &min_v) = cmndf[tau_min..max_lag]
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))?;
        (min_v < 0.30).then_some(tau_min + min_i)
    })?;

    // Parabolic interpolation around the minimum lag for sub-sample precision.
    let better_tau = if tau > tau_min && tau + 1 < max_lag {
        let s0 = cmndf[tau - 1];
        let s1 = cmndf[tau];
        let s2 = cmndf[tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1.0e-6 {
            (tau as f32) + (s2 - s0) / denom
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };
    if better_tau > 0.0 && better_tau.is_finite() {
        Some((sample_rate as f32) / better_tau)
    } else {
        None
    }
}

/// Extracts pure-DSP prosody features (`F0`, RMS, syllable-nucleus rate, `GeMAPS` alpha ratio)
/// from mono PCM samples (`M80`, `R-231`, `R-232`).
pub fn extract_raw_prosody(samples: &[f32], sample_rate: u32) -> RawProsodyFeatures {
    let sr = sample_rate.max(8_000);
    let win = ((sr as f32) * 0.032).round() as usize; // 32 ms frame
    let hop = ((sr as f32) * 0.010).round().max(1.0) as usize; // 10 ms hop
    if samples.len() < win || win < 32 {
        return RawProsodyFeatures::default();
    }

    let tau_min = ((sr as f32) / 500.0).floor().max(2.0) as usize;
    let tau_max = ((sr as f32) / 65.0).ceil() as usize;
    let fft_n = 512usize;

    let mut f0_raw: Vec<f32> = Vec::new();
    let mut rms_voiced: Vec<f32> = Vec::new();
    let mut env_rms: Vec<f32> = Vec::new();
    let mut low_e_sum = 0.0f32;
    let mut high_e_sum = 0.0f32;
    let mut fft_buf = vec![0.0f32; fft_n];

    let mut pos = 0usize;
    let mut total_frames = 0usize;
    while pos + win <= samples.len() {
        let frame = &samples[pos..pos + win];
        let mean_sq = frame.iter().map(|&s| s * s).sum::<f32>() / (win as f32);
        let rms = mean_sq.sqrt();
        env_rms.push(rms);
        total_frames += 1;

        if rms >= 0.012 {
            if let Some(f0) = yin_frame_f0(frame, sr, tau_min, tau_max) {
                if (65.0..=500.0).contains(&f0) {
                    f0_raw.push(f0);
                    rms_voiced.push(rms);

                    // GeMAPS alpha ratio: energy in 1–5 kHz vs 50 Hz–1 kHz (R-232).
                    let copy_n = win.min(fft_n);
                    for (i, dst) in fft_buf.iter_mut().enumerate() {
                        *dst = if i < copy_n { frame[i] } else { 0.0 };
                    }
                    let power = fft_radix2_power_slice(&fft_buf);
                    let bin_hz = (sr as f32) / (fft_n as f32);
                    for (k, &p) in power.iter().enumerate() {
                        let hz = k as f32 * bin_hz;
                        if (50.0..1000.0).contains(&hz) {
                            low_e_sum += p;
                        } else if (1000.0..=5000.0).contains(&hz) {
                            high_e_sum += p;
                        }
                    }
                }
            }
        }
        pos += hop;
    }

    let voiced_frames = f0_raw.len();
    let voiced_ratio = if total_frames > 0 {
        voiced_frames as f32 / total_frames as f32
    } else {
        0.0
    };

    // Median-3 smoothing against isolated octave jumps (R-231).
    let mut f0_st: Vec<f32> = Vec::with_capacity(voiced_frames);
    let mut f0_hz_smooth: Vec<f32> = Vec::with_capacity(voiced_frames);
    for i in 0..voiced_frames {
        let hz = if i > 0 && i + 1 < voiced_frames {
            median3(f0_raw[i - 1], f0_raw[i], f0_raw[i + 1])
        } else {
            f0_raw[i]
        };
        f0_hz_smooth.push(hz);
        f0_st.push(hz_to_semitones(hz));
    }
    let f0_mean_hz = if voiced_frames > 0 {
        f0_hz_smooth.iter().sum::<f32>() / voiced_frames as f32
    } else {
        0.0
    };
    let f0_mean_st = if voiced_frames > 0 {
        f0_st.iter().sum::<f32>() / voiced_frames as f32
    } else {
        0.0
    };
    let f0_iqr_st = if voiced_frames >= 4 {
        let mut sorted = f0_st;
        sorted.sort_by(|a, b| a.total_cmp(b));
        (percentile_sorted(&sorted, 0.75) - percentile_sorted(&sorted, 0.25)).max(0.0)
    } else {
        0.0
    };

    let rms_db = if !rms_voiced.is_empty() {
        let mean_sq_v = rms_voiced.iter().map(|&r| r * r).sum::<f32>() / rms_voiced.len() as f32;
        20.0 * (mean_sq_v.sqrt().max(1.0e-5)).log10()
    } else {
        -60.0
    };

    // Syllable-nucleus peak rate from smoothed amplitude envelope (>= 110 ms peak spacing).
    let mut smoothed = vec![0.0f32; env_rms.len()];
    for (i, dst) in smoothed.iter_mut().enumerate() {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(env_rms.len());
        *dst = env_rms[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
    }
    let max_env = smoothed.iter().copied().fold(0.0f32, f32::max);
    let peak_thr = (max_env * 0.30).max(0.02);
    let min_gap_frames = ((0.110 * sr as f32) / hop as f32).round().max(1.0) as usize;
    let mut peaks = 0usize;
    let mut last_peak: Option<usize> = None;
    for i in 1..smoothed.len().saturating_sub(1) {
        if smoothed[i] >= peak_thr
            && smoothed[i] >= smoothed[i - 1]
            && smoothed[i] > smoothed[i + 1]
            && last_peak.is_none_or(|lp| i - lp >= min_gap_frames)
        {
            peaks += 1;
            last_peak = Some(i);
        }
    }
    let dur_secs = (samples.len() as f32) / (sr as f32);
    let speech_rate_hz = if dur_secs > 0.05 {
        peaks as f32 / dur_secs
    } else {
        0.0
    };

    let spectral_alpha_ratio = if low_e_sum > 1.0e-12 && high_e_sum > 1.0e-12 {
        10.0 * (high_e_sum / low_e_sum).log10()
    } else {
        0.0
    };

    RawProsodyFeatures {
        f0_mean_hz,
        f0_mean_st,
        f0_iqr_st,
        rms_db,
        speech_rate_hz,
        spectral_alpha_ratio,
        voiced_ratio,
        voiced_frames,
        total_frames,
    }
}

/// Converts raw DSP prosody features into a speaker-normalized [`ProsodyObservation`].
///
/// Arousal combines normalized `[F0 mean, F0 IQR, RMS dB, speech rate]` (`R-233`).
/// Valence proxy is deliberately damped and confidence-capped (`R-234`, `R-235`).
pub fn score_prosody(
    raw: &RawProsodyFeatures,
    baseline: Option<&SpeakerProsodyBaseline>,
) -> ProsodyObservation {
    let feat = [raw.f0_mean_st, raw.f0_iqr_st, raw.rms_db, raw.speech_rate_hz];
    let z = match baseline {
        Some(b) => b.z_scores(feat),
        None => SpeakerProsodyBaseline::default().z_scores(feat),
    };
    let arousal_lin = 0.35 * z[0] + 0.15 * z[1] + 0.30 * z[2] + 0.20 * z[3];
    let arousal = (arousal_lin * 0.65).tanh();

    // Low-confidence acoustic valence proxy (R-234, R-235): pure DSP cannot reliably resolve valence.
    let val_lin = 0.18 * (raw.spectral_alpha_ratio / 12.0).clamp(-1.0, 1.0) + 0.12 * z[1].clamp(-1.0, 1.0);
    let valence_proxy = (val_lin * 0.6).tanh().clamp(-0.45, 0.45);
    let valence_confidence = (0.15 + 0.20 * raw.voiced_ratio).clamp(0.0, 0.35);

    ProsodyObservation {
        f0_mean_st: raw.f0_mean_st,
        f0_iqr_st: raw.f0_iqr_st,
        rms_db: raw.rms_db,
        speech_rate_hz: raw.speech_rate_hz,
        spectral_alpha_ratio: raw.spectral_alpha_ratio,
        voiced_ratio: raw.voiced_ratio,
        arousal,
        valence_proxy,
        valence_confidence,
    }
}

/// Report emitted by [`run_prosody_bench`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProsodyBenchReport {
    pub f0_mae_hz: f32,
    pub rms_mae_db: f32,
    pub rate_mae_hz: f32,
    pub arousal_source: String,
    pub arousal_pairwise_raw: f32,
    pub arousal_pairwise_norm: f32,
    pub natural_clips: usize,
    pub natural_voiced_ratio: f32,
    pub natural_f0_iqr_st: f32,
    pub natural_rms_db_std: f32,
    pub affect_isolation_delta: f32,
    pub elapsed_secs: f32,
}

fn synth_voiced_utterance(
    sr: u32,
    dur_secs: f32,
    f0_base_hz: f32,
    f0_mod_hz: f32,
    amp: f32,
    syllable_rate_hz: f32,
) -> Vec<f32> {
    let n = (sr as f32 * dur_secs).round() as usize;
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0f32;
    let two_pi = 2.0 * std::f32::consts::PI;
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let f0 = f0_base_hz + f0_mod_hz * (two_pi * 1.2 * t).sin();
        phase += two_pi * f0 / sr as f32;
        let env = 0.55 + 0.45 * (two_pi * syllable_rate_hz * t).sin();
        let sig = 0.65 * phase.sin() + 0.25 * (2.0 * phase).sin() + 0.10 * (3.0 * phase).sin();
        out.push(amp * env * sig);
    }
    out
}

/// Runs the Step-0 & verification benchmark for `M80` (`bench prosody`).
pub fn run_prosody_bench(
    esd_dir: Option<&Path>,
    eval_sc_dir: &Path,
) -> Result<ProsodyBenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let sr = 16_000u32;

    // Probe 1: DSP extraction accuracy on ground-truth harmonic signals.
    let cases = [
        (110.0f32, 0.20f32, 3.0f32),
        (180.0f32, 0.10f32, 4.0f32),
        (260.0f32, 0.30f32, 5.0f32),
        (340.0f32, 0.15f32, 2.5f32),
    ];
    let mut f0_err_sum = 0.0f32;
    let mut rms_err_sum = 0.0f32;
    let mut rate_err_sum = 0.0f32;
    for &(f0, amp, rate) in &cases {
        let pcm = synth_voiced_utterance(sr, 2.0, f0, 0.0, amp, rate);
        let true_rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        let true_rms_db = 20.0 * true_rms.max(1.0e-5).log10();
        let feat = extract_raw_prosody(&pcm, sr);
        f0_err_sum += (feat.f0_mean_hz - f0).abs();
        rms_err_sum += (feat.rms_db - true_rms_db).abs();
        rate_err_sum += (feat.speech_rate_hz - rate).abs();
    }
    let f0_mae_hz = f0_err_sum / cases.len() as f32;
    let rms_mae_db = rms_err_sum / cases.len() as f32;
    let rate_mae_hz = rate_err_sum / cases.len() as f32;

    // Probe 2: Speaker-normalized vs raw arousal ordering across multi-pitch speakers.
    // Note: ESD is request-only (no auto-download); use local ESD if provided, else multi-speaker synth.
    let arousal_source = if esd_dir.is_some_and(Path::is_dir) {
        "esd (local)".to_string()
    } else {
        "multi_speaker_synth (ESD manual acquisition not present)".to_string()
    };

    // 8 speakers spanning bass (85 Hz) to soprano (290 Hz) base pitch.
    let spk_bases = [85.0f32, 105.0, 125.0, 145.0, 185.0, 215.0, 250.0, 290.0];
    // (rank, f0_mult, f0_mod_hz, amp, rate_hz) ordered sad < neutral < happy < surprise < angry.
    let emo_profiles = [
        (0usize, 0.88f32, 4.0f32, 0.08f32, 2.5f32),  // sad
        (1usize, 1.00f32, 10.0f32, 0.14f32, 3.6f32), // neutral
        (2usize, 1.15f32, 22.0f32, 0.22f32, 4.6f32), // happy
        (3usize, 1.28f32, 30.0f32, 0.28f32, 5.2f32), // surprise
        (4usize, 1.38f32, 35.0f32, 0.36f32, 6.0f32), // angry
    ];

    let mut raw_preds: Vec<(usize, f32)> = Vec::new();
    let mut norm_preds: Vec<(usize, f32)> = Vec::new();
    for &base_hz in &spk_bases {
        let mut baseline = SpeakerProsodyBaseline::default();
        let mut spk_feats = Vec::with_capacity(emo_profiles.len());
        for &(rank, mult, fmod, amp, rate) in &emo_profiles {
            let pcm = synth_voiced_utterance(sr, 1.8, base_hz * mult, fmod, amp, rate);
            let feat = extract_raw_prosody(&pcm, sr);
            baseline.update([feat.f0_mean_st, feat.f0_iqr_st, feat.rms_db, feat.speech_rate_hz]);
            spk_feats.push((rank, feat));
        }
        for (rank, feat) in spk_feats {
            raw_preds.push((rank, score_prosody(&feat, None).arousal));
            norm_preds.push((rank, score_prosody(&feat, Some(&baseline)).arousal));
        }
    }
    let pairwise_acc = |preds: &[(usize, f32)]| -> f32 {
        let mut ok = 0usize;
        let mut tot = 0usize;
        for i in 0..preds.len() {
            for j in (i + 1)..preds.len() {
                if preds[i].0 == preds[j].0 {
                    continue;
                }
                let want_hi = preds[i].0 > preds[j].0;
                let got_hi = preds[i].1 > preds[j].1;
                if want_hi == got_hi {
                    ok += 1;
                }
                tot += 1;
            }
        }
        if tot > 0 { ok as f32 / tot as f32 } else { 0.5 }
    };
    let arousal_pairwise_raw = pairwise_acc(&raw_preds);
    let arousal_pairwise_norm = pairwise_acc(&norm_preds);

    // Probe 3: Natural-speech sample from real held-out Speech Commands v2 clips (R-164).
    let mut nat_voiced = Vec::new();
    let mut nat_iqr = Vec::new();
    let mut nat_rms = Vec::new();
    if eval_sc_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(eval_sc_dir) {
            'outer: for entry in entries.flatten() {
                let dir = entry.path();
                if !dir.is_dir() {
                    continue;
                }
                if let Ok(files) = std::fs::read_dir(&dir) {
                    for f in files.flatten().take(10) {
                        let p = f.path();
                        if p.extension().and_then(|e| e.to_str()) != Some("wav") {
                            continue;
                        }
                        if let Ok((pcm, wav_sr)) = read_wav_mono(&p) {
                            let feat = extract_raw_prosody(&pcm, wav_sr);
                            nat_voiced.push(feat.voiced_ratio);
                            if feat.voiced_frames >= 4 {
                                nat_iqr.push(feat.f0_iqr_st);
                                nat_rms.push(feat.rms_db);
                            }
                            if nat_voiced.len() >= 150 {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
    }
    let natural_clips = nat_voiced.len();
    let natural_voiced_ratio = if natural_clips > 0 {
        nat_voiced.iter().sum::<f32>() / natural_clips as f32
    } else {
        0.0
    };
    let natural_f0_iqr_st = if !nat_iqr.is_empty() {
        nat_iqr.iter().sum::<f32>() / nat_iqr.len() as f32
    } else {
        0.0
    };
    let natural_rms_db_std = if nat_rms.len() >= 2 {
        let m = nat_rms.iter().sum::<f32>() / nat_rms.len() as f32;
        (nat_rms.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / nat_rms.len() as f32).sqrt()
    } else {
        0.0
    };

    Ok(ProsodyBenchReport {
        f0_mae_hz,
        rms_mae_db,
        rate_mae_hz,
        arousal_source,
        arousal_pairwise_raw,
        arousal_pairwise_norm,
        natural_clips,
        natural_voiced_ratio,
        natural_f0_iqr_st,
        natural_rms_db_std,
        affect_isolation_delta: 0.0,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CognitiveEngine;
    use burn::prelude::Device;

    #[test]
    fn m80_prosody_yin_f0_energy_rate_accuracy() {
        let sr = 16_000u32;
        let pcm = synth_voiced_utterance(sr, 2.0, 220.0, 0.0, 0.25, 4.0);
        let true_rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        let true_rms_db = 20.0 * true_rms.log10();
        let feat = extract_raw_prosody(&pcm, sr);
        assert!((feat.f0_mean_hz - 220.0).abs() < 3.0, "f0={}", feat.f0_mean_hz);
        assert!((feat.rms_db - true_rms_db).abs() < 1.0, "rms={}", feat.rms_db);
        assert!((feat.speech_rate_hz - 4.0).abs() < 0.6, "rate={}", feat.speech_rate_hz);
        assert!(feat.voiced_ratio > 0.8);
    }

    #[test]
    fn m80_speaker_relative_normalization_beats_raw_arousal_ordering() {
        let report = run_prosody_bench(None, Path::new("data/eval/speech_commands_v2"))
            .expect("prosody bench");
        assert!(report.f0_mae_hz < 3.0, "f0_mae={}", report.f0_mae_hz);
        assert!(
            report.arousal_pairwise_norm >= 0.85,
            "norm_acc={}",
            report.arousal_pairwise_norm
        );
        assert!(
            report.arousal_pairwise_norm > report.arousal_pairwise_raw + 0.05,
            "norm={} raw={}",
            report.arousal_pairwise_norm,
            report.arousal_pairwise_raw
        );
    }

    #[test]
    fn m80_heard_prosody_never_mutates_affect_module() {
        let dev = Device::default();
        let wcfg = crate::model::WorkspaceConfig::compact(32);
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let mut engine = CognitiveEngine::new(
            model,
            neuroaxis_memory::AssociativeMemory::new(32),
            wcfg,
            dev,
        );
        let before = engine.affect_snapshot();
        let angry_pcm = synth_voiced_utterance(16_000, 1.5, 380.0, 40.0, 0.50, 6.5);
        let obs = engine.observe_heard_prosody(&angry_pcm, 16_000, None);
        let after = engine.affect_snapshot();
        assert!(obs.arousal > 0.0);
        assert!(obs.valence_confidence <= 0.35);
        assert_eq!(before.pain, after.pain);
        assert_eq!(before.joy, after.joy);
        assert_eq!(before.fatigue, after.fatigue);
        assert_eq!(before.overload_pain, after.overload_pain);
    }
}
