//! 3-Plane Mono+Stereo Audio Architecture (`M31`, `D-009`).
//!
//! Splits audition into three orthogonal planes aligned with Neuroaxis's lossy-JEPA world model:
//! - **Plane 1 (Lossy JEPA Semantics + Optional Spatial Branch):**
//!   `ModalityId::audio()` carries mono semantic content, while `ModalityId::audio_spatial()`
//!   carries a 48d binaural spatial cue (`ILD`, `cos/sin IPD`, `ITD`, azimuth, stereo width)
//!   *only* when stereo is present. Mono inputs leave `spatial_frame = None` (explicit
//!   absent-slot semantics; never conflated with centered stereo).
//! - **Plane 2 (On-Demand Auditory Focus / "Auditory Fovea"):**
//!   `ModalityId::audio_focus()` runs delay-and-sum beamforming + soft TF masking (stereo)
//!   or fine-hop spectral zoom (mono) to isolate a target azimuth and/or pitch band.
//! - **Plane 3 (Detached Episodic Acoustic Detail Bank):**
//!   `AcousticDetailBank` stores high-resolution `24×16` log-mel patches and compact PCM
//!   snippets outside the JEPA autodiff graph, keyed by semantic embeddings with 24-probe
//!   coverage-preserving eviction (`1.5×` hysteresis) and `rekey_all` for encoder swaps.

use std::f32::consts::TAU;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use neuroaxis_core::{ConceptId, ModalityId, SensoryFrame, cosine_similarity, l2_norm, l2_normalize};

use crate::model::WorkspaceError;
use crate::perceptual::{
    AudioBuffer, AudioChannelLayout, AudioSpectrogramPipeline, extract_audio_descriptor_from_waveform,
    fft_radix2_complex_slice, hz_to_mel, mel_to_hz, project_perceptual_base,
};

/// Dimensionality of the binaural spatial audio descriptor (`ModalityId::audio_spatial()`).
pub const PERCEPTUAL_AUDIO_SPATIAL_FEAT_DIM: usize = 48;

/// Default capacity of [`AcousticDetailBank`] (detached from autodiff).
pub const DEFAULT_ACOUSTIC_DETAIL_CAPACITY: usize = 512;

/// Number of mel bands stored in each Plane 3 fine acoustic detail patch.
pub const ACOUSTIC_DETAIL_MEL_BANDS: usize = 24;

/// Number of time frames stored in each Plane 3 fine acoustic detail patch.
pub const ACOUSTIC_DETAIL_TIME_FRAMES: usize = 16;

/// Maximum mono PCM snippet length stored per Plane 3 entry (`0.25 s` @ `16 kHz`).
pub const ACOUSTIC_DETAIL_MAX_PCM: usize = 4000;

/// Human interaural head delay constant (`~0.65 ms` at `±90°` azimuth).
const MAX_HEAD_ITD_SECS: f32 = 0.00065;

/// Spatial cue extracted from an [`AudioBuffer`] (Plane 1 spatial branch).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSpatialCue {
    pub is_stereo: bool,
    /// Wideband interaural level difference in dB (`> 0` right louder, `< 0` left louder).
    pub wideband_ild_db: f32,
    /// Interaural time difference in seconds (`> 0` right leads, `< 0` left leads).
    pub itd_seconds: f32,
    /// Estimated horizontal azimuth in `[-1.0, 1.0]` (`-1.0` = hard left, `+1.0` = hard right).
    pub azimuth_est: f32,
    /// Interaural cross-correlation coherence in `[0.0, 1.0]`.
    pub coherence: f32,
    /// 48d spatial descriptor (zeroed on mono).
    pub raw_features: Vec<f32>,
    /// `Some(SensoryFrame)` (`ModalityId::audio_spatial()`) for stereo; `None` for mono.
    pub spatial_frame: Option<SensoryFrame>,
}

/// Target specification for Plane 2 on-demand auditory focus ("auditory fovea").
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AudioFocusTarget {
    /// Target horizontal azimuth in `[-1.0, 1.0]` (`-1.0` = left, `0.0` = center, `+1.0` = right).
    pub azimuth: Option<f32>,
    /// Optional target frequency/pitch band `(low_hz, high_hz)` to boost.
    pub pitch_band_hz: Option<(f32, f32)>,
}

/// High-resolution episodic acoustic patch stored in [`AcousticDetailBank`] (Plane 3).
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticDetailEntry {
    pub semantic_key: Vec<f32>,
    pub concept_id: Option<ConceptId>,
    pub sample_rate: u32,
    pub is_stereo: bool,
    pub azimuth_est: f32,
    /// Fine `24×16` log-mel spectrogram patch (`384` floats).
    pub fine_log_mel: Vec<f32>,
    /// Optional compact mono PCM snippet (`<= 4000` samples) for fine playback/inspection.
    pub pcm_snippet: Vec<f32>,
    /// Optional pooled `192d` speaker embedding (`M79`/`M88`, reused via `detail_anchor` hook).
    pub speaker_embedding: Option<Vec<f32>>,
    pub epoch: u64,
}

/// Full 3-plane audio encoding output from [`AudioSpectrogramPipeline::encode_3plane`].
#[derive(Debug, Clone, PartialEq)]
pub struct Audio3PlaneOutput {
    pub semantic_frame: SensoryFrame,
    pub spatial_cue: AudioSpatialCue,
    pub focus_frame: Option<SensoryFrame>,
    pub isolated_focus_mono: Option<Vec<f32>>,
    pub detail_entry: AcousticDetailEntry,
}

/// Deterministic L2-normalized embedding representing an absent spatial audio slot (mono input).
///
/// Distinct from centered stereo (`azimuth == 0.0`, `stereo_flag == 1.0`) so downstream
/// workspace slots never conflate mono recordings with centered stereo sources.
pub fn absent_spatial_embedding(dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut state: u64 = 0xA0D1_05DA_71A1_0001u64 ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        v.push(u * 2.0 - 1.0);
    }
    l2_normalize(&v)
}

/// Extracts Plane 1 binaural spatial cues (`ILD`, `IPD`, `ITD`, azimuth, stereo width) from `buf`.
///
/// Returns `is_stereo: false` and `spatial_frame: None` for mono inputs.
pub fn extract_spatial_audio_cue(
    buf: &AudioBuffer,
    dim: usize,
) -> Result<AudioSpatialCue, WorkspaceError> {
    if dim == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "audio spatial dim must be positive".to_string(),
        ));
    }
    let (left, right) = match &buf.layout {
        AudioChannelLayout::Mono(_) => {
            return Ok(AudioSpatialCue {
                is_stereo: false,
                wideband_ild_db: 0.0,
                itd_seconds: 0.0,
                azimuth_est: 0.0,
                coherence: 0.0,
                raw_features: vec![0.0; PERCEPTUAL_AUDIO_SPATIAL_FEAT_DIM],
                spatial_frame: None,
            });
        }
        AudioChannelLayout::Stereo { left, right } => (left.as_slice(), right.as_slice()),
    };

    let n = left.len().min(right.len());
    let sr = buf.sample_rate.max(1000) as f32;
    if n == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "cannot extract spatial cues from empty stereo buffer".to_string(),
        ));
    }

    // Wideband energy, RMS, and stereo width.
    let mut e_l = 0.0f64;
    let mut e_r = 0.0f64;
    let mut e_sum = 0.0f64;
    let mut e_diff = 0.0f64;
    for i in 0..n {
        let l = left[i] as f64;
        let r = right[i] as f64;
        e_l += l * l;
        e_r += r * r;
        let s = l + r;
        let d = l - r;
        e_sum += s * s;
        e_diff += d * d;
    }
    let rms_l = (e_l / n as f64).sqrt() as f32;
    let rms_r = (e_r / n as f64).sqrt() as f32;
    let wideband_ild_db = 10.0 * (((e_r + 1e-12) / (e_l + 1e-12)).log10() as f32);
    let lr_ratio = (rms_r - rms_l) / (rms_r + rms_l + 1e-6);
    let stereo_width = ((e_diff / (e_sum + 1e-12)).sqrt() as f32).clamp(0.0, 2.0) * 0.5;

    // Interaural Time Difference (ITD) via normalized cross-correlation over ±1.0 ms.
    // Convention: lag > 0 means right leads (left[t + lag] aligns with right[t]) -> azimuth > 0.
    let max_lag = ((0.001 * sr).ceil() as usize).clamp(1, (n / 4).max(1));
    let norm_denom = (e_l * e_r).sqrt().max(1e-12);
    let mut corr = vec![0.0f32; 2 * max_lag + 1];
    let mut best_idx = max_lag;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, lag_i) in (-(max_lag as isize)..=(max_lag as isize)).enumerate() {
        let mut acc = 0.0f64;
        if lag_i >= 0 {
            let d = lag_i as usize;
            for t in 0..n.saturating_sub(d) {
                acc += (left[t + d] as f64) * (right[t] as f64);
            }
        } else {
            let d = (-lag_i) as usize;
            for t in 0..n.saturating_sub(d) {
                acc += (left[t] as f64) * (right[t + d] as f64);
            }
        }
        let c = (acc / norm_denom) as f32;
        corr[idx] = c;
        if c > best_val {
            best_val = c;
            best_idx = idx;
        }
    }
    // Parabolic sub-sample refinement around peak.
    let mut best_lag = (best_idx as isize - max_lag as isize) as f32;
    if best_idx > 0 && best_idx + 1 < corr.len() {
        let y0 = corr[best_idx - 1];
        let y1 = corr[best_idx];
        let y2 = corr[best_idx + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-6 {
            let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            best_lag += delta;
        }
    }
    let itd_seconds = best_lag / sr;
    let coherence = best_val.clamp(0.0, 1.0);

    // 12 log-spaced frequency bands from 100 Hz to min(7000 Hz, 0.45 * sr).
    let win = 512usize;
    let hop = 256usize;
    let bins = win / 2 + 1;
    let f_min = 100.0f32.min(sr * 0.1);
    let f_max = (sr * 0.45).min(7000.0).max(f_min * 2.0);
    let mut band_edges = [0usize; 13];
    for (b, edge) in band_edges.iter_mut().enumerate() {
        let frac = b as f32 / 12.0;
        let hz = f_min * (f_max / f_min).powf(frac);
        let bin = ((hz * win as f32) / sr).round() as usize;
        *edge = bin.clamp(1, bins - 1);
    }

    let mut band_pl = [0.0f64; 12];
    let mut band_pr = [0.0f64; 12];
    let mut band_cre = [0.0f64; 12];
    let mut band_cim = [0.0f64; 12];
    let mut cent_l_num = 0.0f64;
    let mut cent_l_den = 0.0f64;
    let mut cent_r_num = 0.0f64;
    let mut cent_r_den = 0.0f64;

    let mut buf_l = vec![0.0f32; win];
    let mut buf_r = vec![0.0f32; win];
    let num_stft = if n <= win { 1 } else { (n - win) / hop + 1 };
    let bin_hz = sr as f64 / win as f64;
    for f in 0..num_stft {
        let start = f * hop;
        buf_l.fill(0.0);
        buf_r.fill(0.0);
        let copy_len = (n - start).min(win);
        buf_l[..copy_len].copy_from_slice(&left[start..start + copy_len]);
        buf_r[..copy_len].copy_from_slice(&right[start..start + copy_len]);
        let (l_re, l_im) = fft_radix2_complex_slice(&buf_l);
        let (r_re, r_im) = fft_radix2_complex_slice(&buf_r);

        for k in 1..bins {
            let pl = (l_re[k] * l_re[k] + l_im[k] * l_im[k]) as f64;
            let pr = (r_re[k] * r_re[k] + r_im[k] * r_im[k]) as f64;
            let hz = k as f64 * bin_hz;
            cent_l_num += hz * pl;
            cent_l_den += pl;
            cent_r_num += hz * pr;
            cent_r_den += pr;
        }
        for b in 0..12 {
            let lo = band_edges[b];
            let hi = band_edges[b + 1].max(lo + 1).min(bins);
            for k in lo..hi {
                let lr = l_re[k] as f64;
                let li = l_im[k] as f64;
                let rr = r_re[k] as f64;
                let ri = r_im[k] as f64;
                band_pl[b] += lr * lr + li * li;
                band_pr[b] += rr * rr + ri * ri;
                // R * conj(L) so positive phase corresponds to right leading.
                band_cre[b] += rr * lr + ri * li;
                band_cim[b] += ri * lr - rr * li;
            }
        }
    }

    let mut band_ild = [0.0f32; 12];
    let mut band_cos_ipd = [0.0f32; 12];
    let mut band_sin_ipd = [0.0f32; 12];
    let mut phase_consistency_sum = 0.0f32;
    for b in 0..12 {
        let ild = 10.0 * (((band_pr[b] + 1e-12) / (band_pl[b] + 1e-12)).log10() as f32);
        band_ild[b] = (ild / 12.0).tanh();
        let mag = (band_cre[b] * band_cre[b] + band_cim[b] * band_cim[b]).sqrt();
        if mag > 1e-12 {
            band_cos_ipd[b] = (band_cre[b] / mag) as f32;
            band_sin_ipd[b] = (band_cim[b] / mag) as f32;
        }
        let geom = (band_pl[b] * band_pr[b]).sqrt().max(1e-12);
        phase_consistency_sum += (mag / geom).clamp(0.0, 1.0) as f32;
    }

    let azimuth_itd = (itd_seconds / MAX_HEAD_ITD_SECS).clamp(-1.0, 1.0);
    let azimuth_ild = (wideband_ild_db / 12.0).tanh();
    let azimuth_est = (0.65 * azimuth_itd + 0.35 * azimuth_ild).clamp(-1.0, 1.0);
    let low_az = band_ild[0..4].iter().sum::<f32>() / 4.0;
    let mid_az = band_ild[4..8].iter().sum::<f32>() / 4.0;
    let high_az = band_ild[8..12].iter().sum::<f32>() / 4.0;
    let cent_l = (cent_l_num / (cent_l_den + 1e-12)) as f32;
    let cent_r = (cent_r_num / (cent_r_den + 1e-12)) as f32;
    let cent_delta = ((cent_r - cent_l) / (sr * 0.25)).clamp(-1.0, 1.0);
    let phase_consistency = phase_consistency_sum / 12.0;

    let mut feat = Vec::with_capacity(PERCEPTUAL_AUDIO_SPATIAL_FEAT_DIM);
    feat.extend_from_slice(&band_ild);
    feat.extend_from_slice(&band_cos_ipd);
    feat.extend_from_slice(&band_sin_ipd);
    feat.push(azimuth_ild);
    feat.push(coherence);
    feat.push(azimuth_itd);
    feat.push(azimuth_est);
    feat.push(low_az);
    feat.push(mid_az);
    feat.push(high_az);
    feat.push(lr_ratio);
    feat.push(stereo_width);
    feat.push(cent_delta);
    feat.push(phase_consistency);
    feat.push(1.0); // explicit stereo flag
    debug_assert_eq!(feat.len(), PERCEPTUAL_AUDIO_SPATIAL_FEAT_DIM);

    let raw_features = l2_normalize(&feat);
    let modality = ModalityId::audio_spatial();
    let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
    let spatial_frame = SensoryFrame {
        modality,
        embedding,
        raw_features: Some(raw_features.clone()),
        text: None,
        salience: 1.0,
        source_summary: Some(format!(
            "AudioSpatial(az={azimuth_est:+.2}, itd={:.2}ms, ild={wideband_ild_db:+.1}dB, coh={coherence:.2})",
            itd_seconds * 1000.0
        )),
        is_imagination: false,
        slots: Vec::new(),
        slot_boxes: Vec::new(),
    };

    Ok(AudioSpatialCue {
        is_stereo: true,
        wideband_ild_db,
        itd_seconds,
        azimuth_est,
        coherence,
        raw_features,
        spatial_frame: Some(spatial_frame),
    })
}

/// Linearly interpolates `samples` at fractional index `pos`, clamping outside bounds to `0.0`.
fn sample_linear(samples: &[f32], pos: f32) -> f32 {
    if pos < 0.0 || pos >= (samples.len().saturating_sub(1)) as f32 {
        let idx = pos.round() as isize;
        if idx >= 0 && (idx as usize) < samples.len() {
            return samples[idx as usize];
        }
        return 0.0;
    }
    let i0 = pos.floor() as usize;
    let frac = pos - i0 as f32;
    samples[i0] * (1.0 - frac) + samples[i0 + 1] * frac
}

/// Inverse radix-2 FFT reconstructing a real-valued `n`-sample time-domain frame from its
/// non-redundant positive-frequency bins `(re, im)` of length `n / 2 + 1`.
fn ifft_radix2_real_slice(re_pos: &[f32], im_pos: &[f32], n: usize) -> Vec<f32> {
    if n == 0 || !n.is_power_of_two() || re_pos.len() != n / 2 + 1 || im_pos.len() != n / 2 + 1 {
        return vec![0.0; n];
    }
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let half_bins = n / 2 + 1;
    re[..half_bins].copy_from_slice(&re_pos[..half_bins]);
    im[..half_bins].copy_from_slice(&im_pos[..half_bins]);
    for k in 1..(n / 2) {
        re[n - k] = re_pos[k];
        im[n - k] = -im_pos[k];
    }

    let bits = n.trailing_zeros();
    for i in 0..n {
        let rev = i.reverse_bits() >> (usize::BITS - bits);
        if i < rev {
            re.swap(i, rev);
            im.swap(i, rev);
        }
    }

    let mut len = 2usize;
    let mut tw_re = Vec::with_capacity(n / 2);
    let mut tw_im = Vec::with_capacity(n / 2);
    while len <= n {
        let half = len / 2;
        let angle_step = TAU / (len as f32); // +TAU for inverse FFT
        tw_re.clear();
        tw_im.clear();
        for k in 0..half {
            let angle = angle_step * (k as f32);
            tw_re.push(angle.cos());
            tw_im.push(angle.sin());
        }
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let wr = tw_re[k];
                let wi = tw_im[k];
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = wr * re[start + k + half] - wi * im[start + k + half];
                let t_im = wr * im[start + k + half] + wi * re[start + k + half];
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
            }
        }
        len *= 2;
    }

    let inv_n = 1.0 / (n as f32);
    re.into_iter().map(|x| x * inv_n).collect()
}

/// Plane 2 on-demand auditory focus ("auditory fovea").
///
/// - On stereo inputs with `target.azimuth`: runs delay-and-sum beamforming (`±0.65 ms` head
///   model) followed by a fine-hop (`128`-sample) phase+level soft TF mask (`m ∈ [0.15, 1.0]`)
///   and optional `1.5×` pitch-band weighting.
/// - On mono inputs (or when `azimuth` is `None`): runs fine-hop spectral zoom with optional
///   pitch-band weighting.
///
/// Returns `(SensoryFrame(ModalityId::audio_focus()), isolated_mono_signal)`.
pub fn extract_audio_focus_frame(
    buf: &AudioBuffer,
    target: &AudioFocusTarget,
    dim: usize,
) -> Result<(SensoryFrame, Vec<f32>), WorkspaceError> {
    if dim == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "audio focus dim must be positive".to_string(),
        ));
    }
    let n = buf.num_frames();
    if n == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "cannot extract audio focus from empty buffer".to_string(),
        ));
    }
    let sr = buf.sample_rate.max(1000);
    let sr_f = sr as f32;
    let win = 256usize;
    let hop = 128usize;
    let bins = win / 2 + 1;
    let denom_win = (win - 1) as f32;
    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 * (1.0 - (TAU * i as f32 / denom_win).cos()))
        .collect();

    let pitch_weight = |bin: usize| -> f32 {
        match target.pitch_band_hz {
            Some((lo, hi)) if hi > lo => {
                let hz = (bin as f32) * sr_f / (win as f32);
                if hz >= lo && hz <= hi { 1.5 } else { 0.45 }
            }
            _ => 1.0,
        }
    };

    let isolated = match (&buf.layout, target.azimuth) {
        (AudioChannelLayout::Stereo { left, right }, Some(az_raw)) => {
            let az = az_raw.clamp(-1.0, 1.0);
            let delay_samples = az * MAX_HEAD_ITD_SECS * sr_f;
            let half_d = 0.5 * delay_samples;
            let mut l_al = Vec::with_capacity(n);
            let mut r_al = Vec::with_capacity(n);
            for t in 0..n {
                let tf = t as f32;
                l_al.push(sample_linear(left, tf + half_d));
                r_al.push(sample_linear(right, tf - half_d));
            }

            let target_lr = (az * 0.7).clamp(-0.9, 0.9);
            let mut out = vec![0.0f32; n];
            let mut norm = vec![0.0f32; n];
            let mut fl = vec![0.0f32; win];
            let mut fr = vec![0.0f32; win];
            let num_frames = if n <= win { 1 } else { (n - win) / hop + 1 };

            for f in 0..num_frames {
                let start = f * hop;
                fl.fill(0.0);
                fr.fill(0.0);
                let copy_len = (n - start).min(win);
                fl[..copy_len].copy_from_slice(&l_al[start..start + copy_len]);
                fr[..copy_len].copy_from_slice(&r_al[start..start + copy_len]);
                let (l_re, l_im) = fft_radix2_complex_slice(&fl);
                let (r_re, r_im) = fft_radix2_complex_slice(&fr);

                let mut m_re = vec![0.0f32; bins];
                let mut m_im = vec![0.0f32; bins];
                for k in 0..bins {
                    let mag_l = (l_re[k] * l_re[k] + l_im[k] * l_im[k]).sqrt();
                    let mag_r = (r_re[k] * r_re[k] + r_im[k] * r_im[k]).sqrt();
                    let cos_phi = if mag_l * mag_r > 1e-10 {
                        ((l_re[k] * r_re[k] + l_im[k] * r_im[k]) / (mag_l * mag_r)).clamp(-1.0, 1.0)
                    } else {
                        1.0
                    };
                    let phase_score = 0.5 * (cos_phi + 1.0);
                    let obs_lr = (mag_r - mag_l) / (mag_r + mag_l + 1e-8);
                    let ild_match = (1.0 - (obs_lr - target_lr).abs()).clamp(0.0, 1.0);
                    let spatial_mask =
                        (0.15 + 0.85 * (0.55 * phase_score + 0.45 * ild_match)).clamp(0.15, 1.0);
                    let gain = spatial_mask * pitch_weight(k);
                    m_re[k] = 0.5 * (l_re[k] + r_re[k]) * gain;
                    m_im[k] = 0.5 * (l_im[k] + r_im[k]) * gain;
                }
                let time_frame = ifft_radix2_real_slice(&m_re, &m_im, win);
                for i in 0..copy_len {
                    let w = hann[i];
                    out[start + i] += time_frame[i] * w;
                    norm[start + i] += w * w;
                }
            }
            for i in 0..n {
                if norm[i] > 1e-5 {
                    out[i] /= norm[i];
                }
            }
            out
        }
        _ => {
            let mono = buf.to_mono();
            if target.pitch_band_hz.is_none() {
                mono
            } else {
                let mut out = vec![0.0f32; n];
                let mut norm = vec![0.0f32; n];
                let mut fm = vec![0.0f32; win];
                let num_frames = if n <= win { 1 } else { (n - win) / hop + 1 };
                for f in 0..num_frames {
                    let start = f * hop;
                    fm.fill(0.0);
                    let copy_len = (n - start).min(win);
                    fm[..copy_len].copy_from_slice(&mono[start..start + copy_len]);
                    let (mut re, mut im) = fft_radix2_complex_slice(&fm);
                    for k in 0..bins {
                        let g = pitch_weight(k);
                        re[k] *= g;
                        im[k] *= g;
                    }
                    let time_frame = ifft_radix2_real_slice(&re, &im, win);
                    for i in 0..copy_len {
                        let w = hann[i];
                        out[start + i] += time_frame[i] * w;
                        norm[start + i] += w * w;
                    }
                }
                for i in 0..n {
                    if norm[i] > 1e-5 {
                        out[i] /= norm[i];
                    }
                }
                out
            }
        }
    };

    let raw_features = extract_audio_descriptor_from_waveform(&isolated, sr)?;
    let modality = ModalityId::audio_focus();
    let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
    let frame = SensoryFrame {
        modality,
        embedding,
        raw_features: Some(raw_features),
        text: None,
        salience: 1.0,
        source_summary: Some(format!(
            "AudioFocus(az={:?}, pitch={:?}, stereo={})",
            target.azimuth,
            target.pitch_band_hz,
            buf.is_stereo()
        )),
        is_imagination: false,
        slots: Vec::new(),
        slot_boxes: Vec::new(),
    };
    Ok((frame, isolated))
}

/// Extracts a compact `24×16` fine log-mel patch (`384` floats) for Plane 3 episodic storage.
pub fn extract_fine_log_mel_24x16(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    let total = ACOUSTIC_DETAIL_MEL_BANDS * ACOUSTIC_DETAIL_TIME_FRAMES;
    if samples.is_empty() {
        return vec![0.0; total];
    }
    let sr = sample_rate.max(1000) as f32;
    let win = 256usize;
    let bins = win / 2 + 1;
    let nyq = (sr * 0.5).min(16_000.0);
    let mel_min = hz_to_mel(60.0f32.min(nyq * 0.2));
    let mel_max = hz_to_mel(nyq);
    let mut bin_points = [0.0f32; ACOUSTIC_DETAIL_MEL_BANDS + 2];
    for (m, dst) in bin_points.iter_mut().enumerate() {
        let mel = mel_min + (mel_max - mel_min) * (m as f32) / ((ACOUSTIC_DETAIL_MEL_BANDS + 1) as f32);
        let hz = mel_to_hz(mel);
        *dst = ((hz / nyq) * (bins - 1) as f32).clamp(0.0, (bins - 1) as f32);
    }

    let mut out = Vec::with_capacity(total);
    let mut frame = vec![0.0f32; win];
    let span = samples.len().saturating_sub(win);
    for t in 0..ACOUSTIC_DETAIL_TIME_FRAMES {
        let start = if ACOUSTIC_DETAIL_TIME_FRAMES <= 1 || span == 0 {
            0
        } else {
            (t * span) / (ACOUSTIC_DETAIL_TIME_FRAMES - 1)
        };
        frame.fill(0.0);
        let copy_len = (samples.len() - start).min(win);
        frame[..copy_len].copy_from_slice(&samples[start..start + copy_len]);
        let (re, im) = fft_radix2_complex_slice(&frame);
        let scale = 1.0 / (win as f32);
        for m in 0..ACOUSTIC_DETAIL_MEL_BANDS {
            let left = bin_points[m];
            let center = bin_points[m + 1];
            let right = bin_points[m + 2];
            let mut acc = 0.0f32;
            for k in 0..bins {
                let kf = k as f32;
                let w = if kf >= left && kf <= center && center > left {
                    (kf - left) / (center - left)
                } else if kf > center && kf <= right && right > center {
                    (right - kf) / (right - center)
                } else {
                    0.0
                };
                if w > 0.0 {
                    let p = (re[k] * re[k] + im[k] * im[k]) * scale;
                    acc += w * p;
                }
            }
            out.push((acc + 1e-6).ln());
        }
    }
    out
}

/// Plane 3 detached episodic acoustic detail bank (lives strictly outside the JEPA autodiff graph).
///
/// Uses 24-probe coverage-preserving eviction (`8` candidates, `1.5×` novelty hysteresis) so
/// diverse acoustic memories are retained rather than overwritten by repetitive background noise.
#[derive(Debug, Clone)]
pub struct AcousticDetailBank {
    capacity: usize,
    entries: Vec<AcousticDetailEntry>,
    evictions: u64,
    rejected_redundant: u64,
}

impl Default for AcousticDetailBank {
    fn default() -> Self {
        Self::new(DEFAULT_ACOUSTIC_DETAIL_CAPACITY)
    }
}

impl AcousticDetailBank {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
            evictions: 0,
            rejected_redundant: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn rejected_redundant(&self) -> u64 {
        self.rejected_redundant
    }

    pub fn entries(&self) -> &[AcousticDetailEntry] {
        &self.entries
    }

    /// Inserts an acoustic detail entry, applying 24-probe coverage-preserving eviction when full.
    ///
    /// Returns `true` if the entry was stored (inserted or evicted a more redundant slot),
    /// or `false` if rejected by the `1.5×` hysteresis guard.
    pub fn insert(&mut self, mut entry: AcousticDetailEntry) -> bool {
        if l2_norm(&entry.semantic_key) > 1e-6 {
            entry.semantic_key = l2_normalize(&entry.semantic_key);
        }
        if entry.pcm_snippet.len() > ACOUSTIC_DETAIL_MAX_PCM {
            entry.pcm_snippet.truncate(ACOUSTIC_DETAIL_MAX_PCM);
        }
        if self.entries.len() < self.capacity {
            self.entries.push(entry);
            return true;
        }

        let n = self.entries.len();
        let num_probes = n.min(24);
        let mut probes = Vec::with_capacity(num_probes);
        for p in 0..num_probes {
            probes.push((p * n) / num_probes);
        }

        let num_cands = n.min(8);
        let seed = entry
            .epoch
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(self.evictions)
            .wrapping_add(self.rejected_redundant);
        let mut best_cand = 0usize;
        let mut best_cand_red = f32::NEG_INFINITY;
        for c in 0..num_cands {
            let idx = ((seed as usize).wrapping_add(c.wrapping_mul(n / num_cands.max(1) + 1))) % n;
            let key = &self.entries[idx].semantic_key;
            let mut max_sim = -1.0f32;
            for &p_idx in &probes {
                if p_idx == idx {
                    continue;
                }
                let sim = cosine_similarity(key, &self.entries[p_idx].semantic_key);
                if sim > max_sim {
                    max_sim = sim;
                }
            }
            if max_sim > best_cand_red {
                best_cand_red = max_sim;
                best_cand = idx;
            }
        }

        let mut incoming_red = -1.0f32;
        for &p_idx in &probes {
            let sim = cosine_similarity(&entry.semantic_key, &self.entries[p_idx].semantic_key);
            if sim > incoming_red {
                incoming_red = sim;
            }
        }

        let nov_incoming = (1.0 - incoming_red).max(0.0);
        let nov_victim = (1.0 - best_cand_red).max(0.0);
        if nov_incoming >= 1.5 * nov_victim {
            self.entries[best_cand] = entry;
            self.evictions += 1;
            true
        } else {
            self.rejected_redundant += 1;
            false
        }
    }

    /// Retrieves up to `top_k` stored acoustic detail entries by semantic cosine similarity.
    pub fn retrieve(&self, query_key: &[f32], top_k: usize) -> Vec<(f32, &AcousticDetailEntry)> {
        if top_k == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(f32, &AcousticDetailEntry)> = self
            .entries
            .iter()
            .map(|e| (cosine_similarity(query_key, &e.semantic_key), e))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(top_k);
        scored
    }

    /// Re-keys all stored entries after an encoder swap without discarding their fine mel/PCM patches.
    pub fn rekey_all<F>(&mut self, mut map_fn: F)
    where
        F: FnMut(&[f32]) -> Vec<f32>,
    {
        for entry in &mut self.entries {
            let mapped = map_fn(&entry.semantic_key);
            entry.semantic_key = if l2_norm(&mapped) > 1e-6 {
                l2_normalize(&mapped)
            } else {
                mapped
            };
        }
    }
}

impl AudioSpectrogramPipeline {
    /// Encodes an [`AudioBuffer`] through all 3 audio planes in one call:
    /// - Plane 1: mono semantic `ModalityId::audio()` frame + optional `ModalityId::audio_spatial()` cue.
    /// - Plane 2: optional on-demand `ModalityId::audio_focus()` frame + isolated mono signal.
    /// - Plane 3: detached [`AcousticDetailEntry`] keyed by the semantic embedding.
    pub fn encode_3plane(
        &self,
        buf: &AudioBuffer,
        focus: Option<&AudioFocusTarget>,
        epoch: u64,
        dim: usize,
    ) -> Result<Audio3PlaneOutput, WorkspaceError> {
        let mono = buf.to_mono();
        let semantic_frame = self.encode_waveform(&mono, buf.sample_rate, dim)?;
        let spatial_cue = extract_spatial_audio_cue(buf, dim)?;
        let (focus_frame, isolated_focus_mono) = match focus {
            Some(target) => {
                let (frame, iso) = extract_audio_focus_frame(buf, target, dim)?;
                (Some(frame), Some(iso))
            }
            None => (None, None),
        };
        let detail_source = isolated_focus_mono.as_deref().unwrap_or(&mono);
        let fine_log_mel = extract_fine_log_mel_24x16(detail_source, buf.sample_rate);
        let pcm_len = detail_source.len().min(ACOUSTIC_DETAIL_MAX_PCM);
        let detail_entry = AcousticDetailEntry {
            semantic_key: semantic_frame.embedding.clone(),
            concept_id: None,
            sample_rate: buf.sample_rate,
            is_stereo: spatial_cue.is_stereo,
            azimuth_est: spatial_cue.azimuth_est,
            fine_log_mel,
            pcm_snippet: detail_source[..pcm_len].to_vec(),
            speaker_embedding: None,
            epoch,
        };
        Ok(Audio3PlaneOutput {
            semantic_frame,
            spatial_cue,
            focus_frame,
            isolated_focus_mono,
            detail_entry,
        })
    }
}

/// Decodes little-endian 32-bit float PCM bytes (as emitted by `pw-record --format=f32`)
/// into a mono or stereo [`AudioBuffer`].
pub fn pcm_bytes_to_audio_buffer(bytes: &[u8], channels: u16, sample_rate: u32) -> AudioBuffer {
    let ch = channels.max(1) as usize;
    let frame_bytes = ch * 4;
    let num_frames = bytes.len() / frame_bytes;
    if ch == 1 {
        let mut mono = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            let off = f * 4;
            let s = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            mono.push(if s.is_finite() { s } else { 0.0 });
        }
        return AudioBuffer::mono(mono, sample_rate);
    }
    let mut left = Vec::with_capacity(num_frames);
    let mut right = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let base = f * frame_bytes;
        let l = f32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]);
        let r = f32::from_le_bytes([
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]);
        left.push(if l.is_finite() { l } else { 0.0 });
        right.push(if r.is_finite() { r } else { 0.0 });
    }
    AudioBuffer::stereo(left, right, sample_rate)
}

/// Live stereo/mono PipeWire microphone source backed by `pw-record` (Linux desktop audio).
///
/// Streams fixed-size [`AudioBuffer`] chunks into a bounded `sync_channel(8)` so slow consumers
/// never stall the capture thread, and cleanly kills/reaps `pw-record` on [`Drop`].
pub struct PipewireMicSource {
    rx: Receiver<AudioBuffer>,
    stop_flag: Arc<AtomicBool>,
    child: Option<Child>,
    reader_thread: Option<JoinHandle<()>>,
    sample_rate: u32,
    channels: u16,
}

impl PipewireMicSource {
    /// Spawns `pw-record --format=f32 --rate=<sr> --channels=2 -` (falling back to `--channels=1`
    /// if stereo capture is unavailable).
    pub fn spawn(sample_rate: u32, chunk_frames: usize) -> Result<Self, WorkspaceError> {
        let sr = sample_rate.max(8000);
        let frames = chunk_frames.max(256);
        let (child, channels) = match Self::spawn_pw(sr, 2) {
            Ok(c) => (c, 2u16),
            Err(_) => (Self::spawn_pw(sr, 1)?, 1u16),
        };
        Self::from_child(child, sr, channels, frames)
    }

    fn spawn_pw(sample_rate: u32, channels: u16) -> Result<Child, WorkspaceError> {
        #[cfg(target_os = "macos")]
        {
            Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "avfoundation",
                    "-i",
                    ":0",
                    "-ar",
                    &sample_rate.to_string(),
                    "-ac",
                    &channels.to_string(),
                    "-f",
                    "f32le",
                    "pipe:1",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| {
                    WorkspaceError::Store(format!("failed spawning ffmpeg avfoundation mic: {e}"))
                })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Command::new("pw-record")
                .args([
                    "--format=f32",
                    &format!("--rate={sample_rate}"),
                    &format!("--channels={channels}"),
                    "-",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| WorkspaceError::Store(format!("failed spawning pw-record: {e}")))
        }
    }

    fn from_child(
        mut child: Child,
        sample_rate: u32,
        channels: u16,
        chunk_frames: usize,
    ) -> Result<Self, WorkspaceError> {
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| WorkspaceError::Store("pw-record stdout unavailable".to_string()))?;
        let (tx, rx) = mpsc::sync_channel::<AudioBuffer>(8);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let chunk_bytes = chunk_frames * (channels as usize) * 4;

        let handle = thread::spawn(move || {
            let mut buf = vec![0u8; chunk_bytes];
            while !stop_clone.load(Ordering::Relaxed) {
                let mut filled = 0usize;
                while filled < chunk_bytes && !stop_clone.load(Ordering::Relaxed) {
                    match stdout.read(&mut buf[filled..]) {
                        Ok(0) => return,
                        Ok(n) => filled += n,
                        Err(_) => return,
                    }
                }
                if filled == chunk_bytes {
                    let audio = pcm_bytes_to_audio_buffer(&buf, channels, sample_rate);
                    let _ = tx.try_send(audio);
                }
            }
        });

        Ok(Self {
            rx,
            stop_flag,
            child: Some(child),
            reader_thread: Some(handle),
            sample_rate,
            channels,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn try_recv(&self) -> Option<AudioBuffer> {
        self.rx.try_recv().ok()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Option<AudioBuffer> {
        self.rx.recv_timeout(timeout).ok()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PipewireMicSource {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Pure-Rust deterministic Voice/Sound Activity Detector (VAD) returning `(rms, is_active)`.
pub fn compute_audio_vad_rms(buf: &AudioBuffer, threshold: f32) -> (f32, bool) {
    let mono = buf.to_mono();
    if mono.is_empty() {
        return (0.0, false);
    }
    let energy: f64 = mono
        .iter()
        .map(|&s| {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            v * v
        })
        .sum();
    let rms = (energy / (mono.len() as f64)).sqrt() as f32;
    let thr = threshold.max(1e-5);
    (rms, rms >= thr)
}

/// Accumulates active VAD mic chunks into bounded stereo/mono bursts (`0.5s..=1.0s` @ `16 kHz`)
/// so live `--mic` audio feeds `AudioSpectrogramPipeline::encode_3plane` cleanly without flooding
/// `CognitiveRuntime` with silence.
#[derive(Debug, Clone)]
pub struct Audio3PlaneBurstAccumulator {
    pub sample_rate: u32,
    pub vad_threshold: f32,
    pub min_burst_samples: usize,
    pub max_burst_samples: usize,
    pub silence_hangover_chunks: usize,
    is_stereo: bool,
    active: bool,
    silent_chunks: usize,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl Default for Audio3PlaneBurstAccumulator {
    fn default() -> Self {
        Self::new(16_000, 0.015, 8_000, 16_000, 3)
    }
}

impl Audio3PlaneBurstAccumulator {
    pub fn new(
        sample_rate: u32,
        vad_threshold: f32,
        min_burst_samples: usize,
        max_burst_samples: usize,
        silence_hangover_chunks: usize,
    ) -> Self {
        let min_s = min_burst_samples.max(256);
        let max_s = max_burst_samples.max(min_s);
        Self {
            sample_rate: sample_rate.max(8_000),
            vad_threshold: vad_threshold.max(1e-4),
            min_burst_samples: min_s,
            max_burst_samples: max_s,
            silence_hangover_chunks: silence_hangover_chunks.max(1),
            is_stereo: false,
            active: false,
            silent_chunks: 0,
            left: Vec::with_capacity(max_s),
            right: Vec::with_capacity(max_s),
        }
    }

    pub fn clear(&mut self) {
        self.active = false;
        self.silent_chunks = 0;
        self.left.clear();
        self.right.clear();
    }

    /// Pushes one live audio chunk; returns `Some(AudioBuffer)` when an active burst completes.
    pub fn push_chunk(&mut self, buf: &AudioBuffer) -> Option<AudioBuffer> {
        let (_, voiced) = compute_audio_vad_rms(buf, self.vad_threshold);
        if !self.active && !voiced {
            return None;
        }
        if !self.active {
            self.active = true;
            self.silent_chunks = 0;
            self.sample_rate = buf.sample_rate.max(8_000);
            self.is_stereo = matches!(buf.layout, AudioChannelLayout::Stereo { .. });
            self.left.clear();
            self.right.clear();
        }
        match &buf.layout {
            AudioChannelLayout::Stereo { left, right } => {
                if !self.is_stereo && !self.left.is_empty() {
                    self.right = self.left.clone();
                }
                self.is_stereo = true;
                let n = left.len().min(right.len());
                self.left.extend_from_slice(&left[..n]);
                self.right.extend_from_slice(&right[..n]);
            }
            AudioChannelLayout::Mono(m) => {
                self.left.extend_from_slice(m);
                if self.is_stereo {
                    self.right.extend_from_slice(m);
                }
            }
        }
        if voiced {
            self.silent_chunks = 0;
        } else {
            self.silent_chunks = self.silent_chunks.saturating_add(1);
        }

        let reached_cap = self.left.len() >= self.max_burst_samples;
        let ended_after_voice = self.silent_chunks >= self.silence_hangover_chunks;
        if reached_cap || ended_after_voice {
            let ready = self.left.len() >= self.min_burst_samples;
            let sr = self.sample_rate;
            let stereo = self.is_stereo && self.right.len() == self.left.len();
            let mut l = std::mem::take(&mut self.left);
            let mut r = std::mem::take(&mut self.right);
            self.active = false;
            self.silent_chunks = 0;
            if ready {
                l.truncate(self.max_burst_samples);
                if stereo {
                    r.truncate(l.len());
                    return Some(AudioBuffer {
                        sample_rate: sr,
                        layout: AudioChannelLayout::Stereo { left: l, right: r },
                    });
                }
                return Some(AudioBuffer {
                    sample_rate: sr,
                    layout: AudioChannelLayout::Mono(l),
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceptual::{fft_radix2_power_slice, read_wav_audio, read_wav_mono, write_wav_stereo_pcm16};
    use neuroaxis_core::{deterministic_unit_vec, stable_hash};

    fn synth_tone(freq_hz: f32, sr: u32, len: usize, amp: f32, delay_samples: f32) -> Vec<f32> {
        let sr_f = sr as f32;
        (0..len)
            .map(|i| {
                let t = (i as f32 - delay_samples) / sr_f;
                if t < 0.0 {
                    0.0
                } else {
                    amp * (TAU * freq_hz * t).sin()
                }
            })
            .collect()
    }

    fn synth_broadband_chirp(sr: u32, len: usize, amp: f32, delay_samples: f32) -> Vec<f32> {
        let sr_f = sr as f32;
        let dur = (len as f32) / sr_f;
        (0..len)
            .map(|i| {
                let t = (i as f32 - delay_samples) / sr_f;
                if t < 0.0 {
                    0.0
                } else {
                    let f = 250.0 + 1800.0 * (t / dur);
                    amp * (TAU * f * t).sin()
                }
            })
            .collect()
    }

    #[test]
    fn stereo_wav_roundtrip_preserves_channels_and_mono_downmix() {
        let sr = 16_000u32;
        let left = synth_tone(440.0, sr, 1024, 0.8, 0.0);
        let right = synth_tone(880.0, sr, 1024, 0.4, 0.0);
        let tmp = std::env::temp_dir().join(format!("neuroaxis_m31_stereo_{}.wav", std::process::id()));
        write_wav_stereo_pcm16(&tmp, &left, &right, sr).expect("write stereo wav");

        let buf = read_wav_audio(&tmp).expect("read stereo wav");
        let (mono, mono_sr) = read_wav_mono(&tmp).expect("read mono downmix");
        let _ = std::fs::remove_file(&tmp);

        assert!(buf.is_stereo());
        assert_eq!(buf.sample_rate, sr);
        assert_eq!(mono_sr, sr);
        assert_eq!(buf.num_frames(), 1024);
        assert_eq!(mono.len(), 1024);

        let expected_mono = buf.to_mono();
        let max_diff = mono
            .iter()
            .zip(expected_mono.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "mono downmix parity diff={max_diff}");
    }

    #[test]
    fn complex_fft_matches_power_spectrum_within_1e6() {
        let frame: Vec<f32> = (0..256)
            .map(|i| ((i as f32) * 0.13).sin() + 0.5 * ((i as f32) * 0.41).cos())
            .collect();
        let (re, im) = fft_radix2_complex_slice(&frame);
        let power = fft_radix2_power_slice(&frame);
        assert_eq!(re.len(), 129);
        assert_eq!(im.len(), 129);
        assert_eq!(power.len(), 129);
        let scale = 1.0 / 256.0;
        let max_diff = (0..129)
            .map(|k| ((re[k] * re[k] + im[k] * im[k]) * scale - power[k]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "FFT power parity diff={max_diff}");
    }

    #[test]
    fn spatial_audio_discriminates_left_right_and_keeps_mono_slot_absent() {
        let sr = 16_000u32;
        let n = 4096usize;
        // Source on RIGHT: right leads by 8 samples (~0.5ms) and is louder.
        let left_r = synth_broadband_chirp(sr, n, 0.35, 8.0);
        let right_r = synth_broadband_chirp(sr, n, 0.90, 0.0);
        let buf_right = AudioBuffer::stereo(left_r, right_r, sr);

        // Source on LEFT: left leads by 8 samples (~0.5ms) and is louder.
        let left_l = synth_broadband_chirp(sr, n, 0.90, 0.0);
        let right_l = synth_broadband_chirp(sr, n, 0.35, 8.0);
        let buf_left = AudioBuffer::stereo(left_l, right_l, sr);

        // Centered stereo vs mono.
        let center_sig = synth_broadband_chirp(sr, n, 0.7, 0.0);
        let buf_center = AudioBuffer::stereo(center_sig.clone(), center_sig.clone(), sr);
        let buf_mono = AudioBuffer::mono(center_sig, sr);

        let cue_r = extract_spatial_audio_cue(&buf_right, 64).expect("cue right");
        let cue_l = extract_spatial_audio_cue(&buf_left, 64).expect("cue left");
        let cue_c = extract_spatial_audio_cue(&buf_center, 64).expect("cue center");
        let cue_m = extract_spatial_audio_cue(&buf_mono, 64).expect("cue mono");

        assert!(cue_r.is_stereo && cue_r.azimuth_est > 0.35 && cue_r.itd_seconds > 0.0 && cue_r.wideband_ild_db > 3.0);
        assert!(cue_l.is_stereo && cue_l.azimuth_est < -0.35 && cue_l.itd_seconds < 0.0 && cue_l.wideband_ild_db < -3.0);
        assert!(cue_c.is_stereo && cue_c.azimuth_est.abs() < 0.05);
        assert!(!cue_m.is_stereo && cue_m.spatial_frame.is_none());

        let center_emb = &cue_c.spatial_frame.expect("center frame").embedding;
        let absent_emb = absent_spatial_embedding(64);
        assert!(
            cosine_similarity(center_emb, &absent_emb) < 0.5,
            "absent mono spatial embedding must be distinct from centered stereo"
        );
    }

    #[test]
    fn cocktail_party_beamforming_improves_target_snr_by_over_3db() {
        let sr = 16_000u32;
        let n = 4096usize;
        // Target: 440 Hz tone on the RIGHT (+0.5ms lead, right louder).
        let tgt_r = synth_tone(440.0, sr, n, 0.85, 0.0);
        let tgt_l = synth_tone(440.0, sr, n, 0.25, 8.0);
        // Interferer: 1500 Hz tone on the LEFT (-0.5ms lead, left louder).
        let int_l = synth_tone(1500.0, sr, n, 0.85, 0.0);
        let int_r = synth_tone(1500.0, sr, n, 0.25, 8.0);

        let left: Vec<f32> = tgt_l.iter().zip(int_l.iter()).map(|(a, b)| a + b).collect();
        let right: Vec<f32> = tgt_r.iter().zip(int_r.iter()).map(|(a, b)| a + b).collect();
        let mix = AudioBuffer::stereo(left, right, sr);
        let mono_mix = mix.to_mono();

        let band_energy = |sig: &[f32], freq_lo: f32, freq_hi: f32| -> f32 {
            let win = 512usize;
            let bins = win / 2 + 1;
            let mut acc = 0.0f32;
            for start in (0..sig.len().saturating_sub(win)).step_by(256) {
                let (re, im) = fft_radix2_complex_slice(&sig[start..start + win]);
                for k in 0..bins {
                    let hz = (k as f32) * (sr as f32) / (win as f32);
                    if hz >= freq_lo && hz <= freq_hi {
                        acc += re[k] * re[k] + im[k] * im[k];
                    }
                }
            }
            acc
        };

        let snr_before_db =
            10.0 * ((band_energy(&mono_mix, 350.0, 550.0) + 1e-9) / (band_energy(&mono_mix, 1350.0, 1650.0) + 1e-9)).log10();
        let target = AudioFocusTarget {
            azimuth: Some(0.85),
            pitch_band_hz: Some((350.0, 550.0)),
        };
        let (focus_frame, isolated) = extract_audio_focus_frame(&mix, &target, 64).expect("focus");
        assert_eq!(focus_frame.modality, ModalityId::audio_focus());
        let snr_after_db =
            10.0 * ((band_energy(&isolated, 350.0, 550.0) + 1e-9) / (band_energy(&isolated, 1350.0, 1650.0) + 1e-9)).log10();

        assert!(
            snr_after_db - snr_before_db > 3.0,
            "expected beamforming SNR gain > +3 dB, got before={snr_before_db:.2}dB after={snr_after_db:.2}dB"
        );
    }

    #[test]
    fn acoustic_detail_bank_retrieves_evicts_redundancy_and_rekeys() {
        let mut bank = AcousticDetailBank::new(6);
        let pipe = AudioSpectrogramPipeline::new();
        let sr = 16_000u32;

        // Fill with 4 near-duplicate entries of cluster A and 2 distinct entries B, C.
        let key_a = deterministic_unit_vec(stable_hash(b"cluster_a"), 32);
        let key_b = deterministic_unit_vec(stable_hash(b"cluster_b"), 32);
        let key_c = deterministic_unit_vec(stable_hash(b"cluster_c"), 32);
        let key_d = deterministic_unit_vec(stable_hash(b"cluster_d"), 32);

        let tone = AudioBuffer::mono(synth_tone(440.0, sr, 2048, 0.7, 0.0), sr);
        let out = pipe.encode_3plane(&tone, None, 1, 32).expect("encode_3plane");
        assert_eq!(
            out.detail_entry.fine_log_mel.len(),
            ACOUSTIC_DETAIL_MEL_BANDS * ACOUSTIC_DETAIL_TIME_FRAMES
        );
        assert!(out.detail_entry.pcm_snippet.len() <= ACOUSTIC_DETAIL_MAX_PCM);

        for ep in 0..4u64 {
            let mut e = out.detail_entry.clone();
            e.semantic_key = key_a.clone();
            e.epoch = ep;
            assert!(bank.insert(e));
        }
        for (ep, k) in [(4u64, &key_b), (5u64, &key_c)] {
            let mut e = out.detail_entry.clone();
            e.semantic_key = k.clone();
            e.epoch = ep;
            assert!(bank.insert(e));
        }
        assert_eq!(bank.len(), 6);

        // Inserting a novel cluster D should evict one of the redundant cluster A slots.
        let mut novel = out.detail_entry.clone();
        novel.semantic_key = key_d.clone();
        novel.epoch = 6;
        assert!(bank.insert(novel));
        assert_eq!(bank.evictions(), 1);
        let top = bank.retrieve(&key_d, 1);
        assert_eq!(top.len(), 1);
        assert!(top[0].0 > 0.99);

        // Re-keying transforms semantic keys while preserving fine_log_mel verbatim.
        let mel_before = bank.entries()[0].fine_log_mel.clone();
        bank.rekey_all(|k| k.iter().rev().copied().collect());
        assert_eq!(bank.entries()[0].fine_log_mel, mel_before);
        let rev_d: Vec<f32> = key_d.iter().rev().copied().collect();
        let top_after = bank.retrieve(&rev_d, 1);
        assert!(top_after[0].0 > 0.99);
    }

    #[test]
    fn pcm_bytes_decodes_mono_and_stereo_f32() {
        let mut bytes = Vec::new();
        for &v in &[0.25f32, -0.5, 0.75, -0.25] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let stereo = pcm_bytes_to_audio_buffer(&bytes, 2, 16_000);
        assert!(stereo.is_stereo());
        assert_eq!(stereo.num_frames(), 2);
        let mono = pcm_bytes_to_audio_buffer(&bytes, 1, 16_000);
        assert!(!mono.is_stereo());
        assert_eq!(mono.num_frames(), 4);
    }

    #[test]
    fn vad_and_burst_accumulator_emit_stereo_burst_and_ignore_silence() {
        let sr = 16_000u32;
        let silence = AudioBuffer {
            sample_rate: sr,
            layout: AudioChannelLayout::Stereo {
                left: vec![0.0; 1024],
                right: vec![0.0; 1024],
            },
        };
        let (rms_s, act_s) = compute_audio_vad_rms(&silence, 0.015);
        assert!(rms_s < 1e-5 && !act_s);

        let tone_l = synth_tone(440.0, sr, 1024, 0.4, 0.0);
        let tone_r = synth_tone(440.0, sr, 1024, 0.2, 4.0);
        let active = AudioBuffer {
            sample_rate: sr,
            layout: AudioChannelLayout::Stereo {
                left: tone_l,
                right: tone_r,
            },
        };
        let (rms_a, act_a) = compute_audio_vad_rms(&active, 0.015);
        assert!(rms_a > 0.1 && act_a);

        let mut acc = Audio3PlaneBurstAccumulator::new(sr, 0.015, 2048, 8192, 2);
        assert!(acc.push_chunk(&silence).is_none());
        assert!(acc.push_chunk(&active).is_none());
        assert!(acc.push_chunk(&active).is_none());
        assert!(acc.push_chunk(&silence).is_none());
        let burst = acc.push_chunk(&silence).expect("expected completed stereo burst");
        assert!(burst.is_stereo());
        assert!(burst.num_frames() >= 2048);
    }
}
