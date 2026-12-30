//! Native Spoken Audio Output Pipeline — Plane-3 Acoustic Synthesis (`M45`).
//!
//! Pure-Rust, zero-dependency `16 kHz` formant/diphone prosody synthesizer implementing
//! [`RoutedDecoder`] for [`DecoderChannelKind::AudioSpeech`]:
//! - Unicode-safe EN/PT/DE grapheme-to-phoneme diphone parser with smooth formant coarticulation.
//! - Klatt-style 3-formant 2nd-order IIR resonator bank driven by a Rosenberg-like glottal pulse
//!   oscillator (voiced) + deterministic white noise (fricatives/plosives) + soft limiter
//!   strictly guaranteeing finite samples with `peak_abs <= 0.98`.
//! - Conditioned on [`AffectSnapshot`] (pitch/tempo/energy modulation), Broca [`DiscourseIntent`]
//!   (rising interrogative terminal `F0` vs declarative falling `F0`), and Plane-3
//!   [`AcousticDetailBank`] timbre/spectral-centroid conditioning (`formant_shift_ratio`).
//! - Strictly silent (`0` audio leaks) during `Idle`, `SleepConsolidation`, and dormant ticks.

use std::collections::VecDeque;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;

use neuroaxis_core::{
    AffectSnapshot, CognitiveAction, DecoderChannelKind, DecoderId, LanguageTag,
    RoutedOutputPacket,
};

use crate::audio_spatial::AcousticDetailEntry;
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::RoutedDecoder;
use crate::perceptual::write_wav_pcm16;
use crate::speech_decoder::DiscourseIntent;

/// Canonical native voice synthesis sample rate (`16 kHz` mono PCM).
pub const VOICE_SAMPLE_RATE: u32 = 16_000;

/// Configuration governing base pitch, speaking rate, timbre scale, peak ceiling, and optional
/// non-blocking `pw-play` playback (`M45`).
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceProsodyConfig {
    pub base_f0_hz: f32,
    pub base_phoneme_secs: f32,
    pub formant_scale: f32,
    pub energy: f32,
    pub max_peak: f32,
    pub enable_pw_play: bool,
    pub output_wav_dir: Option<PathBuf>,
}

impl Default for VoiceProsodyConfig {
    fn default() -> Self {
        Self {
            base_f0_hz: 135.0,
            base_phoneme_secs: 0.068,
            formant_scale: 1.0,
            energy: 0.72,
            max_peak: 0.95,
            enable_pw_play: false,
            output_wav_dir: None,
        }
    }
}

/// Complete conditioning payload for one native spoken utterance synthesis request (`M45`).
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSynthesisRequest {
    pub text: String,
    pub lang: LanguageTag,
    pub intent: DiscourseIntent,
    pub affect: AffectSnapshot,
    pub detail_anchor: Option<AcousticDetailEntry>,
}

/// Synthesized `16 kHz` mono PCM audio and inspectable prosody telemetry (`M45`).
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesizedSpeech {
    pub sample_rate: u32,
    pub pcm_f32: Vec<f32>,
    pub duration_secs: f32,
    pub mean_f0_hz: f32,
    pub terminal_f0_hz: f32,
    pub speaking_rate_scale: f32,
    pub peak_abs: f32,
    pub formant_shift_ratio: f32,
    pub phoneme_count: usize,
}

impl SynthesizedSpeech {
    /// Returns an empty silent speech output (`0` samples, zero leaks).
    pub fn silent() -> Self {
        Self {
            sample_rate: VOICE_SAMPLE_RATE,
            pcm_f32: Vec::new(),
            duration_secs: 0.0,
            mean_f0_hz: 0.0,
            terminal_f0_hz: 0.0,
            speaking_rate_scale: 1.0,
            peak_abs: 0.0,
            formant_shift_ratio: 1.0,
            phoneme_count: 0,
        }
    }

    /// Writes synthesized `16 kHz` mono PCM to a canonical 16-bit RIFF/WAVE file.
    pub fn write_wav(&self, path: &Path) -> Result<(), WorkspaceError> {
        write_wav_pcm16(path, &self.pcm_f32, self.sample_rate)
    }

    /// Computes a fast power-weighted spectral centroid in Hz via 256-point windowed DFT frames,
    /// useful for verifying Plane-3 timbre / formant shifts.
    pub fn spectral_centroid_hz(&self) -> f32 {
        const N: usize = 256;
        if self.pcm_f32.len() < N || self.sample_rate == 0 {
            return 0.0;
        }
        let hop = N;
        let half = N / 2;
        let df = self.sample_rate as f32 / N as f32;
        let mut weighted_freq = 0.0f64;
        let mut total_power = 0.0f64;

        let mut start = 0usize;
        while start + N <= self.pcm_f32.len() {
            let frame = &self.pcm_f32[start..start + N];
            let frame_e: f32 = frame.iter().map(|s| s * s).sum();
            if frame_e > 1e-4 {
                for k in 1..half {
                    let omega = 2.0 * PI * (k as f32) / (N as f32);
                    let mut re = 0.0f32;
                    let mut im = 0.0f32;
                    for (n, &x) in frame.iter().enumerate() {
                        let w = 0.5 * (1.0 - (2.0 * PI * n as f32 / (N as f32 - 1.0)).cos());
                        let xw = x * w;
                        let a = omega * n as f32;
                        re += xw * a.cos();
                        im -= xw * a.sin();
                    }
                    let mag = (re * re + im * im).sqrt() as f64;
                    weighted_freq += (k as f64 * df as f64) * mag;
                    total_power += mag;
                }
            }
            start += hop;
        }

        if total_power > 1e-9 {
            (weighted_freq / total_power) as f32
        } else {
            0.0
        }
    }
}

/// Optional non-blocking PipeWire WAV playback helper (`pw-play`).
///
/// Spawns `pw-play <path>` detached with null stdio when `pw-play` is present on PATH, and
/// returns `Ok(None)` gracefully on headless machines without PipeWire.
pub fn play_wav_nonblocking(path: &Path) -> Result<Option<Child>, WorkspaceError> {
    if !path.is_file() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "cannot play missing WAV file '{}'",
            path.display()
        )));
    }
    #[cfg(target_os = "macos")]
    let player = "afplay";
    #[cfg(not(target_os = "macos"))]
    let player = "pw-play";
    match Command::new(player)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => Ok(Some(child)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(WorkspaceError::Store(format!("{player} spawn failed: {e}"))),
    }
}

#[derive(Debug, Clone, Copy)]
struct PhonemeTarget {
    f1: f32,
    f2: f32,
    f3: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    voiced_gain: f32,
    noise_gain: f32,
    rel_dur: f32,
    is_pause: bool,
}

impl PhonemeTarget {
    const fn pause(rel_dur: f32) -> Self {
        Self {
            f1: 500.0,
            f2: 1500.0,
            f3: 2500.0,
            b1: 120.0,
            b2: 140.0,
            b3: 200.0,
            voiced_gain: 0.0,
            noise_gain: 0.0,
            rel_dur,
            is_pause: true,
        }
    }

    const fn vowel(f1: f32, f2: f32, f3: f32, rel_dur: f32) -> Self {
        Self {
            f1,
            f2,
            f3,
            b1: 80.0,
            b2: 110.0,
            b3: 150.0,
            voiced_gain: 1.0,
            noise_gain: 0.02,
            rel_dur,
            is_pause: false,
        }
    }

    const fn sonorant(f1: f32, f2: f32, f3: f32, rel_dur: f32) -> Self {
        Self {
            f1,
            f2,
            f3,
            b1: 100.0,
            b2: 140.0,
            b3: 180.0,
            voiced_gain: 0.72,
            noise_gain: 0.04,
            rel_dur,
            is_pause: false,
        }
    }

    const fn fricative(f1: f32, f2: f32, f3: f32, voiced_gain: f32, noise_gain: f32) -> Self {
        Self {
            f1,
            f2,
            f3,
            b1: 220.0,
            b2: 320.0,
            b3: 480.0,
            voiced_gain,
            noise_gain,
            rel_dur: 0.85,
            is_pause: false,
        }
    }

    const fn plosive(f1: f32, f2: f32, f3: f32, voiced: bool) -> Self {
        Self {
            f1,
            f2,
            f3,
            b1: 180.0,
            b2: 260.0,
            b3: 360.0,
            voiced_gain: if voiced { 0.45 } else { 0.0 },
            noise_gain: if voiced { 0.25 } else { 0.55 },
            rel_dur: 0.55,
            is_pause: false,
        }
    }
}

/// Unicode-safe EN/PT/DE grapheme-to-phoneme parser mapping text into IPA formant targets.
fn text_to_phonemes(text: &str) -> Vec<PhonemeTarget> {
    let chars: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    let mut out = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let next = chars.get(i + 1).copied();

        // Check common EN/PT/DE digraphs first.
        if let Some(nx) = next {
            let digraph = match (ch, nx) {
                ('s', 'h') | ('c', 'h') => {
                    Some(PhonemeTarget::fricative(1800.0, 2900.0, 4200.0, 0.0, 0.58))
                }
                ('t', 'h') => Some(PhonemeTarget::fricative(1400.0, 2600.0, 4400.0, 0.15, 0.42)),
                ('n', 'g') | ('n', 'h') => Some(PhonemeTarget::sonorant(280.0, 1750.0, 2450.0, 0.85)),
                ('l', 'h') => Some(PhonemeTarget::sonorant(330.0, 1950.0, 2650.0, 0.80)),
                ('p', 'h') => Some(PhonemeTarget::fricative(1200.0, 2400.0, 4100.0, 0.0, 0.48)),
                ('r', 'r') => Some(PhonemeTarget::fricative(900.0, 1900.0, 3100.0, 0.20, 0.45)),
                _ => None,
            };
            if let Some(ph) = digraph {
                out.push(ph);
                i += 2;
                continue;
            }
        }

        let target = match ch {
            // Open & front/back vowels (EN, PT, DE)
            'a' | 'á' | 'à' | 'â' | 'ã' => Some(PhonemeTarget::vowel(730.0, 1090.0, 2440.0, 1.15)),
            'ä' => Some(PhonemeTarget::vowel(660.0, 1720.0, 2410.0, 1.10)),
            'e' | 'é' | 'ê' => Some(PhonemeTarget::vowel(530.0, 1840.0, 2480.0, 1.05)),
            'i' | 'í' | 'y' => Some(PhonemeTarget::vowel(270.0, 2290.0, 3010.0, 1.00)),
            'o' | 'ó' | 'ô' | 'õ' => Some(PhonemeTarget::vowel(570.0, 840.0, 2410.0, 1.10)),
            'ö' => Some(PhonemeTarget::vowel(440.0, 1520.0, 2280.0, 1.05)),
            'u' | 'ú' => Some(PhonemeTarget::vowel(300.0, 870.0, 2240.0, 1.05)),
            'ü' => Some(PhonemeTarget::vowel(290.0, 1960.0, 2320.0, 1.05)),
            // Sonorants (nasals, liquids, glides)
            'm' => Some(PhonemeTarget::sonorant(270.0, 1100.0, 2200.0, 0.85)),
            'n' => Some(PhonemeTarget::sonorant(280.0, 1550.0, 2450.0, 0.82)),
            'l' => Some(PhonemeTarget::sonorant(350.0, 1150.0, 2650.0, 0.80)),
            'r' => Some(PhonemeTarget::sonorant(480.0, 1350.0, 1700.0, 0.78)),
            'w' => Some(PhonemeTarget::sonorant(310.0, 720.0, 2250.0, 0.75)),
            // Fricatives & affricates
            's' | 'ç' | 'ß' | 'x' => {
                Some(PhonemeTarget::fricative(2400.0, 3800.0, 5200.0, 0.0, 0.56))
            }
            'z' => Some(PhonemeTarget::fricative(2100.0, 3500.0, 4800.0, 0.40, 0.40)),
            'f' => Some(PhonemeTarget::fricative(1300.0, 2500.0, 4200.0, 0.0, 0.45)),
            'v' => Some(PhonemeTarget::fricative(1100.0, 2200.0, 3600.0, 0.45, 0.30)),
            'h' => Some(PhonemeTarget::fricative(600.0, 1600.0, 2600.0, 0.0, 0.36)),
            'j' => Some(PhonemeTarget::fricative(1600.0, 2700.0, 3900.0, 0.45, 0.32)),
            // Plosives
            'p' => Some(PhonemeTarget::plosive(400.0, 1100.0, 2300.0, false)),
            'b' => Some(PhonemeTarget::plosive(320.0, 1050.0, 2250.0, true)),
            't' => Some(PhonemeTarget::plosive(450.0, 1850.0, 2900.0, false)),
            'd' => Some(PhonemeTarget::plosive(360.0, 1750.0, 2750.0, true)),
            'k' | 'c' | 'q' => Some(PhonemeTarget::plosive(420.0, 1550.0, 2450.0, false)),
            'g' => Some(PhonemeTarget::plosive(340.0, 1450.0, 2350.0, true)),
            // Prosodic pauses
            ' ' => Some(PhonemeTarget::pause(0.45)),
            ',' | ';' | ':' => Some(PhonemeTarget::pause(1.10)),
            '.' | '!' | '?' => Some(PhonemeTarget::pause(1.45)),
            _ => None,
        };
        if let Some(ph) = target {
            // Collapse consecutive spaces cleanly.
            if !(ph.is_pause && out.last().is_some_and(|p: &PhonemeTarget| p.is_pause)) {
                out.push(ph);
            }
        }
        i += 1;
    }
    out
}

/// 2nd-order Klatt-style bandpass resonator (`y[n] = a*x[n] + b*y[n-1] + c*y[n-2]`).
#[derive(Debug, Clone, Copy, Default)]
struct Resonator {
    y1: f32,
    y2: f32,
}

impl Resonator {
    #[inline]
    fn step(&mut self, x: f32, freq_hz: f32, bw_hz: f32, sr: f32) -> f32 {
        let f = freq_hz.clamp(80.0, sr * 0.45);
        let bw = bw_hz.clamp(40.0, sr * 0.25);
        let r = (-PI * bw / sr).exp();
        let c = -(r * r);
        let b = 2.0 * r * (2.0 * PI * f / sr).cos();
        let a = (1.0 - b - c).max(0.0);
        let y = a * x + b * self.y1 + c * self.y2;
        self.y2 = self.y1;
        self.y1 = if y.is_finite() { y.clamp(-10.0, 10.0) } else { 0.0 };
        self.y1
    }
}

/// Extracts a normalized spectral centroid `[0.0, 1.0]` from a Plane-3 [`AcousticDetailEntry`]'s
/// `24×16` fine log-mel patch (`384` floats) to condition speaker timbre (`formant_shift_ratio`).
fn extract_plane3_timbre_centroid(anchor: &AcousticDetailEntry) -> f32 {
    const MEL_BINS: usize = 16;
    if anchor.fine_log_mel.len() < MEL_BINS {
        return 0.5;
    }
    let frames = anchor.fine_log_mel.len() / MEL_BINS;
    let mut bin_means = [0.0f32; MEL_BINS];
    for f in 0..frames {
        let base = f * MEL_BINS;
        for b in 0..MEL_BINS {
            let v = anchor.fine_log_mel[base + b];
            if v.is_finite() {
                bin_means[b] += v;
            }
        }
    }
    let inv_f = 1.0 / (frames.max(1) as f32);
    let mut min_v = f32::INFINITY;
    for bm in &mut bin_means {
        *bm *= inv_f;
        if *bm < min_v {
            min_v = *bm;
        }
    }
    let mut weighted = 0.0f32;
    let mut total = 0.0f32;
    for (b, &val) in bin_means.iter().enumerate() {
        // Shift above floor and exponentiate gently so high-energy mel bands dominate centroid.
        let w = (val - min_v).clamp(0.0, 12.0).exp() - 1.0;
        weighted += (b as f32 / (MEL_BINS - 1) as f32) * w;
        total += w;
    }
    if total > 1e-6 {
        (weighted / total).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Pure-Rust formant/diphone prosody synthesizer (`M45`, zero external crates).
#[derive(Debug, Clone)]
pub struct FormantVoiceSynthesizer {
    config: VoiceProsodyConfig,
}

impl Default for FormantVoiceSynthesizer {
    fn default() -> Self {
        Self::new(VoiceProsodyConfig::default())
    }
}

impl FormantVoiceSynthesizer {
    pub fn new(config: VoiceProsodyConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &VoiceProsodyConfig {
        &self.config
    }

    /// Synthesizes a `16 kHz` finite mono PCM utterance conditioned on affect, Broca intent,
    /// and optional Plane-3 [`AcousticDetailEntry`] timbre anchor.
    pub fn synthesize(&self, req: &VoiceSynthesisRequest) -> SynthesizedSpeech {
        // Strictly emit zero audio for SleepConsolidation or blank text.
        if req.intent == DiscourseIntent::SleepConsolidation || req.text.trim().is_empty() {
            return SynthesizedSpeech::silent();
        }
        let phonemes = text_to_phonemes(&req.text);
        if phonemes.is_empty() || phonemes.iter().all(|p| p.is_pause) {
            return SynthesizedSpeech::silent();
        }

        // 1. Affect modulation: Joy/positive valence raises F0 & tempo; Pain/overload lowers & slows.
        let joy = req.affect.joy.clamp(0.0, 2.0);
        let pain = (req.affect.pain + req.affect.overload_pain).clamp(0.0, 2.0);
        let valence = req.affect.valence.clamp(-2.0, 2.0);

        let affect_f0_mult = (1.0 + 0.16 * joy + 0.06 * valence - 0.14 * pain).clamp(0.74, 1.38);
        let affect_rate_mult = (1.0 + 0.14 * joy - 0.16 * pain).clamp(0.72, 1.35);
        let affect_energy_mult = (1.0 + 0.12 * joy - 0.18 * pain).clamp(0.55, 1.25);

        // 2. Broca DiscourseIntent modulation (prosody contour & speaking rate).
        let is_question = matches!(
            req.intent,
            DiscourseIntent::CuriosityQuestion | DiscourseIntent::UncertainNameless
        ) || req.text.trim_end().ends_with('?');
        let intent_rate_mult = match req.intent {
            DiscourseIntent::ProvisionalHypothesis | DiscourseIntent::UncertainNameless => 0.90,
            DiscourseIntent::CuriosityQuestion => 1.04,
            DiscourseIntent::RelationalAssertion | DiscourseIntent::GroundedQaAnswer => 1.00,
            _ => 0.98,
        };
        let speaking_rate_scale = (affect_rate_mult * intent_rate_mult).clamp(0.65, 1.45);

        // 3. Plane-3 AcousticDetailBank timbre conditioning.
        let plane3_centroid = req
            .detail_anchor
            .as_ref()
            .map(extract_plane3_timbre_centroid)
            .unwrap_or(0.5);
        let formant_shift_ratio =
            (self.config.formant_scale * (0.84 + 0.34 * plane3_centroid)).clamp(0.75, 1.28);
        let plane3_f0_mult = 0.92 + 0.16 * plane3_centroid;

        let base_f0 = (self.config.base_f0_hz * affect_f0_mult * plane3_f0_mult).clamp(75.0, 320.0);
        let sr = VOICE_SAMPLE_RATE as f32;
        let base_dur_s = (self.config.base_phoneme_secs / speaking_rate_scale).clamp(0.032, 0.140);

        // Precompute per-phoneme sample lengths so total utterance duration is known for F0 contour.
        let seg_lens: Vec<usize> = phonemes
            .iter()
            .map(|p| ((p.rel_dur * base_dur_s * sr).round() as usize).max(64))
            .collect();
        let total_samples: usize = seg_lens.iter().sum();
        if total_samples == 0 {
            return SynthesizedSpeech::silent();
        }
        // Normalize intonation contour over active speech span so trailing punctuation pauses
        // do not clip the phrase-final interrogative rise or declarative fall.
        let mut spoken_end = 0usize;
        let mut running = 0usize;
        for (&ph, &len) in phonemes.iter().zip(seg_lens.iter()) {
            running += len;
            if !ph.is_pause {
                spoken_end = running;
            }
        }
        let contour_span = spoken_end.max(1);

        let mut pcm = Vec::with_capacity(total_samples);
        let mut r1 = Resonator::default();
        let mut r2 = Resonator::default();
        let mut r3 = Resonator::default();
        let mut glottal_phase = 0.0f32;
        let mut noise_state: u64 = 0x5EED_4545_A0D1_0001u64;
        let mut global_idx = 0usize;
        let mut f0_sum = 0.0f64;
        let mut f0_count = 0usize;
        let mut terminal_f0_sum = 0.0f64;
        let mut terminal_f0_count = 0usize;
        let terminal_start = (contour_span * 4) / 5;

        for (seg_idx, (&ph, &seg_len)) in phonemes.iter().zip(seg_lens.iter()).enumerate() {
            let next_ph = phonemes
                .get(seg_idx + 1)
                .copied()
                .filter(|np| !np.is_pause)
                .unwrap_or(ph);
            let trans_len = (seg_len / 4).max(1);
            let env_edge = (seg_len / 6).max(1);

            for local in 0..seg_len {
                let u_global = (global_idx as f32 / contour_span as f32).clamp(0.0, 1.0);

                // Intonation contour conditioned on Broca DiscourseIntent.
                let contour = if is_question {
                    // Slight mid-phrase dip followed by unmistakable interrogative terminal rise (+36% peak).
                    if u_global < 0.65 {
                        0.96 + 0.04 * (PI * u_global / 0.65).sin()
                    } else {
                        let tail = (u_global - 0.65) / 0.35;
                        0.98 + 0.38 * tail * tail
                    }
                } else {
                    // Declarative arc with natural phrase-final declination (-14%).
                    1.05 + 0.05 * (PI * u_global).sin() - 0.18 * u_global
                };
                // Subtle micro-tremor under high overload pain.
                let vibrato = if req.affect.overload_pain > 0.25 {
                    1.0 + 0.025 * (2.0 * PI * 6.5 * (global_idx as f32 / sr)).sin()
                } else {
                    1.0
                };
                let f0 = (base_f0 * contour * vibrato).clamp(65.0, 380.0);

                if !ph.is_pause {
                    f0_sum += f0 as f64;
                    f0_count += 1;
                    if global_idx >= terminal_start {
                        terminal_f0_sum += f0 as f64;
                        terminal_f0_count += 1;
                    }
                }

                // Diphone coarticulation glide over last 25% of each non-pause phoneme.
                let blend = if !ph.is_pause && local >= seg_len - trans_len {
                    (local - (seg_len - trans_len)) as f32 / (trans_len as f32)
                } else {
                    0.0
                };
                let f1 = (ph.f1 + (next_ph.f1 - ph.f1) * blend) * formant_shift_ratio;
                let f2 = (ph.f2 + (next_ph.f2 - ph.f2) * blend) * formant_shift_ratio;
                let f3 = (ph.f3 + (next_ph.f3 - ph.f3) * blend) * formant_shift_ratio;

                // Rosenberg-like asymmetric glottal pulse source.
                glottal_phase += f0 / sr;
                if glottal_phase >= 1.0 {
                    glottal_phase -= 1.0;
                }
                let glottal = if glottal_phase < 0.40 {
                    let t = glottal_phase / 0.40;
                    0.5 * (1.0 - (PI * t).cos())
                } else if glottal_phase < 0.56 {
                    let t = (glottal_phase - 0.40) / 0.16;
                    (0.5 * PI * t).cos()
                } else {
                    0.0
                } - 0.28;

                // Deterministic xorshift white noise for fricatives/plosives.
                noise_state ^= noise_state >> 12;
                noise_state ^= noise_state << 25;
                noise_state ^= noise_state >> 27;
                let rnd = ((noise_state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32)
                    * (1.0 / ((1u64 << 24) as f32))
                    * 2.0
                    - 1.0;

                // Smooth raised-cosine phoneme amplitude envelope.
                let env = if ph.is_pause {
                    0.0
                } else if local < env_edge {
                    0.5 * (1.0 - (PI * local as f32 / env_edge as f32).cos())
                } else if local >= seg_len - env_edge {
                    let tail = (seg_len - 1 - local) as f32 / env_edge as f32;
                    0.5 * (1.0 - (PI * tail).cos())
                } else {
                    1.0
                };

                let exc = (ph.voiced_gain * glottal + ph.noise_gain * rnd) * env;
                let y1 = r1.step(exc, f1, ph.b1, sr);
                let y2 = r2.step(exc, f2, ph.b2, sr);
                let y3 = r3.step(exc, f3, ph.b3, sr);
                let raw = (0.58 * y1 + 0.30 * y2 + 0.12 * y3)
                    * self.config.energy
                    * affect_energy_mult
                    * 2.8;

                let ceiling = self.config.max_peak.clamp(0.10, 0.98);
                let sample = if raw.is_finite() {
                    ceiling * (raw / ceiling).tanh()
                } else {
                    0.0
                };
                pcm.push(sample);
                global_idx += 1;
            }
        }

        // Normalize gently if peak is very quiet while strictly enforcing peak_abs <= 0.98.
        let mut peak_abs = 0.0f32;
        for &s in &pcm {
            let a = s.abs();
            if a.is_finite() && a > peak_abs {
                peak_abs = a;
            }
        }
        let target_ceiling = self.config.max_peak.clamp(0.10, 0.98);
        if peak_abs > 1e-4 {
            let desired_peak = (target_ceiling * 0.85 * affect_energy_mult).clamp(0.25, target_ceiling);
            let gain = (desired_peak / peak_abs).min(6.0);
            if (gain - 1.0).abs() > 0.02 {
                peak_abs = 0.0;
                for s in &mut pcm {
                    let v = (*s * gain).clamp(-target_ceiling, target_ceiling);
                    *s = if v.is_finite() { v } else { 0.0 };
                    let a = s.abs();
                    if a > peak_abs {
                        peak_abs = a;
                    }
                }
            }
        }

        let mean_f0_hz = if f0_count > 0 {
            (f0_sum / f0_count as f64) as f32
        } else {
            base_f0
        };
        let terminal_f0_hz = if terminal_f0_count > 0 {
            (terminal_f0_sum / terminal_f0_count as f64) as f32
        } else {
            mean_f0_hz
        };

        SynthesizedSpeech {
            sample_rate: VOICE_SAMPLE_RATE,
            duration_secs: pcm.len() as f32 / sr,
            pcm_f32: pcm,
            mean_f0_hz,
            terminal_f0_hz,
            speaking_rate_scale,
            peak_abs,
            formant_shift_ratio,
            phoneme_count: phonemes.iter().filter(|p| !p.is_pause).count(),
        }
    }
}

/// Routed downstream spoken audio decoder for [`DecoderChannelKind::AudioSpeech`] (`M45`).
///
/// Enforces zero audio leaks during `Idle` / `ConsolidateSleep` / dormant ticks, conditions
/// synthesis on live [`AffectSnapshot`], Broca [`DiscourseIntent`], and Plane-3
/// [`AcousticDetailBank`], and optionally emits `.wav` files / non-blocking `pw-play`.
pub struct AudioSpeechDecoder {
    decoder_id: DecoderId,
    synth: FormantVoiceSynthesizer,
    neural: Option<crate::neural_voice::NeuralVoiceSynthesizer>,
    history: VecDeque<SynthesizedSpeech>,
    max_history: usize,
    emitted_count: u64,
    inhibited_idle_count: u64,
    tx: Option<mpsc::Sender<SynthesizedSpeech>>,
    latest_vocoder_slot: Option<std::sync::Arc<std::sync::Mutex<Option<neuroaxis_core::TalkerOutput>>>>,
}

/// Maps a [`ThoughtState`] and optional parsed [`DialogueAct`] (`M97`/`M98`) to the spoken
/// [`DiscourseIntent`] consumed by `M87`/`M88` neural prosody synthesis.
pub fn discourse_intent_from_thought(
    thought: &neuroaxis_core::ThoughtState,
    act: Option<crate::discourse::DialogueAct>,
) -> DiscourseIntent {
    if thought
        .telemetry
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
        || matches!(act, Some(crate::discourse::DialogueAct::Clarify))
    {
        return DiscourseIntent::CuriosityQuestion;
    }
    if thought.telemetry.actions.iter().any(|a| {
        matches!(
            a,
            CognitiveAction::LearnRelation { .. } | CognitiveAction::ReviseBelief { .. }
        )
    }) || matches!(
        act,
        Some(
            crate::discourse::DialogueAct::Teach
                | crate::discourse::DialogueAct::FactualCorrect
                | crate::discourse::DialogueAct::LexicalCorrect
                | crate::discourse::DialogueAct::Assert
        )
    ) {
        return DiscourseIntent::RelationalAssertion;
    }
    DiscourseIntent::GroundedQaAnswer
}

impl AudioSpeechDecoder {
    pub fn new(config: VoiceProsodyConfig) -> Self {
        Self {
            decoder_id: DecoderChannelKind::AudioSpeech.default_decoder_id(),
            synth: FormantVoiceSynthesizer::new(config),
            neural: None,
            history: VecDeque::with_capacity(16),
            max_history: 16,
            emitted_count: 0,
            inhibited_idle_count: 0,
            tx: None,
            latest_vocoder_slot: None,
        }
    }

    /// Attaches the shared M99 `TextVocoder` output slot so voice synthesis speaks the rendered
    /// Retrieve-and-Inpaint Broca reply instead of the legacy summary when available (`M100`).
    pub fn with_vocoder_slot(
        mut self,
        slot: std::sync::Arc<std::sync::Mutex<Option<neuroaxis_core::TalkerOutput>>>,
    ) -> Self {
        self.latest_vocoder_slot = Some(slot);
        self
    }

    /// Returns the active voice backend label (`speaker_m88`, `expressive_m87`, `neural_m64`, or `klatt`).
    pub fn voice_backend_label(&self) -> &'static str {
        self.neural.as_ref().map_or(
            "klatt",
            crate::neural_voice::NeuralVoiceSynthesizer::active_backend_label,
        )
    }

    /// Loads the best available neural Flow-Matching (`Matcha-TTS OT-CFM + Vocos`) voice synthesizer
    /// (`M88` speaker-conditioned → `M87` expressive → `M64` base), seamlessly falling back to
    /// zero-VRAM Klatt `M45` if checkpoints are absent.
    pub fn with_neural_checkpoints(mut self, ckpt_dir: &Path, device: burn::prelude::Device) -> Self {
        let loaded = crate::neural_voice::NeuralVoiceSynthesizer::load_speaker_or_fallback(
            self.synth.config().clone(),
            ckpt_dir,
            device,
        );
        if loaded.is_neural_loaded() {
            self.neural = Some(loaded);
        }
        self
    }

    pub fn is_neural_active(&self) -> bool {
        self.neural.as_ref().is_some_and(|n| n.is_neural_loaded())
    }

    pub fn with_sender(mut self, tx: mpsc::Sender<SynthesizedSpeech>) -> Self {
        self.tx = Some(tx);
        self
    }

    pub fn emitted_count(&self) -> u64 {
        self.emitted_count
    }

    pub fn inhibited_idle_count(&self) -> u64 {
        self.inhibited_idle_count
    }

    pub fn last_speech(&self) -> Option<&SynthesizedSpeech> {
        self.history.back()
    }

    pub fn history(&self) -> &VecDeque<SynthesizedSpeech> {
        &self.history
    }

    fn extract_spoken_utterance_and_intent(
        packet: &RoutedOutputPacket,
    ) -> Option<(String, DiscourseIntent)> {
        // Never emit speech on Idle or pure sleep consolidation epochs.
        if packet.thought.is_idle {
            return None;
        }
        let has_sleep = packet.thought.telemetry.actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
            )
        });
        if has_sleep {
            return None;
        }

        for action in &packet.thought.telemetry.actions {
            if let CognitiveAction::AskQuestion { question, .. } = action {
                if !question.trim().is_empty() {
                    return Some((question.clone(), DiscourseIntent::CuriosityQuestion));
                }
            }
        }
        for action in &packet.thought.telemetry.actions {
            if let CognitiveAction::EmitConceptualResponse { summary, .. } = action {
                if !summary.trim().is_empty() {
                    let intent = if packet.thought.telemetry.actions.iter().any(|a| {
                        matches!(
                            a,
                            CognitiveAction::LearnRelation { .. }
                                | CognitiveAction::ReviseBelief { .. }
                        )
                    }) {
                        DiscourseIntent::RelationalAssertion
                    } else {
                        DiscourseIntent::GroundedQaAnswer
                    };
                    return Some((summary.clone(), intent));
                }
            }
        }
        None
    }
}

impl Default for AudioSpeechDecoder {
    fn default() -> Self {
        Self::new(VoiceProsodyConfig::default())
    }
}

impl RoutedDecoder for AudioSpeechDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::AudioSpeech
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        if packet.thought.is_idle
            || packet.thought.telemetry.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::ConsolidateSleep { .. }
                        | CognitiveAction::ConsolidateNeuralWeights { .. }
                        | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                )
            })
        {
            self.inhibited_idle_count = self.inhibited_idle_count.saturating_add(1);
            return;
        }
        let recent_act = engine
            .discourse_memory()
            .recent_turns()
            .back()
            .map(|t| t.parsed_act);
        let vocoder_reply = self.latest_vocoder_slot.as_ref().and_then(|slot| {
            slot.lock().ok().and_then(|g| {
                g.as_ref()
                    .filter(|v| v.epoch == packet.epoch && !v.text.trim().is_empty())
                    .map(|v| v.text.clone())
            })
        });
        let Some((text, intent)) = vocoder_reply
            .map(|txt| (txt, discourse_intent_from_thought(&packet.thought, recent_act)))
            .or_else(|| Self::extract_spoken_utterance_and_intent(packet))
        else {
            self.inhibited_idle_count = self.inhibited_idle_count.saturating_add(1);
            return;
        };

        let detail_anchor = engine
            .acoustic_detail_bank()
            .retrieve(&packet.workspace_summary, 1)
            .into_iter()
            .next()
            .map(|(_, entry)| entry.clone());

        let target_speaker_id = detail_anchor.as_ref().and_then(|d| d.concept_id);
        let req = VoiceSynthesisRequest {
            text,
            lang: engine.preferred_lang().clone(),
            intent,
            affect: packet.thought.telemetry.affect,
            detail_anchor,
        };
        let speech = if matches!(req.intent, DiscourseIntent::ConsentedImitation) {
            let synth_ref = self.neural.as_ref();
            let tom = engine.memory().epistemic_state();
            let outcome = if let Some(neural) = synth_ref {
                neural.synthesize_with_consent_policy(&req, target_speaker_id, tom)
            } else {
                crate::neural_voice::NeuralVoiceSynthesizer::klatt_only(self.synth.config().clone())
                    .synthesize_with_consent_policy(&req, target_speaker_id, tom)
            };
            match outcome {
                Ok(out) => out.speech,
                Err(_) => {
                    self.inhibited_idle_count = self.inhibited_idle_count.saturating_add(1);
                    return;
                }
            }
        } else if let Some(ref neural) = self.neural {
            neural.synthesize(&req)
        } else {
            self.synth.synthesize(&req)
        };
        if speech.pcm_f32.is_empty() {
            self.inhibited_idle_count = self.inhibited_idle_count.saturating_add(1);
            return;
        }

        if let Some(ref dir) = self.synth.config().output_wav_dir {
            let wav_path = dir.join(format!("neuroaxis_speech_e{}.wav", packet.epoch));
            if speech.write_wav(&wav_path).is_ok() && self.synth.config().enable_pw_play {
                let _ = play_wav_nonblocking(&wav_path);
            }
        }
        if let Some(ref tx) = self.tx {
            let _ = tx.send(speech.clone());
        }
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(speech);
        self.emitted_count = self.emitted_count.saturating_add(1);
    }

    fn on_dormant(&mut self, _epoch: u64) {
        self.inhibited_idle_count = self.inhibited_idle_count.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use neuroaxis_core::{
        DEFAULT_CONCEPT_DIM, EpochTelemetry, PolicyActionKind, RuntimeMemoryStats, ThoughtState,
        cosine_similarity, deterministic_unit_vec,
    };
    use neuroaxis_memory::seed_english_lexicon;

    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::output_pipeline::{DecoderRegistry, OutputSubscriber};
    use crate::perceptual::{AudioBuffer, AudioSpectrogramPipeline, read_wav_audio};

    #[test]
    fn voice_synth_emits_finite_non_clipped_16khz_pcm_and_roundtrips_wav() {
        let synth = FormantVoiceSynthesizer::default();
        for (lang_code, phrase) in [
            ("en", "The traveler walked toward the forest."),
            ("pt", "A floresta depende de água e sol."),
            ("de", "Der Hund läuft über die Brücke."),
        ] {
            let req = VoiceSynthesisRequest {
                text: phrase.to_string(),
                lang: LanguageTag::new(lang_code),
                intent: DiscourseIntent::GroundedQaAnswer,
                affect: AffectSnapshot::default(),
                detail_anchor: None,
            };
            let speech = synth.synthesize(&req);
            assert_eq!(speech.sample_rate, VOICE_SAMPLE_RATE);
            assert!(speech.pcm_f32.len() > 2_000, "expected non-empty speech for {lang_code}");
            assert!(speech.pcm_f32.iter().all(|s| s.is_finite()));
            assert!(
                speech.peak_abs > 0.10 && speech.peak_abs <= 0.98,
                "expected 0.10 < peak <= 0.98, got {}",
                speech.peak_abs
            );

            let path = std::env::temp_dir().join(format!(
                "neuroaxis_m45_test_{lang_code}_{}.wav",
                std::process::id()
            ));
            speech.write_wav(&path).expect("write wav");
            let loaded = read_wav_audio(&path).expect("read wav");
            let _ = std::fs::remove_file(&path);
            assert_eq!(loaded.sample_rate, VOICE_SAMPLE_RATE);
            assert_eq!(loaded.to_mono().len(), speech.pcm_f32.len());
        }
    }

    #[test]
    fn voice_synth_modulates_pitch_and_tempo_across_affect_and_discourse_intent() {
        let synth = FormantVoiceSynthesizer::default();
        let text = "Water flows through the quiet valley".to_string();

        let calm = synth.synthesize(&VoiceSynthesisRequest {
            text: text.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let joyful = synth.synthesize(&VoiceSynthesisRequest {
            text: text.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot {
                valence: 0.9,
                joy: 0.95,
                pain: 0.0,
                overload_pain: 0.0,
                ..AffectSnapshot::default()
            },
            detail_anchor: None,
        });
        let painful = synth.synthesize(&VoiceSynthesisRequest {
            text: text.clone(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot {
                valence: -0.9,
                joy: 0.0,
                pain: 0.85,
                overload_pain: 0.45,
                ..AffectSnapshot::default()
            },
            detail_anchor: None,
        });

        assert!(
            joyful.mean_f0_hz > calm.mean_f0_hz + 10.0,
            "joyful F0 ({:.1}) must exceed calm ({:.1})",
            joyful.mean_f0_hz,
            calm.mean_f0_hz
        );
        assert!(
            painful.mean_f0_hz + 10.0 < calm.mean_f0_hz,
            "painful F0 ({:.1}) must sit below calm ({:.1})",
            painful.mean_f0_hz,
            calm.mean_f0_hz
        );
        assert!(
            joyful.speaking_rate_scale > calm.speaking_rate_scale
                && calm.speaking_rate_scale > painful.speaking_rate_scale,
            "expected rate joyful ({:.2}) > calm ({:.2}) > painful ({:.2})",
            joyful.speaking_rate_scale,
            calm.speaking_rate_scale,
            painful.speaking_rate_scale
        );

        let question = synth.synthesize(&VoiceSynthesisRequest {
            text: "Where is the forest?".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::CuriosityQuestion,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let answer = synth.synthesize(&VoiceSynthesisRequest {
            text: "The forest is near the river.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        assert!(
            question.terminal_f0_hz > question.mean_f0_hz * 1.12,
            "question must have rising terminal F0 ({:.1} vs mean {:.1})",
            question.terminal_f0_hz,
            question.mean_f0_hz
        );
        assert!(
            answer.terminal_f0_hz < answer.mean_f0_hz * 0.96,
            "answer must have falling terminal F0 ({:.1} vs mean {:.1})",
            answer.terminal_f0_hz,
            answer.mean_f0_hz
        );
    }

    #[test]
    fn voice_synth_conditions_timbre_on_plane3_acoustic_detail_anchor() {
        let synth = FormantVoiceSynthesizer::default();
        // Low-frequency dominant 24x16 log-mel patch vs high-frequency dominant 24x16 log-mel patch.
        let mut low_mel = vec![-6.0f32; 24 * 16];
        let mut high_mel = vec![-6.0f32; 24 * 16];
        for f in 0..24 {
            low_mel[f * 16 + 1] = 2.0;
            low_mel[f * 16 + 2] = 1.5;
            high_mel[f * 16 + 13] = 2.0;
            high_mel[f * 16 + 14] = 1.8;
        }
        let make_entry = |mel: Vec<f32>| AcousticDetailEntry {
            semantic_key: deterministic_unit_vec(45, 64),
            concept_id: None,
            sample_rate: VOICE_SAMPLE_RATE,
            is_stereo: false,
            azimuth_est: 0.0,
            fine_log_mel: mel,
            pcm_snippet: Vec::new(),
            speaker_embedding: None,
            epoch: 1,
        };

        let low_sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "a e i o u hello world".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: Some(make_entry(low_mel)),
        });
        let high_sp = synth.synthesize(&VoiceSynthesisRequest {
            text: "a e i o u hello world".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: Some(make_entry(high_mel)),
        });

        assert!(
            high_sp.formant_shift_ratio > low_sp.formant_shift_ratio + 0.15,
            "expected bright anchor formant shift ({:.3}) > dark anchor ({:.3})",
            high_sp.formant_shift_ratio,
            low_sp.formant_shift_ratio
        );
        assert!(
            high_sp.spectral_centroid_hz() > low_sp.spectral_centroid_hz() + 80.0,
            "expected bright centroid ({:.1} Hz) > dark centroid ({:.1} Hz)",
            high_sp.spectral_centroid_hz(),
            low_sp.spectral_centroid_hz()
        );
    }

    #[test]
    fn audio_speech_decoder_has_zero_idle_sleep_leaks_and_emits_when_routed() {
        let dev = Device::flex();
        let dim = 32;
        let ws_cfg = WorkspaceConfig {
            num_slots: 8,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let ws = WorkspaceModel::new(&ws_cfg, &dev);
        let engine = CognitiveEngine::new(ws, seed_english_lexicon(dim), ws_cfg, dev);

        let (tx, rx) = mpsc::channel();
        let decoder = AudioSpeechDecoder::default().with_sender(tx);
        let mut reg = DecoderRegistry::new(None);
        reg.register(Box::new(decoder));

        let make_thought = |epoch: u64, is_idle: bool, actions: Vec<CognitiveAction>, gates: Vec<(DecoderChannelKind, f32)>| {
            ThoughtState {
                epoch,
                elapsed_ms: epoch * 10,
                step_latency_ms: 1.0,
                preferred_lang: LanguageTag::en(),
                is_idle,
                idle_streak: if is_idle { 5 } else { 0 },
                sleep_cycles: 0,
                context_state: vec![0.0; dim],
                memory_stats: RuntimeMemoryStats::default(),
                telemetry: EpochTelemetry {
                    epoch,
                    input_summary: if is_idle { "Idle".to_string() } else { "Utterance".to_string() },
                    active_concepts: Vec::new(),
                    recalled_associations: Vec::new(),
                    workspace_energy: 0.1,
                    slot_energies: vec![0.1; 8],
                    prediction_surprise: 0.1,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (PolicyActionKind::InternalRuminate, if is_idle { 0.90 } else { 0.10 }),
                        (PolicyActionKind::FocusAssociation, 0.05),
                        (PolicyActionKind::StoreEpisode, 0.05),
                        (PolicyActionKind::EmitConceptualResponse, if is_idle { 0.0 } else { 0.80 }),
                    ],
                    free_energy: -0.5,
                    epistemic_dispersion: 0.05,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.1,
                    subjective_time_density: 0.1,
                    timestamp_unix_secs: 1,
                    router_gates: gates,
                    is_inner_voice: false,
                    is_imagination: false,
                    affect: AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: None,
                    contrast_correction: None,
                    actions,
                },
            }
        };

        // 1. Idle tick (even if AudioSpeech gate is artificially high!) -> ZERO audio emitted.
        let t_idle = make_thought(
            1,
            true,
            vec![CognitiveAction::InternalRuminate],
            vec![(DecoderChannelKind::AudioSpeech, 0.95)],
        );
        reg.on_epoch(&t_idle, &engine);
        assert!(rx.try_recv().is_err(), "idle tick must emit zero audio");

        // 2. Sleep consolidation tick -> ZERO audio emitted.
        let t_sleep = make_thought(
            2,
            false,
            vec![CognitiveAction::ConsolidateSleep {
                replayed_episodes: 4,
                synapses_strengthened: 2,
                synapses_pruned: 1,
                mean_degree: 2.0,
            }],
            vec![(DecoderChannelKind::AudioSpeech, 0.95)],
        );
        reg.on_epoch(&t_sleep, &engine);
        assert!(rx.try_recv().is_err(), "sleep tick must emit zero audio");

        // 3. Active conceptual response routed to AudioSpeech -> emits clean PCM.
        let t_active = make_thought(
            3,
            false,
            vec![CognitiveAction::EmitConceptualResponse {
                active_concepts: Vec::new(),
                summary: "The forest is alive.".to_string(),
            }],
            vec![(DecoderChannelKind::AudioSpeech, 0.88)],
        );
        reg.on_epoch(&t_active, &engine);
        let emitted = rx.try_recv().expect("expected audio emission on active routed tick");
        assert!(!emitted.pcm_f32.is_empty());
        assert!(emitted.peak_abs <= 0.98);
    }

    #[test]
    fn voice_to_ear_roundtrips_cleanly_through_audio_spectrogram_pipeline() {
        let synth = FormantVoiceSynthesizer::default();
        let p1 = synth.synthesize(&VoiceSynthesisRequest {
            text: "shhh silent snow falls softly".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        });
        let p2 = synth.synthesize(&VoiceSynthesisRequest {
            text: "boom drum roar loud thunder".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::CuriosityQuestion,
            affect: AffectSnapshot {
                joy: 0.9,
                valence: 0.8,
                ..AffectSnapshot::default()
            },
            detail_anchor: None,
        });

        let ear = AudioSpectrogramPipeline::default();
        let buf1 = AudioBuffer::mono(p1.pcm_f32.clone(), p1.sample_rate);
        let buf2 = AudioBuffer::mono(p2.pcm_f32.clone(), p2.sample_rate);
        let out1 = ear
            .encode_3plane(&buf1, None, 1, DEFAULT_CONCEPT_DIM)
            .expect("encode p1");
        let out2 = ear
            .encode_3plane(&buf2, None, 2, DEFAULT_CONCEPT_DIM)
            .expect("encode p2");

        assert_eq!(out1.semantic_frame.embedding.len(), DEFAULT_CONCEPT_DIM);
        assert!(out1.semantic_frame.embedding.iter().all(|v| v.is_finite()));
        assert!(!out1.spatial_cue.is_stereo);
        let cos = cosine_similarity(&out1.semantic_frame.embedding, &out2.semantic_frame.embedding);
        assert!(cos.is_finite() && cos < 0.995, "distinct phrases should separate, cos={cos:.4}");
    }
}

#[cfg(test)]
mod m88_daemon_wiring_tests {
    use super::*;
    use neuroaxis_core::ConceptId;

    #[test]
    fn audio_speech_decoder_blocks_consented_imitation_without_tom_consent() {
        let dec = AudioSpeechDecoder::new(VoiceProsodyConfig::default());
        let tom = neuroaxis_memory::EpistemicWorldState::default();
        let spk = ConceptId(88_888);
        let req = VoiceSynthesisRequest {
            text: "Should be blocked.".to_string(),
            lang: LanguageTag::en(),
            intent: DiscourseIntent::ConsentedImitation,
            affect: AffectSnapshot::default(),
            detail_anchor: None,
        };
        let synth = crate::neural_voice::NeuralVoiceSynthesizer::klatt_only(
            dec.synth.config().clone(),
        );
        let err = synth.synthesize_with_consent_policy(&req, Some(spk), &tom);
        assert!(err.is_err());
        assert_eq!(dec.emitted_count(), 0);
    }

    #[test]
    fn m100_audio_speech_decoder_speaks_vocoder_slot_and_respects_consent() {
        let device = burn::prelude::Device::flex();
        let cfg = crate::model::WorkspaceConfig::compact(16);
        let mem = neuroaxis_memory::AssociativeMemory::new(16);
        let model = crate::model::WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);
        let tel = engine
            .step(neuroaxis_core::SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "Basalt is a volcanic rock.".to_string(),
            })
            .expect("step");
        let epoch = tel.epoch;
        let slot = std::sync::Arc::new(std::sync::Mutex::new(Some(neuroaxis_core::TalkerOutput {
            epoch,
            language: LanguageTag::en(),
            text: "Basalt is a volcanic rock.".to_string(),
            source: neuroaxis_core::TalkerSource::NativeVocoder,
            latency_ms: 1.2,
            fallback_reason: None,
        })));
        let mut dec = AudioSpeechDecoder::new(VoiceProsodyConfig::default())
            .with_vocoder_slot(std::sync::Arc::clone(&slot));
        assert_eq!(dec.voice_backend_label(), "klatt");

        let active_pkt = RoutedOutputPacket {
            epoch,
            decoder_id: dec.decoder_id().clone(),
            channel: neuroaxis_core::DecoderChannelKind::AudioSpeech,
            gate_prob: 0.9,
            workspace_summary: engine.workspace_summary().to_vec(),
            context_state: engine.context_state().to_vec(),
            active_concepts: tel.active_concepts.clone(),
            recalled_associations: tel.recalled_associations.clone(),
            thought: neuroaxis_core::ThoughtState {
                epoch,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: LanguageTag::en(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: tel,
                context_state: engine.context_state().to_vec(),
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            },
        };
        dec.on_routed(&active_pkt, &engine);
        assert_eq!(dec.emitted_count(), 1);
        assert!(dec
            .last_speech()
            .expect("speech emitted")
            .pcm_f32
            .iter()
            .all(|s| s.is_finite()));

        // Idle epoch stays strictly silent even if the vocoder slot is stale/populated.
        let mut idle_pkt = active_pkt.clone();
        idle_pkt.thought.is_idle = true;
        dec.on_routed(&idle_pkt, &engine);
        assert_eq!(dec.emitted_count(), 1);
        assert_eq!(dec.inhibited_idle_count(), 1);
    }
}
