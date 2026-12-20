//! Plane-3 speaker identity memory (`M79`, `AUDIO-1`).
//!
//! Stores detached `192d` L2-normalized speaker prototypes outside the `512d` semantic hub,
//! with:
//! - Adaptive Symmetric Score Normalization (`AS-norm`, `R-228`) over an impostor cohort
//!   when available (falling back cleanly to raw cosine similarity when `< 8` cohort items).
//! - Incremental EMA centroid clustering with open-set minting of **nameless** `ConceptId`s
//!   (never hardcoded `"Speaker_Unknown_N"` strings) (`R-227`).
//! - Minimum voiced-duration gating (`R-229`) before minting or updating prototypes to avoid
//!   sub-second short-utterance variance corrupting speaker memory.
//! - Self-voice efference-copy prototype + active-playback gating (`R-230`) so TTS playback
//!   does not get mistaken for an external speaker while preserving barge-in sensitivity.

use neuroaxis_core::{ConceptId, cosine_similarity, l2_normalize};
use serde::{Deserialize, Serialize};

/// Detached Plane-3 speaker embedding dimension (outside the `512d` semantic hub).
pub const SPEAKER_EMBED_DIM: usize = 192;

/// Minimum cohort size required to enable `AS-norm` (`R-228`) instead of raw cosine.
pub const MIN_AS_NORM_COHORT: usize = 8;

/// Maximum number of impostor cohort embeddings retained in `SpeakerMemory`.
pub const MAX_COHORT_SIZE: usize = 256;

/// Heard acoustic prosody observation attributed to a speaker (`M80`, `AUDIO-2`).
///
/// Strictly **ToM / episodic only** — never routed into `AffectModule` (invariant 4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ProsodyObservation {
    pub f0_mean_st: f32,
    pub f0_iqr_st: f32,
    pub rms_db: f32,
    pub speech_rate_hz: f32,
    pub spectral_alpha_ratio: f32,
    pub voiced_ratio: f32,
    /// Calibrated arousal estimate in `[-1.0, 1.0]` (`R-233`).
    pub arousal: f32,
    /// Low-confidence acoustic valence proxy in `[-0.45, 0.45]` (`R-234`, `R-235`).
    pub valence_proxy: f32,
    /// Epistemic confidence cap on DSP-only valence (`<= 0.35`, `R-235`).
    pub valence_confidence: f32,
}

/// Per-speaker Welford running mean/variance baseline over `[f0_mean_st, f0_iqr_st, rms_db, speech_rate_hz]`
/// used to strip anatomical pitch/loudness differences before arousal estimation (`M80`, `R-233`).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SpeakerProsodyBaseline {
    pub count: u32,
    #[serde(default)]
    pub mean: [f32; 4],
    #[serde(default)]
    pub m2: [f32; 4],
}

impl SpeakerProsodyBaseline {
    /// Updates running Welford statistics with a single voiced observation.
    pub fn update(&mut self, obs: [f32; 4]) {
        if obs.iter().any(|v| !v.is_finite()) {
            return;
        }
        self.count = self.count.saturating_add(1);
        let n = self.count as f32;
        for i in 0..4 {
            let delta = obs[i] - self.mean[i];
            self.mean[i] += delta / n;
            let delta2 = obs[i] - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    /// Returns z-scores relative to this speaker's baseline when `count >= 2`,
    /// otherwise relative to a neutral population prior.
    pub fn z_scores(&self, obs: [f32; 4]) -> [f32; 4] {
        const POP_MEAN: [f32; 4] = [6.0, 2.5, -20.0, 4.0];
        const POP_STD: [f32; 4] = [5.0, 2.0, 6.0, 1.5];
        const MIN_STD: [f32; 4] = [1.5, 1.0, 2.5, 0.6];

        let mut z = [0.0f32; 4];
        if self.count >= 2 {
            let denom = (self.count - 1).max(1) as f32;
            for i in 0..4 {
                let sd = (self.m2[i] / denom).sqrt().max(MIN_STD[i]);
                z[i] = ((obs[i] - self.mean[i]) / sd).clamp(-4.0, 4.0);
            }
        } else {
            for i in 0..4 {
                z[i] = ((obs[i] - POP_MEAN[i]) / POP_STD[i]).clamp(-4.0, 4.0);
            }
        }
        z
    }

    /// Merges two Welford accumulators (Chan's parallel formula) during sleep unification.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let na = self.count as f32;
        let nb = other.count as f32;
        let total = na + nb;
        for i in 0..4 {
            let delta = other.mean[i] - self.mean[i];
            self.mean[i] = (self.mean[i] * na + other.mean[i] * nb) / total;
            self.m2[i] = self.m2[i] + other.m2[i] + delta * delta * (na * nb / total);
        }
        self.count = self.count.saturating_add(other.count);
    }
}

/// Persistent prototype for a single speaker (nameless until grounded via sleep/lexicon).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerPrototype {
    pub concept_id: ConceptId,
    pub embedding: Vec<f32>,
    pub utterance_count: u32,
    pub cumulative_voiced_secs: f32,
    pub last_seen_epoch: u64,
    #[serde(default)]
    pub is_self_voice: bool,
    #[serde(default)]
    pub prosody_baseline: SpeakerProsodyBaseline,
}

/// Configuration for [`SpeakerMemory`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerMemoryConfig {
    #[serde(default = "default_embed_dim")]
    pub embed_dim: usize,
    /// Acceptance threshold in the active score space (`AS-norm` if cohort >= 8, else cosine).
    #[serde(default = "default_match_threshold")]
    pub match_threshold: f32,
    /// Number of top-scoring impostor cohort utterances used for `AS-norm` (`R-228`).
    #[serde(default = "default_as_norm_top_k")]
    pub as_norm_top_k: usize,
    /// EMA blend factor when updating an existing prototype centroid (`R-227`).
    #[serde(default = "default_ema_alpha")]
    pub ema_alpha: f32,
    /// Minimum voiced duration (seconds) required to mint a new speaker (`R-229`).
    #[serde(default = "default_min_voiced_secs_for_mint")]
    pub min_voiced_secs_for_mint: f32,
    /// Raw cosine similarity threshold for merging two non-self prototypes in sleep.
    #[serde(default = "default_sleep_merge_threshold")]
    pub sleep_merge_threshold: f32,
    /// Raw cosine similarity threshold for recognizing `neuroaxis`'s own voice (`R-230`).
    #[serde(default = "default_self_voice_threshold")]
    pub self_voice_threshold: f32,
    /// Margin subtracted from `self_voice_threshold` only while TTS playback is active (`R-230`).
    #[serde(default = "default_self_voice_barge_in_margin")]
    pub self_voice_barge_in_margin: f32,
}

fn default_embed_dim() -> usize {
    SPEAKER_EMBED_DIM
}
fn default_match_threshold() -> f32 {
    0.55
}
fn default_as_norm_top_k() -> usize {
    32
}
fn default_ema_alpha() -> f32 {
    0.15
}
fn default_min_voiced_secs_for_mint() -> f32 {
    0.60
}
fn default_sleep_merge_threshold() -> f32 {
    0.78
}
fn default_self_voice_threshold() -> f32 {
    0.68
}
fn default_self_voice_barge_in_margin() -> f32 {
    0.12
}

impl Default for SpeakerMemoryConfig {
    fn default() -> Self {
        Self {
            embed_dim: default_embed_dim(),
            match_threshold: default_match_threshold(),
            as_norm_top_k: default_as_norm_top_k(),
            ema_alpha: default_ema_alpha(),
            min_voiced_secs_for_mint: default_min_voiced_secs_for_mint(),
            sleep_merge_threshold: default_sleep_merge_threshold(),
            self_voice_threshold: default_self_voice_threshold(),
            self_voice_barge_in_margin: default_self_voice_barge_in_margin(),
        }
    }
}

/// Outcome of identifying or minting a speaker from a Plane-3 voice embedding.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeakerMatchResult {
    Matched {
        concept_id: ConceptId,
        score: f32,
        raw_cosine: f32,
    },
    Minted {
        concept_id: ConceptId,
        best_existing_score: f32,
    },
    AbstainedShortUtterance {
        voiced_secs: f32,
        best_candidate: Option<(ConceptId, f32)>,
    },
    SelfVoiceEcho {
        concept_id: ConceptId,
        score: f32,
        active_playback: bool,
    },
}

/// Detached Plane-3 speaker identity store (`serde`-default compatible with CBOR v4).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SpeakerMemory {
    #[serde(default)]
    pub config: SpeakerMemoryConfig,
    #[serde(default)]
    pub prototypes: Vec<SpeakerPrototype>,
    #[serde(default)]
    pub self_voice_id: Option<ConceptId>,
    #[serde(default)]
    pub cohort_embeddings: Vec<Vec<f32>>,
}

impl SpeakerMemory {
    /// Creates an empty [`SpeakerMemory`] with the given config.
    pub fn new(config: SpeakerMemoryConfig) -> Self {
        Self {
            config,
            prototypes: Vec::new(),
            self_voice_id: None,
            cohort_embeddings: Vec::new(),
        }
    }

    /// Returns `true` when there are no prototypes, no self-voice id, and no cohort embeddings.
    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
            && self.self_voice_id.is_none()
            && self.cohort_embeddings.is_empty()
    }

    /// Number of stored speaker prototypes (including self-voice if enrolled).
    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    /// Looks up a prototype by its `ConceptId`.
    pub fn get(&self, concept_id: ConceptId) -> Option<&SpeakerPrototype> {
        self.prototypes.iter().find(|p| p.concept_id == concept_id)
    }

    /// Replaces the impostor cohort used by `AS-norm` (`R-228`), capped at [`MAX_COHORT_SIZE`].
    pub fn set_cohort(&mut self, cohort: Vec<Vec<f32>>) {
        let mut norm = Vec::with_capacity(cohort.len().min(MAX_COHORT_SIZE));
        for v in cohort {
            if norm.len() >= MAX_COHORT_SIZE {
                break;
            }
            let u = l2_normalize(&v);
            if !u.is_empty() && u.iter().all(|x| x.is_finite()) {
                norm.push(u);
            }
        }
        self.cohort_embeddings = norm;
    }

    /// Returns whether `AS-norm` is currently active (`cohort.len() >= MIN_AS_NORM_COHORT`).
    pub fn as_norm_active(&self) -> bool {
        self.cohort_embeddings.len() >= MIN_AS_NORM_COHORT
    }

    fn cohort_top_k_mean_std(&self, emb: &[f32]) -> (f32, f32) {
        let k = self.config.as_norm_top_k.clamp(2, self.cohort_embeddings.len());
        let mut scores: Vec<f32> = self
            .cohort_embeddings
            .iter()
            .filter(|c| c.len() == emb.len())
            .map(|c| cosine_similarity(emb, c))
            .filter(|s| s.is_finite())
            .collect();
        if scores.len() < 2 {
            return (0.0, 1.0);
        }
        scores.sort_by(|a, b| b.total_cmp(a));
        let top = &scores[..k.min(scores.len())];
        let n = top.len() as f32;
        let mean = top.iter().sum::<f32>() / n;
        let var = top.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / n;
        (mean, var.sqrt().max(1e-3))
    }

    /// Scores a pair of unit-normalized embeddings.
    ///
    /// Returns `(active_score, raw_cosine)`, where `active_score` is Adaptive Symmetric
    /// Score Normalization (`AS-norm`, `R-228`) when `cohort_embeddings.len() >= 8`,
    /// otherwise `raw_cosine`.
    pub fn score_pair(&self, emb: &[f32], proto: &[f32]) -> (f32, f32) {
        if emb.is_empty() || emb.len() != proto.len() {
            return (0.0, 0.0);
        }
        let raw = cosine_similarity(emb, proto);
        if !raw.is_finite() {
            return (0.0, 0.0);
        }
        if !self.as_norm_active() {
            return (raw, raw);
        }
        let (mu_e, sd_e) = self.cohort_top_k_mean_std(emb);
        let (mu_p, sd_p) = self.cohort_top_k_mean_std(proto);
        let as_norm = 0.5 * ((raw - mu_e) / sd_e + (raw - mu_p) / sd_p);
        (as_norm, raw)
    }

    /// Enrolls or EMA-updates `neuroaxis`'s own TTS self-voice prototype (`R-230`).
    pub fn enroll_self_voice(&mut self, concept_id: ConceptId, embedding: &[f32], epoch: u64) {
        let u = l2_normalize(embedding);
        if u.is_empty() || u.iter().any(|x| !x.is_finite()) {
            return;
        }
        self.self_voice_id = Some(concept_id);
        if let Some(proto) = self.prototypes.iter_mut().find(|p| p.concept_id == concept_id) {
            let alpha = self.config.ema_alpha.clamp(0.01, 0.5);
            if proto.embedding.len() == u.len() {
                for (dst, &src) in proto.embedding.iter_mut().zip(u.iter()) {
                    *dst = (1.0 - alpha) * *dst + alpha * src;
                }
                proto.embedding = l2_normalize(&proto.embedding);
            } else {
                proto.embedding = u;
            }
            proto.utterance_count = proto.utterance_count.saturating_add(1);
            proto.last_seen_epoch = proto.last_seen_epoch.max(epoch);
            proto.is_self_voice = true;
            return;
        }
        self.prototypes.push(SpeakerPrototype {
            concept_id,
            embedding: u,
            utterance_count: 1,
            cumulative_voiced_secs: 0.0,
            last_seen_epoch: epoch,
            is_self_voice: true,
            prosody_baseline: SpeakerProsodyBaseline::default(),
        });
    }

    /// Checks whether `embedding` matches the reserved self-voice prototype (`R-230`).
    ///
    /// When `active_tts_playback` is true, relaxes the threshold by `self_voice_barge_in_margin`
    /// to suppress room-reverberated self-echo while still letting distinct external barge-in
    /// voices pass through.
    pub fn is_self_echo(
        &self,
        embedding: &[f32],
        active_tts_playback: bool,
    ) -> Option<(ConceptId, f32)> {
        let self_id = self.self_voice_id?;
        let proto = self
            .prototypes
            .iter()
            .find(|p| p.concept_id == self_id || p.is_self_voice)?;
        let u = l2_normalize(embedding);
        if u.is_empty() || u.len() != proto.embedding.len() {
            return None;
        }
        let raw = cosine_similarity(&u, &proto.embedding);
        let thresh = if active_tts_playback {
            (self.config.self_voice_threshold - self.config.self_voice_barge_in_margin).max(0.1)
        } else {
            self.config.self_voice_threshold
        };
        if raw.is_finite() && raw >= thresh {
            Some((proto.concept_id, raw))
        } else {
            None
        }
    }

    /// Identifies an existing speaker prototype or mints a **nameless** `ConceptId` via
    /// `mint_concept` (never creating hardcoded `"Speaker_Unknown_N"` labels).
    pub fn identify_or_mint_with<F: FnOnce() -> ConceptId>(
        &mut self,
        embedding: &[f32],
        voiced_secs: f32,
        epoch: u64,
        active_tts_playback: bool,
        mint_concept: F,
    ) -> SpeakerMatchResult {
        let u = l2_normalize(embedding);
        if u.is_empty() || u.iter().any(|x| !x.is_finite()) {
            return SpeakerMatchResult::AbstainedShortUtterance {
                voiced_secs: 0.0,
                best_candidate: None,
            };
        }

        if let Some((self_id, raw_score)) = self.is_self_echo(&u, active_tts_playback) {
            return SpeakerMatchResult::SelfVoiceEcho {
                concept_id: self_id,
                score: raw_score,
                active_playback: active_tts_playback,
            };
        }

        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_raw = 0.0f32;
        for (i, proto) in self.prototypes.iter().enumerate() {
            if proto.is_self_voice || proto.embedding.len() != u.len() {
                continue;
            }
            let (score, raw) = self.score_pair(&u, &proto.embedding);
            if score > best_score {
                best_score = score;
                best_raw = raw;
                best_idx = Some(i);
            }
        }

        let clean_voiced = if voiced_secs.is_finite() {
            voiced_secs.max(0.0)
        } else {
            0.0
        };

        if let Some(idx) = best_idx {
            if best_score >= self.config.match_threshold {
                let concept_id = self.prototypes[idx].concept_id;
                let min_update = self.config.min_voiced_secs_for_mint * 0.5;
                if clean_voiced >= min_update {
                    let alpha = self.config.ema_alpha.clamp(0.01, 0.5);
                    let proto = &mut self.prototypes[idx];
                    for (dst, &src) in proto.embedding.iter_mut().zip(u.iter()) {
                        *dst = (1.0 - alpha) * *dst + alpha * src;
                    }
                    proto.embedding = l2_normalize(&proto.embedding);
                    proto.utterance_count = proto.utterance_count.saturating_add(1);
                    proto.cumulative_voiced_secs += clean_voiced;
                    proto.last_seen_epoch = proto.last_seen_epoch.max(epoch);
                }
                return SpeakerMatchResult::Matched {
                    concept_id,
                    score: best_score,
                    raw_cosine: best_raw,
                };
            }
        }

        if clean_voiced < self.config.min_voiced_secs_for_mint {
            return SpeakerMatchResult::AbstainedShortUtterance {
                voiced_secs: clean_voiced,
                best_candidate: best_idx.map(|i| (self.prototypes[i].concept_id, best_score)),
            };
        }

        let concept_id = mint_concept();
        self.prototypes.push(SpeakerPrototype {
            concept_id,
            embedding: u,
            utterance_count: 1,
            cumulative_voiced_secs: clean_voiced,
            last_seen_epoch: epoch,
            is_self_voice: false,
            prosody_baseline: SpeakerProsodyBaseline::default(),
        });
        SpeakerMatchResult::Minted {
            concept_id,
            best_existing_score: if best_score.is_finite() {
                best_score
            } else {
                0.0
            },
        }
    }

    /// Merges non-self speaker prototype pairs whose raw cosine similarity meets
    /// `config.sleep_merge_threshold`. Returns `(absorbed_id, survivor_id)` pairs.
    pub fn consolidate_sleep_merges(&mut self) -> Vec<(ConceptId, ConceptId)> {
        let thresh = self.config.sleep_merge_threshold;
        let mut merges = Vec::new();
        let mut i = 0usize;
        while i < self.prototypes.len() {
            if self.prototypes[i].is_self_voice {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < self.prototypes.len() {
                if self.prototypes[j].is_self_voice
                    || self.prototypes[i].embedding.len() != self.prototypes[j].embedding.len()
                {
                    j += 1;
                    continue;
                }
                let cos = cosine_similarity(
                    &self.prototypes[i].embedding,
                    &self.prototypes[j].embedding,
                );
                if cos.is_finite() && cos >= thresh {
                    let (keep_idx, absorb_idx) =
                        if self.prototypes[i].utterance_count >= self.prototypes[j].utterance_count {
                            (i, j)
                        } else {
                            (j, i)
                        };
                    let absorbed = self.prototypes.remove(absorb_idx);
                    let keep_pos = if absorb_idx < keep_idx {
                        keep_idx - 1
                    } else {
                        keep_idx
                    };
                    let keep = &mut self.prototypes[keep_pos];
                    let w_keep = keep.utterance_count.max(1) as f32;
                    let w_abs = absorbed.utterance_count.max(1) as f32;
                    let total = w_keep + w_abs;
                    for (dst, &src) in keep.embedding.iter_mut().zip(absorbed.embedding.iter()) {
                        *dst = (*dst * w_keep + src * w_abs) / total;
                    }
                    keep.embedding = l2_normalize(&keep.embedding);
                    keep.utterance_count =
                        keep.utterance_count.saturating_add(absorbed.utterance_count);
                    keep.cumulative_voiced_secs += absorbed.cumulative_voiced_secs;
                    keep.last_seen_epoch = keep.last_seen_epoch.max(absorbed.last_seen_epoch);
                    keep.prosody_baseline.merge(&absorbed.prosody_baseline);
                    merges.push((absorbed.concept_id, keep.concept_id));
                    // Restart scan from the same `i` since indices shifted.
                    if absorb_idx == i {
                        i = i.saturating_sub(1);
                        break;
                    }
                    continue;
                }
                j += 1;
            }
            i += 1;
        }
        merges
    }

    /// Remaps `from` `ConceptId` to `to` when concepts unify in sleep.
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        if self.self_voice_id == Some(from) {
            self.self_voice_id = Some(to);
        }
        let from_pos = self.prototypes.iter().position(|p| p.concept_id == from);
        let to_pos = self.prototypes.iter().position(|p| p.concept_id == to);
        match (from_pos, to_pos) {
            (Some(fp), Some(tp)) if fp != tp => {
                let absorbed = self.prototypes.remove(fp);
                let keep_idx = if fp < tp { tp - 1 } else { tp };
                let keep = &mut self.prototypes[keep_idx];
                if keep.embedding.len() == absorbed.embedding.len() {
                    let w_keep = keep.utterance_count.max(1) as f32;
                    let w_abs = absorbed.utterance_count.max(1) as f32;
                    let total = w_keep + w_abs;
                    for (dst, &src) in keep.embedding.iter_mut().zip(absorbed.embedding.iter()) {
                        *dst = (*dst * w_keep + src * w_abs) / total;
                    }
                    keep.embedding = l2_normalize(&keep.embedding);
                }
                keep.utterance_count = keep.utterance_count.saturating_add(absorbed.utterance_count);
                keep.cumulative_voiced_secs += absorbed.cumulative_voiced_secs;
                keep.last_seen_epoch = keep.last_seen_epoch.max(absorbed.last_seen_epoch);
                keep.is_self_voice = keep.is_self_voice || absorbed.is_self_voice;
                keep.prosody_baseline.merge(&absorbed.prosody_baseline);
            }
            (Some(fp), None) => {
                self.prototypes[fp].concept_id = to;
            }
            _ => {}
        }
    }

    /// Calibrates `config.match_threshold` to the Equal Error Rate (EER) threshold
    /// on genuine (`same_scores`) vs impostor (`diff_scores`) score lists.
    pub fn calibrate_threshold(&mut self, same_scores: &[f32], diff_scores: &[f32]) -> f32 {
        let (_, thr) = compute_eer(same_scores, diff_scores);
        self.config.match_threshold = thr;
        thr
    }
}

/// Computes `(eer, threshold)` by sweeping unique candidate thresholds over genuine
/// (`same_scores`) and impostor (`diff_scores`) score arrays.
pub fn compute_eer(same_scores: &[f32], diff_scores: &[f32]) -> (f32, f32) {
    if same_scores.is_empty() || diff_scores.is_empty() {
        return (0.5, 0.5);
    }
    let mut same: Vec<f32> = same_scores.iter().copied().filter(|x| x.is_finite()).collect();
    let mut diff: Vec<f32> = diff_scores.iter().copied().filter(|x| x.is_finite()).collect();
    if same.is_empty() || diff.is_empty() {
        return (0.5, 0.5);
    }
    same.sort_by(|a, b| a.total_cmp(b));
    diff.sort_by(|a, b| a.total_cmp(b));

    let mut lo = same[0].min(diff[0]);
    let mut hi = same[same.len() - 1].max(diff[diff.len() - 1]);
    let n_same = same.len() as f32;
    let n_diff = diff.len() as f32;

    let mut best_eer = 1.0f32;
    let mut best_thr = 0.5 * (lo + hi);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let below_same = same.partition_point(|&s| s < mid) as f32;
        let frr = below_same / n_same;
        let below_diff = diff.partition_point(|&s| s < mid) as f32;
        let far = (n_diff - below_diff) / n_diff;
        let avg = 0.5 * (frr + far);
        if (frr - far).abs() < (best_eer * 0.0 + 1e9) && avg < best_eer {
            best_eer = avg;
            best_thr = mid;
        }
        if far > frr {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let final_thr = 0.5 * (lo + hi);
    let frr = same.partition_point(|&s| s < final_thr) as f32 / n_same;
    let far = (n_diff - diff.partition_point(|&s| s < final_thr) as f32) / n_diff;
    let eer = 0.5 * (frr + far);
    if eer <= best_eer {
        (eer, final_thr)
    } else {
        (best_eer, best_thr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AssociativeMemory, LanguageTag};
    use std::path::PathBuf;

    fn unit_basis(dim: usize, hot: usize, noise_hot: usize, noise_w: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[hot % dim] = 1.0;
        v[noise_hot % dim] += noise_w;
        l2_normalize(&v)
    }

    #[test]
    fn m79_speaker_memory_open_set_mint_match_sleep_merge_and_cbor_v4_roundtrip() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        // Short utterance (< 0.6s) must abstain rather than minting a noisy prototype (R-229).
        let v_a1 = unit_basis(SPEAKER_EMBED_DIM, 0, 10, 0.1);
        let abstained = mem.identify_or_mint_speaker(&v_a1, 0.25, 1, false);
        assert!(matches!(
            abstained,
            SpeakerMatchResult::AbstainedShortUtterance { .. }
        ));
        assert_eq!(mem.speaker_memory().len(), 0);

        // First sufficient utterance from Speaker A mints a nameless ConceptId (no string labels).
        let m_a = mem.identify_or_mint_speaker(&v_a1, 1.2, 2, false);
        let spk_a = match m_a {
            SpeakerMatchResult::Minted { concept_id, .. } => concept_id,
            other => panic!("expected Minted for speaker A, got {other:?}"),
        };
        assert!(mem.is_nameless(spk_a));
        assert!(!mem.label_for(spk_a, &en).contains("Speaker"));

        // Second similar utterance matches Speaker A.
        let v_a2 = unit_basis(SPEAKER_EMBED_DIM, 0, 11, 0.12);
        let m_a2 = mem.identify_or_mint_speaker(&v_a2, 1.1, 3, false);
        assert!(matches!(
            m_a2,
            SpeakerMatchResult::Matched { concept_id, .. } if concept_id == spk_a
        ));

        // Orthogonal utterance mints nameless Speaker B.
        let v_b = unit_basis(SPEAKER_EMBED_DIM, 5, 20, 0.05);
        let spk_b = match mem.identify_or_mint_speaker(&v_b, 1.0, 4, false) {
            SpeakerMatchResult::Minted { concept_id, .. } => concept_id,
            other => panic!("expected Minted for speaker B, got {other:?}"),
        };
        assert_ne!(spk_a, spk_b);
        assert!(mem.is_nameless(spk_b));

        // Self-voice enrollment & echo exclusion (R-230).
        let self_vec = unit_basis(SPEAKER_EMBED_DIM, 99, 100, 0.02);
        let self_id = mem.enroll_self_voice(&self_vec, 5);
        let echo_res = mem.identify_or_mint_speaker(
            &unit_basis(SPEAKER_EMBED_DIM, 99, 101, 0.5),
            1.2,
            6,
            true,
        );
        assert!(matches!(
            echo_res,
            SpeakerMatchResult::SelfVoiceEcho {
                concept_id,
                active_playback: true,
                ..
            } if concept_id == self_id
        ));

        // AS-norm cohort scoring stays finite and calibrates threshold.
        let cohort: Vec<Vec<f32>> = (10..26)
            .map(|i| unit_basis(SPEAKER_EMBED_DIM, i, i + 40, 0.2))
            .collect();
        mem.speaker_memory_mut().set_cohort(cohort);
        assert!(mem.speaker_memory().as_norm_active());
        let (as_score, raw_cos) = mem.speaker_memory().score_pair(&v_a1, &v_a2);
        assert!(as_score.is_finite());
        assert!(raw_cos > 0.9);
        let thr = mem
            .speaker_memory_mut()
            .calibrate_threshold(&[0.85, 0.90, 0.80], &[0.10, 0.15, 0.20]);
        assert!(thr > 0.20 && thr < 0.80);

        // Sleep merge collapses two close non-self prototypes without touching self-voice.
        let v_a_dup = unit_basis(SPEAKER_EMBED_DIM, 0, 12, 0.15);
        let dup_id = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::LivingBeing,
                neuroaxis_core::PartOfSpeech::Noun,
                None,
                vec![0.0; 16],
                None,
                7,
            )
            .expect("insert dup concept");
        mem.speaker_memory_mut().prototypes.push(SpeakerPrototype {
            concept_id: dup_id,
            embedding: v_a_dup,
            utterance_count: 1,
            cumulative_voiced_secs: 1.0,
            last_seen_epoch: 7,
            is_self_voice: false,
            prosody_baseline: SpeakerProsodyBaseline::default(),
        });
        let merges = mem.speaker_memory_mut().consolidate_sleep_merges();
        assert_eq!(merges.len(), 1);
        assert!(mem.speaker_memory().get(self_id).is_some());

        // CBOR v4 roundtrip preserves SpeakerMemory & self_voice_id.
        let tmp: PathBuf = std::env::temp_dir().join(format!(
            "neuroaxis_m79_speaker_test_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&tmp).expect("save_cbor");
        let loaded = AssociativeMemory::load_cbor(&tmp).expect("load_cbor");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.speaker_memory().len(), mem.speaker_memory().len());
        assert_eq!(loaded.speaker_memory().self_voice_id, Some(self_id));
        assert!(loaded.speaker_memory().as_norm_active());
    }
}
