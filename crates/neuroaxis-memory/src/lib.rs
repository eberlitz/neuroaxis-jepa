//! Dual-tier associative memory and multilingual lexical grounding.
//!
//! `neuroaxis-memory` stores:
//! 1. **Concept Store:** language-agnostic [`ConceptNode`] entries, conceptual
//!    embeddings, and optional visual prototype vectors.
//! 2. **Multilingual Lexical Binding Table:** maps `(LanguageTag, surface_word)`
//!    pairs to weighted [`ConceptId`] references.
//! 3. **Semantic Hebbian Graph:** dynamic associative synapses updated online
//!    when concepts co-activate in the Global Workspace.
//! 4. **Episodic Modern Hopfield Bank:** recent workspace snapshots queried via
//!    temperature-scaled softmax attention.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub mod journal;
pub mod speaker;
pub mod tom;
pub use journal::*;
pub use speaker::{
    MAX_COHORT_SIZE, MIN_AS_NORM_COHORT, ProsodyObservation, SPEAKER_EMBED_DIM,
    SpeakerMatchResult, SpeakerMemory, SpeakerMemoryConfig, SpeakerProsodyBaseline,
    SpeakerPrototype, compute_eer,
};
pub use tom::{
    AgentBeliefEntry, EpistemicWorldSnapshot, EpistemicWorldState, VoiceImitationConsent,
    WorldTruthEntry,
};

use neuroaxis_core::{
    CategoryId, ConceptExpr, ConceptId, ConceptNode, ConceptProgram, ConceptProgramLibrary,
    EmergentCategory,
    EpisodeRoles, EvalBudget, HumanCorrectionReport, HumanProgramCorrection, LanguageTag,
    ModalityId, PartOfSpeech, ProceduralSkill, ProceduralSkillLibrary, ProgramHost, ProgramTrace,
    RelationalAbstraction, RepairConfig, RepairReport, SemanticCategory, SemanticRelationKind,
    StitchConfig, StitchConsolidationReport, blend_unit_vecs, cosine_similarity,
    deterministic_unit_vec, english_lemma_candidates_with_pos, l2_norm, l2_normalize,
    normalize_token, portuguese_lemma_candidates_with_pos, repair_concept_programs_in_sleep,
    stable_hash, stitch_compress_traces,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by [`AssociativeMemory`] operations.
#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("memory snapshot I/O error at {path}: {message}")]
    Io { path: String, message: String },
    #[error("memory snapshot serialization error: {0}")]
    Serialization(String),
}

/// Episodic snapshot retained in the Modern Hopfield ring buffer for recall and sleep replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicTrace {
    pub context_vec: Vec<f32>,
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub prediction_surprise: f32,
    pub origin_epoch: u64,
    pub replay_count: u32,
    pub consolidated: bool,
    #[serde(default)]
    pub modalities: Vec<ModalityId>,
    #[serde(default)]
    pub timestamp_unix_secs: u64,
    #[serde(default)]
    pub affect_valence: f32,
    #[serde(default)]
    pub affect_pain: f32,
    #[serde(default)]
    pub document_seq: u64,
    #[serde(default)]
    pub roles: EpisodeRoles,
    #[serde(default)]
    pub speaker_id: Option<ConceptId>,
    #[serde(default)]
    pub heard_prosody_valence: Option<f32>,
}

/// Durable autobiographical chapter compressed from a contiguous cluster of evicted
/// [`EpisodicTrace`]s (`M61`), keeping a compact RAM summary while raw episodes live on disk
/// in `cold_episodes.cborlog` indexed by `(cold_archive_offset, cold_archive_len)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicChapter {
    pub chapter_id: u64,
    pub start_epoch: u64,
    pub end_epoch: u64,
    pub start_unix_secs: u64,
    pub end_unix_secs: u64,
    pub centroid_vec: Vec<f32>,
    pub key_concepts: Vec<(ConceptId, f32)>,
    #[serde(default)]
    pub all_concept_ids: Vec<ConceptId>,
    #[serde(default)]
    pub roles_summary: Vec<EpisodeRoles>,
    #[serde(default)]
    pub modalities: Vec<ModalityId>,
    pub episode_count: usize,
    pub mean_surprise: f32,
    pub mean_valence: f32,
    #[serde(default)]
    pub cold_archive_offset: Option<u64>,
    #[serde(default)]
    pub cold_archive_len: u32,
    #[serde(default)]
    pub speaker_ids: Vec<ConceptId>,
    #[serde(default)]
    pub mean_heard_prosody_valence: Option<f32>,
}

/// Configuration for sleep-time autobiographical chapter compression and cold episodic archiving (`M61`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicCompressionConfig {
    pub enabled: bool,
    pub chapter_cluster_size: usize,
    pub min_cohesion_cos: f32,
    pub max_chapters_in_ram: usize,
    pub max_key_concepts: usize,
}

impl Default for EpisodicCompressionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            chapter_cluster_size: 16,
            min_cohesion_cos: 0.18,
            max_chapters_in_ram: 4096,
            max_key_concepts: 24,
        }
    }
}

fn default_consolidated_floor() -> f32 {
    0.22
}

fn apply_synapse_decay(weight: &mut f32, decay_factor: f32, consolidated_floor: f32) {
    if consolidated_floor > 0.0 && *weight >= consolidated_floor {
        *weight = (*weight * decay_factor).max(consolidated_floor);
    } else {
        *weight *= decay_factor;
    }
}

/// Configuration for homeostatic synaptic scaling and structural pruning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeostasisConfig {
    pub max_degree_per_concept: usize,
    pub target_weight_budget: f32,
    pub prune_threshold: f32,
    pub global_decay: f32,
    #[serde(default = "default_consolidated_floor")]
    pub consolidated_floor: f32,
}

impl Default for HomeostasisConfig {
    fn default() -> Self {
        Self {
            max_degree_per_concept: 48,
            target_weight_budget: 12.0,
            prune_threshold: 0.08,
            global_decay: 0.02,
            consolidated_floor: default_consolidated_floor(),
        }
    }
}

/// Summary telemetry emitted after homeostatic scaling and pruning.
#[derive(Debug, Clone, Default)]
pub struct HomeostasisReport {
    pub concepts_scaled: usize,
    pub synapses_pruned: usize,
    pub total_synapses_before: usize,
    pub total_synapses_after: usize,
    pub mean_degree: f32,
    pub max_degree: usize,
}

/// Provenance tier for a typed semantic relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RelationSource {
    /// Grounded dictionary/ontology link (WordNet) — confirmed immediately, immune to decay.
    Dictionary,
    /// Direct interactive teaching (chat / MCP / unit tests) — confirmed immediately, immune to decay.
    #[default]
    HumanDirect,
    /// Unattended corpus extraction — staged provisionally until corroborated across sightings.
    Corpus,
    /// Guarded inner-voice phonological feedback (`M24`) — never writes permanent relations.
    InnerVoice,
    /// Derived in silent thought (`M114`) — hidden from recall and reasoning until an oracle
    /// verifies it, and never usable as a premise for another thought.
    ThoughtHypothesis,
}

/// What verified a [`RelationSource::ThoughtHypothesis`] (`M114`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThoughtOracle {
    /// The premises entail it, so it is retracted as soon as one of them is.
    Deduction,
    /// Evidence independent of the premises (experiment, sandboxed test run).
    External,
}

/// One `(subject, relation, target)` edge a thought was derived from.
pub type RelationTriple = (ConceptId, SemanticRelationKind, ConceptId);

impl RelationSource {
    const fn trust_rank(self) -> u8 {
        match self {
            Self::InnerVoice => 0,
            Self::ThoughtHypothesis => 1,
            Self::Corpus => 2,
            Self::HumanDirect => 3,
            Self::Dictionary => 4,
        }
    }
}

fn default_evidence_one() -> u32 {
    1
}

/// Outcome of attempting to learn a typed relation with source provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationLearnStatus {
    /// Rejected (e.g., invalid endpoints or blocked generic corpus noise target).
    Rejected,
    /// Recorded as an uncorroborated corpus candidate awaiting corroborating sightings.
    Staged,
    /// Confirmed in semantic memory (`revised_provisional` is true when a provisional concept was grounded).
    Confirmed { revised_provisional: bool },
}

/// Outcome of atomically superseding competing functional relations (`M132`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersedeRelationReport {
    pub learned_status: RelationLearnStatus,
    pub retracted_targets: Vec<ConceptId>,
    pub cascaded_thought_retractions: usize,
    pub protected_targets: Vec<ConceptId>,
}

/// Typed semantic relationship stored between two grounded concepts.
fn default_relation_stability() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptRelation {
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
    pub weight: f32,
    pub origin_epoch: u64,
    #[serde(default)]
    pub source: RelationSource,
    #[serde(default = "default_evidence_one")]
    pub evidence_count: u32,
    #[serde(default)]
    pub contradictions: u32,
    #[serde(default)]
    pub last_seen_epoch: u64,
    /// Long-term memory stability grown by spaced reactivation across epochs (`R-051`).
    #[serde(default = "default_relation_stability")]
    pub stability: f32,
    /// Edges a [`RelationSource::ThoughtHypothesis`] was derived from; empty for real evidence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub premises: Vec<RelationTriple>,
}

impl ConceptRelation {
    /// `true` for a thought no oracle has verified (including refuted ones kept as tombstones).
    pub fn is_unverified_thought(&self) -> bool {
        self.source == RelationSource::ThoughtHypothesis && !self.is_confirmed()
    }

    /// `true` for a live pending thought awaiting verification (excludes refuted tombstones).
    pub fn is_pending_thought(&self) -> bool {
        self.source == RelationSource::ThoughtHypothesis
            && self.contradictions == 0
            && !self.is_confirmed()
    }

    /// `true` for a refuted thought retained as a tombstone to block re-derivation (`M114`).
    pub fn is_refuted_thought(&self) -> bool {
        self.source == RelationSource::ThoughtHypothesis
            && self.contradictions > 0
            && !self.is_confirmed()
    }

    /// Returns this relation's epistemic entrenchment score (`R-049`, Gärdenfors & Makinson 1988).
    pub fn epistemic_entrenchment(&self) -> f32 {
        let src_base = match self.source {
            RelationSource::Dictionary => 5.0,
            RelationSource::HumanDirect => 2.2,
            RelationSource::Corpus => 0.8,
            RelationSource::ThoughtHypothesis => 0.4,
            RelationSource::InnerVoice => 0.0,
        };
        src_base
            + 0.7 * (self.evidence_count.max(1) as f32).ln()
            + 0.5 * self.stability.max(1.0)
            - 0.9 * (self.contradictions as f32)
    }

    /// Returns `true` when this relation is grounded or corroborated enough for semantic recall/Q&A.
    pub fn is_confirmed(&self) -> bool {
        if self.source != RelationSource::Dictionary
            && self.contradictions > 0
            && self.contradictions >= self.evidence_count
        {
            return false;
        }
        match self.source {
            RelationSource::Dictionary => self.weight >= 0.20 && self.contradictions < 3,
            RelationSource::HumanDirect => self.weight >= 0.20,
            RelationSource::Corpus | RelationSource::ThoughtHypothesis => {
                self.evidence_count >= 2 && self.weight >= 0.55
            }
            RelationSource::InnerVoice => false,
        }
    }
}

/// Bound on live pending thoughts, so silent thinking cannot flood memory.
const MAX_THOUGHT_HYPOTHESES: usize = 512;
/// Bound on refuted thought tombstones retained to block re-derivation (`M114`).
const MAX_THOUGHT_TOMBSTONES: usize = 2048;
/// Epochs an untested thought survives before sleep forgets it.
const THOUGHT_HYPOTHESIS_TTL_EPOCHS: u64 = 4096;

const GENERIC_CORPUS_RELATION_TARGETS: &[&str] = &[
    "case", "thing", "way", "time", "day", "part", "place", "kind", "type", "lot", "bit", "one",
    "something", "anything", "nothing", "someone", "person", "man", "woman", "people", "coisa",
    "caso", "vez", "dia", "forma", "tipo", "parte", "lugar", "algo", "alguem", "alguém", "pessoa",
];

/// Declarative / sleep-induced derivational suffix bridge for cross-lingual cognate alignment (`M137`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CrossLingualSuffixBridge {
    pub src_suffix: String,
    pub dst_suffix: String,
    #[serde(default)]
    pub support: u32,
}

fn strip_pt_accents(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' => 'a',
            'é' | 'ê' => 'e',
            'í' => 'i',
            'ó' | 'ô' | 'õ' => 'o',
            'ú' | 'ü' => 'u',
            'ç' => 'c',
            'ä' => 'a',
            'ö' => 'o',
            other => other,
        })
        .collect()
}

/// Generates cognate target-language candidate stems using declarative/learned suffix bridges.
pub fn bilingual_abstract_candidates_with_bridges(
    surface: &str,
    bridges: &[CrossLingualSuffixBridge],
) -> Vec<String> {
    let raw = surface.trim().to_lowercase();
    let ascii = strip_pt_accents(&raw);
    if ascii.chars().count() < 5 {
        return Vec::new();
    }

    let mut out: Vec<String> = Vec::new();
    let mut push_stem = |cand: String| {
        if cand != raw && cand != ascii && !out.contains(&cand) {
            out.push(cand);
        }
    };
    for bridge in bridges {
        if ascii.len() < bridge.src_suffix.len() + 3 {
            continue;
        }
        if let Some(stem) = ascii.strip_suffix(bridge.src_suffix.as_str()) {
            let cand = format!("{stem}{}", bridge.dst_suffix);
            if bridge.src_suffix == "ia" || bridge.src_suffix == "ica" {
                if ascii.len() < 6 {
                    continue;
                }
                if let Some(rest) = cand.strip_prefix('f') {
                    push_stem(format!("ph{rest}"));
                }
            }
            push_stem(cand);
        }
    }

    out.retain(|c| c != &raw && c != &ascii);
    out
}



/// Captured syntactic frame context around a concept occurrence, retained for
/// offline replay when sleep materializes a new emergent category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedFrameContext {
    pub concept_id: ConceptId,
    pub lang: LanguageTag,
    pub features: Vec<(String, f32)>,
    pub origin_epoch: u64,
}

fn default_min_emergent_cluster_members() -> usize {
    3
}

fn default_min_emergent_cohesion() -> f32 {
    0.38
}

fn default_next_category_id() -> u32 {
    1
}

fn default_min_unify_cooccurrences() -> u32 {
    2
}

fn default_min_unify_strength() -> f32 {
    0.90
}

/// Quarantine lifecycle metadata for transient `provisional` or `nameless` concepts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuarantineEntry {
    pub created_epoch: u64,
    pub last_seen_epoch: u64,
    pub sightings: u32,
    pub sleep_cycles_survived: u32,
    pub stability_score: f32,
    pub is_noise_like: bool,
    /// `true` for concepts induced from unattended `Corpus` text: they stay quarantined (and out of
    /// recall) until corroborated in at least two distinct documents, even when not `provisional`.
    #[serde(default)]
    pub corpus_origin: bool,
    /// Number of distinct documents (see [`AssociativeMemory::begin_new_document`]) this concept was seen in.
    #[serde(default)]
    pub distinct_documents: u32,
    #[serde(default)]
    pub last_document_seq: u64,
}

/// Configuration controlling wakefulness noise filtering and offline sleep quarantine sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuarantineConfig {
    pub enabled: bool,
    pub promote_min_sightings: u32,
    pub max_unpromoted_sleep_cycles: u32,
    pub max_noise_sleep_cycles: u32,
    pub max_quarantined_concepts: usize,
    /// Minimum distinct documents required before a corpus-induced concept is promoted.
    #[serde(default = "default_corpus_promote_min_documents")]
    pub corpus_promote_min_documents: u32,
    /// Sleep cycles an uncorroborated corpus-induced concept may survive before expiring.
    /// Acts as a hard safety ceiling: survival is otherwise driven by live Hebbian edges.
    #[serde(default = "default_max_corpus_unpromoted_sleep_cycles")]
    pub max_corpus_unpromoted_sleep_cycles: u32,
    /// Hebbian edge weight that counts as consolidated evidence for promotion
    /// (matches `HomeostasisConfig::consolidated_floor`).
    #[serde(default = "default_promote_min_synapse_weight")]
    pub promote_min_synapse_weight: f32,
    /// Prune promoted, runtime-induced (non-WordNet) concepts once all their Hebbian edges,
    /// typed relations, and modality prototypes have decayed away.
    #[serde(default = "default_prune_orphaned_induced")]
    pub prune_orphaned_induced: bool,
    /// Minimum concept age (epochs) before an orphaned induced concept may be pruned.
    #[serde(default = "default_orphan_prune_grace_epochs")]
    pub orphan_prune_grace_epochs: u64,
}

fn default_corpus_promote_min_documents() -> u32 {
    2
}

fn default_max_corpus_unpromoted_sleep_cycles() -> u32 {
    240
}

fn default_promote_min_synapse_weight() -> f32 {
    default_consolidated_floor()
}

fn default_prune_orphaned_induced() -> bool {
    true
}

fn default_orphan_prune_grace_epochs() -> u64 {
    2000
}

impl Default for QuarantineConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            promote_min_sightings: 3,
            max_unpromoted_sleep_cycles: 4,
            max_noise_sleep_cycles: 1,
            max_quarantined_concepts: 4096,
            corpus_promote_min_documents: default_corpus_promote_min_documents(),
            max_corpus_unpromoted_sleep_cycles: default_max_corpus_unpromoted_sleep_cycles(),
            promote_min_synapse_weight: default_promote_min_synapse_weight(),
            prune_orphaned_induced: default_prune_orphaned_induced(),
            orphan_prune_grace_epochs: default_orphan_prune_grace_epochs(),
        }
    }
}

/// Report emitted by [`AssociativeMemory::sweep_quarantine_in_sleep`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuarantineSweepReport {
    pub expired_ids: Vec<ConceptId>,
    pub promoted_ids: Vec<ConceptId>,
    pub remaining_quarantined: usize,
}

/// Heuristic filter catching hex hashes, ID tokens, overlong/gibberish strings, and unexpanded
/// contractions (e.g. `"whats"`, `"dont"`) so transient stream noise expires quickly in sleep.
pub fn is_noise_like_surface(surface: &str) -> bool {
    let clean = normalize_token(surface);
    if clean.is_empty() {
        return true;
    }
    const UNEXPANDED_CONTRACTIONS: &[&str] = &[
        "whats", "dont", "cant", "wont", "didnt", "isnt", "arent", "wasnt", "werent", "hasnt",
        "havent", "shouldnt", "wouldnt", "couldnt", "im", "ive", "youre", "theyre", "hes",
        "shes", "thats", "theres",
    ];
    if UNEXPANDED_CONTRACTIONS.contains(&clean.as_str()) {
        return true;
    }
    if clean.len() >= 28 {
        return true;
    }
    let hex_digits = clean.bytes().filter(|b| b.is_ascii_hexdigit()).count();
    let ascii_digits = clean.bytes().filter(|b| b.is_ascii_digit()).count();
    let hex_letters = clean
        .bytes()
        .filter(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F'))
        .count();
    if clean.len() >= 6 && hex_digits == clean.len() && ascii_digits > 0 && hex_letters > 0 {
        return true;
    }
    if ascii_digits > 0 && (ascii_digits * 100 / clean.len().max(1) >= 40 || clean.contains('_')) {
        return true;
    }
    let mut run = 0usize;
    let mut prev: Option<char> = None;
    for ch in clean.chars() {
        if prev == Some(ch) {
            run += 1;
            if run >= 5 {
                return true;
            }
        } else {
            prev = Some(ch);
            run = 1;
        }
    }
    false
}

/// Returns `true` for unambiguous closed-class discourse connectors commonly omitted from
/// WordNet headwords so they are neither provisionally induced nor promoted to content concepts.
pub fn is_non_inducible_function_word(surface: &str) -> bool {
    let clean = normalize_token(surface);
    matches!(
        clean.as_str(),
        "then"
            | "than"
            | "also"
            | "yet"
            | "else"
            | "either"
            | "neither"
            | "both"
            | "each"
            | "every"
            | "então"
            | "entao"
            | "também"
            | "tambem"
            | "ainda"
            | "já"
            | "ja"
            | "pois"
            | "logo"
            | "porém"
            | "porem"
            | "há"
            | "ha"
            | "aí"
            | "ai"
            | "lá"
            | "la"
    )
}

/// Accumulated cross-modal co-activation / teaching evidence linking two concepts as the same referent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct IdentityEvidence {
    pub co_occurrences: u32,
    pub strength: f32,
    pub explicit_links: u32,
    pub last_epoch: u64,
}

/// Configuration for offline sleep replay and consolidation during `Idle` streaks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepConfig {
    pub idle_trigger_streak: u64,
    pub sleep_interval_ticks: u64,
    pub max_replay_episodes: usize,
    pub replay_hebbian_lr: f32,
    pub bridge_weight: f32,
    pub homeostasis: HomeostasisConfig,
    #[serde(default = "default_min_emergent_cluster_members")]
    pub min_emergent_cluster_members: usize,
    #[serde(default = "default_min_emergent_cohesion")]
    pub min_emergent_cohesion: f32,
    #[serde(default = "default_min_unify_cooccurrences")]
    pub min_unify_cooccurrences: u32,
    #[serde(default = "default_min_unify_strength")]
    pub min_unify_strength: f32,
    #[serde(default)]
    pub quarantine: QuarantineConfig,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            idle_trigger_streak: 12,
            sleep_interval_ticks: 25,
            max_replay_episodes: 8,
            replay_hebbian_lr: 0.12,
            bridge_weight: 0.35,
            homeostasis: HomeostasisConfig::default(),
            min_emergent_cluster_members: default_min_emergent_cluster_members(),
            min_emergent_cohesion: default_min_emergent_cohesion(),
            min_unify_cooccurrences: default_min_unify_cooccurrences(),
            min_unify_strength: default_min_unify_strength(),
            quarantine: QuarantineConfig::default(),
        }
    }
}

/// Summary telemetry emitted after one offline sleep consolidation cycle.
#[derive(Debug, Clone, Default)]
pub struct SleepConsolidationReport {
    pub replayed_episodes: usize,
    pub synapses_strengthened: usize,
    pub homeostasis: HomeostasisReport,
    pub materialized_categories: Vec<(CategoryId, String, ConceptId, usize)>,
    pub unified_concepts: Vec<(ConceptId, ConceptId, String, Vec<ModalityId>, f32)>,
    pub quarantine: QuarantineSweepReport,
}

const MEMORY_SNAPSHOT_VERSION: u32 = 4;
const MAX_SAVED_FRAMES: usize = 2048;
/// Maximum number of distinct latent senses automatically split onto a single surface lexeme.
pub const MAX_SENSES_PER_SURFACE: usize = 6;

mod f32_le_bytes {
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(vals: &[f32], s: S) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(vals.len().saturating_mul(4));
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        s.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
        struct BytesVisitor;
        impl<'de> de::Visitor<'de> for BytesVisitor {
            type Value = Vec<f32>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("little-endian f32 byte string or sequence")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                let (chunks, rem) = v.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = Vec::with_capacity(chunks.len());
                for &arr in chunks {
                    out.push(f32::from_le_bytes(arr));
                }
                Ok(out)
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                self.visit_bytes(&v)
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut bytes = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element::<u8>()? {
                    bytes.push(b);
                }
                self.visit_bytes(&bytes)
            }
        }
        d.deserialize_byte_buf(BytesVisitor)
    }
}

mod i8_packed_bytes {
    use serde::{Deserializer, Serializer, de};

    pub fn serialize<S: Serializer>(vals: &[i8], s: S) -> Result<S::Ok, S::Error> {
        let bytes: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
        s.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<i8>, D::Error> {
        struct BytesVisitor;
        impl<'de> de::Visitor<'de> for BytesVisitor {
            type Value = Vec<i8>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("packed i8 byte string or sequence")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(v.iter().map(|&b| b as i8).collect())
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(v.into_iter().map(|b| b as i8).collect())
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(b) = seq.next_element::<i8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }
        d.deserialize_byte_buf(BytesVisitor)
    }
}

/// Non-parametric Modern Hopfield step-transition bank, quantized operator prototype slab,
/// CSLS anti-hubness cohort radii, and directed Hebbian transition graph (`M129k-2`,
/// `R-363`–`R-366`).
///
/// Strictly segregated from `episodes` and factual `relations` so `M67`-quarantined Dream/Play
/// exemplars (`is_imagination = true`) never leak into factual QA or Wake traces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct HopfieldStepBank {
    #[serde(default)]
    pub dim: usize,
    /// Packed symmetric `i8`-quantized step-query vectors `(N * dim)` (`M44` `dot_i16_i8`).
    #[serde(default, with = "i8_packed_bytes")]
    pub keys_i8: Vec<i8>,
    #[serde(default, with = "f32_le_bytes")]
    pub scales: Vec<f32>,
    /// Optional preceding operator (`0` denotes root / `None`).
    #[serde(default)]
    pub prev_ops: Vec<u32>,
    #[serde(default)]
    pub next_ops: Vec<u32>,
    #[serde(default, with = "f32_le_bytes")]
    pub weights: Vec<f32>,
    #[serde(default)]
    pub is_imagination: Vec<bool>,
    #[serde(default)]
    pub concept_counts: Vec<(ConceptId, u32)>,
    #[serde(default)]
    pub total_steps: u64,
    /// Quantized empirical `512d` operator/skill prototypes (mirrors `set_concept_embedding`).
    #[serde(default)]
    pub proto_cids: Vec<ConceptId>,
    #[serde(default, with = "i8_packed_bytes")]
    pub proto_rows_i8: Vec<i8>,
    #[serde(default, with = "f32_le_bytes")]
    pub proto_scales: Vec<f32>,
    /// CSLS mean top-K background similarity `r_K(c)` per grounded operator prototype (`R-366`).
    #[serde(default)]
    pub csls_concept_rk: Vec<(ConceptId, f32)>,
    /// CSLS mean top-K background similarity `r_K(e)` per stored exemplar (`R-366`).
    #[serde(default, with = "f32_le_bytes")]
    pub csls_exemplar_rk: Vec<f32>,
    /// Directed Hebbian `op_A -> op_B` synapse weights (sorted deterministically by `(a, b)`).
    #[serde(default)]
    pub hebbian_transitions: Vec<(ConceptId, ConceptId, f32)>,
    /// M141: Quantized `512d` pure-delta Object-File keys for verified episodic Wake
    /// `ConceptExpr` cases (strictly `!is_imagination`, CBOR v4 additive, `R-363`/`R-371`/`R-372`).
    #[serde(default, with = "i8_packed_bytes")]
    pub episode_keys_i8: Vec<i8>,
    #[serde(default, with = "f32_le_bytes")]
    pub episode_scales: Vec<f32>,
    #[serde(default)]
    pub episode_exprs: Vec<ConceptExpr>,
    #[serde(default, with = "f32_le_bytes")]
    pub episode_weights: Vec<f32>,
    #[serde(default, with = "f32_le_bytes")]
    pub episode_csls_rk: Vec<f32>,
    /// Transient unnormalized running prototype sums during batch Wake/Dream seeding.
    #[serde(skip)]
    proto_acc: Vec<(ConceptId, Vec<f32>, f32)>,
}

const HOPFIELD_MAX_DREAM_EXEMPLARS: usize = 6_000;
const HOPFIELD_MAX_WAKE_EXEMPLARS: usize = 2_000;
const HOPFIELD_MAX_WAKE_EPISODES: usize = 512;

impl HopfieldStepBank {
    #[inline]
    pub fn len(&self) -> usize {
        self.scales.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
            && self.proto_cids.is_empty()
            && self.hebbian_transitions.is_empty()
            && self.episode_scales.is_empty()
    }

    #[inline]
    pub fn exemplar_count(&self) -> usize {
        self.scales.len()
    }

    #[inline]
    pub fn episode_count(&self) -> usize {
        self.episode_scales.len()
    }

    #[inline]
    pub fn dream_exemplar_count(&self) -> usize {
        self.is_imagination.iter().filter(|&&b| b).count()
    }

    fn concept_count_of(&self, cid: ConceptId) -> u32 {
        self.concept_counts
            .binary_search_by_key(&cid, |&(c, _)| c)
            .ok()
            .map(|i| self.concept_counts[i].1)
            .unwrap_or(0)
    }

    fn inc_concept_count(&mut self, cid: ConceptId) {
        match self.concept_counts.binary_search_by_key(&cid, |&(c, _)| c) {
            Ok(i) => self.concept_counts[i].1 = self.concept_counts[i].1.saturating_add(1),
            Err(i) => self.concept_counts.insert(i, (cid, 1)),
        }
        self.total_steps = self.total_steps.saturating_add(1);
    }

    fn concept_rk_of(&self, cid: ConceptId) -> f32 {
        self.csls_concept_rk
            .binary_search_by_key(&cid, |&(c, _)| c)
            .ok()
            .map(|i| self.csls_concept_rk[i].1)
            .unwrap_or(0.0)
    }

    fn add_transition(&mut self, prev_op: ConceptId, next_op: ConceptId, weight: f32) {
        if !weight.is_finite() || weight <= 0.0 || prev_op == next_op {
            return;
        }
        let key = (prev_op, next_op);
        match self
            .hebbian_transitions
            .binary_search_by_key(&key, |&(a, b, _)| (a, b))
        {
            Ok(i) => {
                self.hebbian_transitions[i].2 =
                    (self.hebbian_transitions[i].2 + weight).clamp(0.0, 100.0);
            }
            Err(i) => {
                self.hebbian_transitions
                    .insert(i, (prev_op, next_op, weight.clamp(0.0, 100.0)));
            }
        }
    }

    /// Outgoing directed Hebbian transitions from `src`.
    pub fn outgoing_transitions(&self, src: ConceptId) -> &[(ConceptId, ConceptId, f32)] {
        let lo = self
            .hebbian_transitions
            .partition_point(|&(a, _, _)| a < src);
        let hi = self
            .hebbian_transitions
            .partition_point(|&(a, _, _)| a <= src);
        &self.hebbian_transitions[lo..hi]
    }
}

/// Fused non-parametric retrieval result from [`AssociativeMemory::retrieve_hopfield_operators`].
#[derive(Debug, Clone, Default)]
pub struct HopfieldRetrievalResult {
    pub scores: HashMap<ConceptId, f32>,
    pub top_skills: Vec<(ConceptId, f32)>,
    pub confidence: f32,
    pub hopfield_scores: HashMap<ConceptId, f32>,
    pub slab_scores: HashMap<ConceptId, f32>,
    pub hebbian_scores: HashMap<ConceptId, f32>,
}

type SerializedLexiconEntry = (LanguageTag, String, Vec<(ConceptId, f32)>);
type PendingSenseClusterMap =
    HashMap<(LanguageTag, String), Vec<(Vec<f32>, PartOfSpeech, u32, u64)>>;
/// Language tag and weighted structural frame feature vector captured from an utterance.
pub type FrameSample = (LanguageTag, Vec<(String, f32)>);
/// Labeled structural frame sample paired with its known core semantic category for contrastive replay.
pub type ContrastFrameSample = (LanguageTag, SemanticCategory, Vec<(String, f32)>);

#[derive(Debug, Serialize, Deserialize)]
struct AssociativeMemorySnapshot {
    format_version: u32,
    dim: usize,
    next_id: u32,
    concepts: Vec<ConceptNode>,
    #[serde(default)]
    embedding_data: Vec<f32>,
    #[serde(default, with = "f32_le_bytes")]
    embedding_bytes: Vec<f32>,
    concept_order: Vec<ConceptId>,
    visual_prototypes: Vec<(ConceptId, Vec<f32>)>,
    lexicon: Vec<SerializedLexiconEntry>,
    exceptions: Vec<(LanguageTag, String, String)>,
    synapses: Vec<Vec<(ConceptId, f32)>>,
    episodes: Vec<EpisodicTrace>,
    max_episodes: usize,
    location_anchor: Vec<f32>,
    #[serde(default)]
    relations: Vec<ConceptRelation>,
    #[serde(default)]
    emergent_categories: Vec<EmergentCategory>,
    #[serde(default = "default_next_category_id")]
    next_category_id: u32,
    #[serde(default)]
    saved_frames: Vec<SavedFrameContext>,
    #[serde(default)]
    modality_prototypes: Vec<(ConceptId, ModalityId, Vec<f32>)>,
    #[serde(default)]
    merged_into: Vec<(ConceptId, ConceptId)>,
    #[serde(default)]
    identity_evidence: Vec<(ConceptId, ConceptId, IdentityEvidence)>,
    #[serde(default)]
    canonical_labels: Vec<(ConceptId, LanguageTag, String)>,
    #[serde(default)]
    quarantine: Vec<(ConceptId, QuarantineEntry)>,
    #[serde(default)]
    last_observed_unix_secs: u64,
    #[serde(default)]
    episodic_chapters: Vec<EpisodicChapter>,
    #[serde(default)]
    evicted_staging: Vec<EpisodicTrace>,
    #[serde(default)]
    next_chapter_id: u64,
    #[serde(default)]
    total_evicted_episodes: u64,
    #[serde(default)]
    epistemic_snapshot: Option<EpistemicWorldSnapshot>,
    #[serde(default)]
    procedural_skills: Option<ProceduralSkillLibrary>,
    #[serde(default)]
    learned_morphology_suffixes: Option<HashMap<LanguageTag, Vec<String>>>,
    #[serde(default)]
    speaker_memory: Option<SpeakerMemory>,
    #[serde(default)]
    relational_abstractions: Vec<RelationalAbstraction>,
    #[serde(default)]
    concept_programs: Option<ConceptProgramLibrary>,
    #[serde(default)]
    cross_lingual_suffix_bridges: Vec<CrossLingualSuffixBridge>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hopfield_step_bank: Option<HopfieldStepBank>,
}

#[derive(Debug, Clone)]
struct MemoryChangeTracker {
    dirty_concepts: HashSet<ConceptId>,
    expired_concepts: Vec<ConceptId>,
    dirty_lexemes: HashSet<(LanguageTag, String)>,
    dirty_canonical_labels: HashSet<(ConceptId, LanguageTag)>,
    dirty_modality_prototypes: HashSet<(ConceptId, ModalityId)>,
    dirty_synapse_rows: HashSet<usize>,
    dirty_merged: HashSet<ConceptId>,
    relations_cursor: usize,
    relations_override_needed: bool,
    episodes_written: Vec<EpisodicTrace>,
    episode_updates: HashMap<u64, (u32, bool)>,
    saved_frames_written: Vec<SavedFrameContext>,
    global_synapse_decay_factor: f32,
    global_synapse_decay_floor: f32,
    emergent_dirty: bool,
    exceptions_dirty: bool,
    dirty_quarantine: HashSet<ConceptId>,
    chapters_cursor: usize,
    chapters_override_needed: bool,
    procedural_skills_dirty: bool,
    relational_abstractions_dirty: bool,
    concept_programs_dirty: bool,
    epistemic_dirty: bool,
    needs_compaction: bool,
}

impl Default for MemoryChangeTracker {
    fn default() -> Self {
        Self {
            dirty_concepts: HashSet::new(),
            expired_concepts: Vec::new(),
            dirty_lexemes: HashSet::new(),
            dirty_canonical_labels: HashSet::new(),
            dirty_modality_prototypes: HashSet::new(),
            dirty_synapse_rows: HashSet::new(),
            dirty_merged: HashSet::new(),
            relations_cursor: 0,
            relations_override_needed: false,
            episodes_written: Vec::new(),
            episode_updates: HashMap::new(),
            saved_frames_written: Vec::new(),
            global_synapse_decay_factor: 1.0,
            global_synapse_decay_floor: 0.0,
            emergent_dirty: false,
            exceptions_dirty: false,
            dirty_quarantine: HashSet::new(),
            chapters_cursor: 0,
            chapters_override_needed: false,
            procedural_skills_dirty: false,
            relational_abstractions_dirty: false,
            concept_programs_dirty: false,
            epistemic_dirty: false,
            needs_compaction: false,
        }
    }
}

/// Symmetric row-wise `f32 -> i8` quantization (`M44`): maps `src` into `dst` (`[-127, 127]`)
/// and returns the per-row scale `max_abs / 127.0` (`0.0` for all-zero vectors).
pub fn quantize_row_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    let len = src.len().min(dst.len());
    let mut max_abs = 0.0f32;
    for &v in &src[..len] {
        let a = v.abs();
        if a.is_finite() && a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        dst[..len].fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for i in 0..len {
        let v = src[i];
        let q = if v.is_finite() {
            (v * inv).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        dst[i] = q;
    }
    scale
}

/// Dequantizes a symmetric `i8` row with `scale` into `dst`.
pub fn dequantize_row_i8(src: &[i8], scale: f32, dst: &mut [f32]) {
    let len = src.len().min(dst.len());
    if scale == 0.0 {
        dst[..len].fill(0.0);
        return;
    }
    for i in 0..len {
        dst[i] = (src[i] as f32) * scale;
    }
}

/// Fast 4-way unrolled `i8 × i8 -> i32` quantized dot product (`M44`).
#[inline]
pub fn dot_i8_quantized(a: &[i8], a_scale: f32, b: &[i8], b_scale: f32) -> f32 {
    let s = a_scale * b_scale;
    if s == 0.0 {
        return 0.0;
    }
    let len = a.len().min(b.len());
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;
    let chunks = len / 4;
    let mut i = 0usize;
    for _ in 0..chunks {
        acc0 += (a[i] as i32) * (b[i] as i32);
        acc1 += (a[i + 1] as i32) * (b[i + 1] as i32);
        acc2 += (a[i + 2] as i32) * (b[i + 2] as i32);
        acc3 += (a[i + 3] as i32) * (b[i + 3] as i32);
        i += 4;
    }
    let mut total = acc0 + acc1 + acc2 + acc3;
    while i < len {
        total += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    (total as f32) * s
}

/// Fast 4-way unrolled `f32 × i8` asymmetric quantized dot product (`M44`): avoids query
/// quantization error so top-5 cosine recall parity exceeds `99.5%` vs exact `f32`.
#[inline]
pub fn dot_f32_i8(q: &[f32], b: &[i8], b_scale: f32) -> f32 {
    if b_scale == 0.0 {
        return 0.0;
    }
    let len = q.len().min(b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = len / 4;
    let mut i = 0usize;
    for _ in 0..chunks {
        acc0 += q[i] * (b[i] as f32);
        acc1 += q[i + 1] * (b[i + 1] as f32);
        acc2 += q[i + 2] * (b[i + 2] as f32);
        acc3 += q[i + 3] * (b[i + 3] as f32);
        i += 4;
    }
    let mut total = (acc0 + acc1) + (acc2 + acc3);
    while i < len {
        total += q[i] * (b[i] as f32);
        i += 1;
    }
    total * b_scale
}

/// Symmetric row-wise `f32 -> i16` quantization clamped to `[-16383, 16383]` (`M44`):
/// preserves `1/16383 ≈ 6e-5` query precision while guaranteeing `dot_i16_i8` (`i16 × i8 -> i32`)
/// can never overflow `i32` up to `D = 1024` (`16383 * 127 * 512 = 1.065e9 < i32::MAX / 2`).
pub fn quantize_row_i16(src: &[f32], dst: &mut [i16]) -> f32 {
    let len = src.len().min(dst.len());
    let mut max_abs = 0.0f32;
    for &v in &src[..len] {
        let a = v.abs();
        if a.is_finite() && a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        dst[..len].fill(0);
        return 0.0;
    }
    let scale = max_abs / 16383.0;
    let inv = 16383.0 / max_abs;
    for i in 0..len {
        let v = src[i];
        dst[i] = if v.is_finite() {
            (v * inv).round().clamp(-16383.0, 16383.0) as i16
        } else {
            0
        };
    }
    scale
}

/// Fast 8-way unrolled integer `i16 × i8 -> i32` asymmetric dot product (`M44`) using
/// bounds-check-free `chunks_exact(8)` so LLVM auto-vectorizes cleanly to packed integer SIMD.
#[inline]
pub fn dot_i16_i8(q: &[i16], q_scale: f32, b: &[i8], b_scale: f32) -> f32 {
    let s = q_scale * b_scale;
    if s == 0.0 {
        return 0.0;
    }
    let len = q.len().min(b.len());
    let (q_chunks, q_rem) = q[..len].as_chunks::<8>();
    let (b_chunks, b_rem) = b[..len].as_chunks::<8>();
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;
    let mut acc4 = 0i32;
    let mut acc5 = 0i32;
    let mut acc6 = 0i32;
    let mut acc7 = 0i32;
    for (qc, bc) in q_chunks.iter().zip(b_chunks.iter()) {
        acc0 += (qc[0] as i32) * (bc[0] as i32);
        acc1 += (qc[1] as i32) * (bc[1] as i32);
        acc2 += (qc[2] as i32) * (bc[2] as i32);
        acc3 += (qc[3] as i32) * (bc[3] as i32);
        acc4 += (qc[4] as i32) * (bc[4] as i32);
        acc5 += (qc[5] as i32) * (bc[5] as i32);
        acc6 += (qc[6] as i32) * (bc[6] as i32);
        acc7 += (qc[7] as i32) * (bc[7] as i32);
    }
    let mut total = (acc0 + acc1) + (acc2 + acc3) + (acc4 + acc5) + (acc6 + acc7);
    for (&qv, &bv) in q_rem.iter().zip(b_rem.iter()) {
        total += (qv as i32) * (bv as i32);
    }
    (total as f32) * s
}

/// Contiguous quantized `i8` embedding table + per-row scales (`M44`).
#[derive(Debug, Clone, Default)]
pub struct QuantizedEmbeddingSlab {
    pub rows_i8: Vec<i8>,
    pub scales: Vec<f32>,
}

/// Zero-copy shared handle to [`QuantizedEmbeddingSlab`] (`M44`).
///
/// Cloning `SharedQuantizedSlab` deep-clones the underlying slab into a fresh `Arc<RwLock<_>>`
/// so `AssociativeMemory::clone()` / `EngineEvalSnapshot` rollbacks remain 100% isolated, while
/// [`Self::share_handle`] shares the live slab zero-copy with `VramMemoryIndex` so live concept
/// inserts/updates mutate in-place (`~15 ns`) with zero `123 MiB` buffer clones!
#[derive(Debug, Default)]
pub struct SharedQuantizedSlab(Arc<RwLock<QuantizedEmbeddingSlab>>);

impl Clone for SharedQuantizedSlab {
    fn clone(&self) -> Self {
        let guard = self.0.read().unwrap_or_else(|e| e.into_inner());
        Self(Arc::new(RwLock::new(guard.clone())))
    }
}

impl SharedQuantizedSlab {
    pub fn from_slab(slab: QuantizedEmbeddingSlab) -> Self {
        Self(Arc::new(RwLock::new(slab)))
    }

    pub fn share_handle(&self) -> Arc<RwLock<QuantizedEmbeddingSlab>> {
        Arc::clone(&self.0)
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, QuantizedEmbeddingSlab> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, QuantizedEmbeddingSlab> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }
}

/// Dual-tier associative memory combining compact flat embeddings, Hebbian concept
/// graphs, and a Modern Hopfield episodic buffer.
#[derive(Debug, Clone)]
pub struct AssociativeMemory {
    dim: usize,
    next_id: u32,
    concepts: HashMap<ConceptId, ConceptNode>,
    embedding_data: Vec<f32>,
    /// Compact row-wise symmetric `i8` embeddings (`M44`, `4.16×` smaller than `f32`),
    /// shared zero-copy with `VramMemoryIndex` via `Arc<RwLock<QuantizedEmbeddingSlab>>`.
    quantized_slab: SharedQuantizedSlab,
    /// When `true`, embeddings live strictly in `quantized_slab` and
    /// `embedding_data` (`f32`) is freed to eliminate dense CPU duplication at `100k–500k` scale.
    quantized_storage: bool,
    concept_order: Vec<ConceptId>,
    concept_to_row: HashMap<ConceptId, usize>,
    visual_prototypes: HashMap<ConceptId, Vec<f32>>,
    modality_prototypes: HashMap<(ConceptId, ModalityId), Vec<f32>>,
    merged_into: HashMap<ConceptId, ConceptId>,
    identity_evidence: HashMap<(ConceptId, ConceptId), IdentityEvidence>,
    lexicon: HashMap<(LanguageTag, String), Vec<(ConceptId, f32)>>,
    reverse_lexicon: HashMap<(ConceptId, LanguageTag), Vec<(String, f32)>>,
    canonical_labels: HashMap<(ConceptId, LanguageTag), String>,
    /// Ephemeral decaying per-dialogue lexical priming (`M97`, `R-242`): partner terms outrank
    /// static canonical labels during active dialogue without mutating persisted state.
    lexical_priming: HashMap<(ConceptId, LanguageTag), Vec<(String, f32)>>,
    /// Derived O(1) fallback label index (any bound language) for `label_for`; rebuilt on load.
    any_label_index: HashMap<ConceptId, String>,
    exceptions: HashMap<(LanguageTag, String), String>,
    synapses: Vec<Vec<(ConceptId, f32)>>,
    episodes: VecDeque<EpisodicTrace>,
    max_episodes: usize,
    location_anchor: Vec<f32>,
    relations: Vec<ConceptRelation>,
    relations_by_subject: HashMap<ConceptId, Vec<usize>>,
    emergent_categories: Vec<EmergentCategory>,
    next_category_id: u32,
    saved_frames: VecDeque<SavedFrameContext>,
    dirty_embedding_rows: Vec<usize>,
    quarantine: HashMap<ConceptId, QuarantineEntry>,
    free_rows: Vec<usize>,
    pending_sense_clusters: PendingSenseClusterMap,
    last_observed_epoch: u64,
    last_observed_unix_secs: u64,
    change_tracker: MemoryChangeTracker,
    dirty_vram_modality_prototypes: HashSet<(ConceptId, ModalityId)>,
    dirty_vram_modality_removals: HashSet<ModalityId>,
    /// Runtime-only monotonically increasing document counter used for cross-document corroboration.
    document_seq: u64,
    /// Runtime-only spaced counter-evidence accumulator for gradual category reconsolidation (`R-050`).
    /// Maps `concept_id -> { observed_category -> (weighted_evidence, spaced_count, last_epoch) }`.
    category_counter_evidence: HashMap<ConceptId, HashMap<SemanticCategory, (f32, u32, u64)>>,
    /// Durable autobiographical chapters compressed from evicted episodes (`M61`).
    episodic_chapters: Vec<EpisodicChapter>,
    /// Bounded wake-time staging buffer of recently evicted episodes awaiting chapter compression.
    evicted_staging: Vec<EpisodicTrace>,
    next_chapter_id: u64,
    total_evicted_episodes: u64,
    episodic_compression_cfg: EpisodicCompressionConfig,
    /// Transient runtime path to `cold_episodes.cborlog` (rebound automatically on session load/save).
    cold_archive_path: Option<PathBuf>,
    /// Multi-agent epistemic belief state & speaker trust vigilance (`M62`, CBOR/WAL backwards-compatible).
    epistemic_state: EpistemicWorldState,
    /// Utility-pruned reusable procedural skill library (`M63`, CBOR/WAL backwards-compatible).
    procedural_skills: ProceduralSkillLibrary,
    /// Data-driven per-language morphology suffixes registered by unsupervised immersion (`M65b`).
    learned_morphology_suffixes: HashMap<LanguageTag, Vec<String>>,
    /// Detached Plane-3 speaker identity memory (`M79`, `AUDIO-1`).
    speaker_memory: SpeakerMemory,
    /// MDL-gated invented relational predicates and property bundles (`M125-6`).
    relational_abstractions: Vec<RelationalAbstraction>,
    /// Unified dual-faced `ConceptProgram` AST library (`M128-1`, CBOR/WAL backwards-compatible).
    concept_programs: ConceptProgramLibrary,
    /// Declarative & sleep-induced cross-lingual derivational suffix bridges (`M137`).
    cross_lingual_suffix_bridges: Vec<CrossLingualSuffixBridge>,
    /// Non-parametric Modern Hopfield step bank + CSLS cohort + Hebbian transition graph (`M129k-2`).
    hopfield_step_bank: HopfieldStepBank,
}

impl AssociativeMemory {
    /// Creates an empty [`AssociativeMemory`] with embedding dimension `dim`.
    pub fn new(dim: usize) -> Self {
        let location_anchor = deterministic_unit_vec(stable_hash(b"category:Location"), dim);
        Self {
            dim,
            next_id: 1,
            concepts: HashMap::new(),
            embedding_data: Vec::new(),
            quantized_slab: SharedQuantizedSlab::default(),
            quantized_storage: false,
            concept_order: Vec::new(),
            concept_to_row: HashMap::new(),
            visual_prototypes: HashMap::new(),
            modality_prototypes: HashMap::new(),
            merged_into: HashMap::new(),
            identity_evidence: HashMap::new(),
            lexicon: HashMap::new(),
            reverse_lexicon: HashMap::new(),
            canonical_labels: HashMap::new(),
            lexical_priming: HashMap::new(),
            any_label_index: HashMap::new(),
            exceptions: HashMap::new(),
            synapses: Vec::new(),
            episodes: VecDeque::new(),
            max_episodes: 1024,
            location_anchor,
            relations: Vec::new(),
            relations_by_subject: HashMap::new(),
            emergent_categories: Vec::new(),
            next_category_id: 1,
            saved_frames: VecDeque::new(),
            dirty_embedding_rows: Vec::new(),
            quarantine: HashMap::new(),
            free_rows: Vec::new(),
            pending_sense_clusters: HashMap::new(),
            last_observed_epoch: 0,
            last_observed_unix_secs: 0,
            change_tracker: MemoryChangeTracker::default(),
            dirty_vram_modality_prototypes: HashSet::new(),
            dirty_vram_modality_removals: HashSet::new(),
            document_seq: 0,
            category_counter_evidence: HashMap::new(),
            episodic_chapters: Vec::new(),
            evicted_staging: Vec::new(),
            next_chapter_id: 1,
            total_evicted_episodes: 0,
            episodic_compression_cfg: EpisodicCompressionConfig::default(),
            cold_archive_path: None,
            epistemic_state: EpistemicWorldState::default(),
            procedural_skills: ProceduralSkillLibrary::default(),
            learned_morphology_suffixes: HashMap::new(),
            speaker_memory: SpeakerMemory::default(),
            relational_abstractions: Vec::new(),
            concept_programs: ConceptProgramLibrary::default(),
            cross_lingual_suffix_bridges: Vec::new(),
            hopfield_step_bank: HopfieldStepBank {
                dim,
                ..HopfieldStepBank::default()
            },
        }
    }

    /// Registers data-driven morphology suffixes for `lang` (sorted longest-first, `M65b`).
    pub fn register_morphology_suffixes(&mut self, lang: LanguageTag, suffixes: &[String]) {
        let mut clean: Vec<String> = Vec::new();
        for s in suffixes {
            let trimmed = s.trim().to_lowercase();
            if !trimmed.is_empty() && !clean.contains(&trimmed) {
                clean.push(trimmed);
            }
        }
        clean.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        if clean.is_empty() {
            self.learned_morphology_suffixes.remove(&lang);
        } else {
            self.learned_morphology_suffixes.insert(lang, clean);
        }
    }

    /// Returns registered data-driven morphology suffixes for `lang` (`M65b`).
    pub fn learned_morphology_suffixes(&self, lang: &LanguageTag) -> &[String] {
        self.learned_morphology_suffixes
            .get(lang)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Returns all `(surface, hits)` lexicon entries bound under `lang` (`M137`).
    pub fn lexicon_entries_for_lang(&self, lang: &LanguageTag) -> Vec<(&str, &[(ConceptId, f32)])> {
        self.lexicon
            .iter()
            .filter_map(|((l, surf), hits)| {
                if l == lang {
                    Some((surf.as_str(), hits.as_slice()))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Returns all grounded languages present in canonical labels or non-provisional lexicon
    /// entries (`"en"` first if present).
    pub fn grounded_languages(&self) -> Vec<LanguageTag> {
        let mut langs: Vec<LanguageTag> = Vec::new();
        for (_, lang) in self.canonical_labels.keys() {
            if !langs.contains(lang) {
                langs.push(lang.clone());
            }
        }
        for (cid, lang) in self.reverse_lexicon.keys() {
            if !langs.contains(lang)
                && self
                    .concepts
                    .get(cid)
                    .is_some_and(|n| !n.provisional && !n.nameless)
            {
                langs.push(lang.clone());
            }
        }
        langs.sort_by(|a, b| {
            let a_en = a.as_str() == "en";
            let b_en = b.as_str() == "en";
            b_en.cmp(&a_en).then_with(|| a.as_str().cmp(b.as_str()))
        });
        langs
    }

    fn lemma_candidates_with_pos(
        &self,
        lang: &LanguageTag,
        norm: &str,
    ) -> Vec<(String, Option<PartOfSpeech>)> {
        let mut candidates = if lang.as_str() == "en" {
            english_lemma_candidates_with_pos(norm)
        } else if lang.as_str() == "pt" {
            portuguese_lemma_candidates_with_pos(norm)
        } else {
            Vec::new()
        };
        if let Some(suffixes) = self.learned_morphology_suffixes.get(lang) {
            for suf in suffixes {
                if let Some(stem) = norm.strip_suffix(suf.as_str()) {
                    if stem.chars().count() >= 3
                        && !candidates.iter().any(|(c, _)| c == stem)
                    {
                        candidates.push((stem.to_string(), None));
                    }
                }
            }
        }
        candidates
    }

    /// Returns a read-only reference to the reusable [`ProceduralSkillLibrary`] (`M63`).
    pub fn procedural_skills(&self) -> &ProceduralSkillLibrary {
        &self.procedural_skills
    }

    /// Returns a mutable reference to the reusable [`ProceduralSkillLibrary`] (`M63`).
    pub fn procedural_skills_mut(&mut self) -> &mut ProceduralSkillLibrary {
        self.change_tracker.procedural_skills_dirty = true;
        &mut self.procedural_skills
    }

    /// Runs Sleep-time Wake-Sleep MDL compression with trace rewriting and `ConceptId`
    /// reification, followed by `Minton (1990)` low-utility pruning (`M125-5`).
    ///
    /// Drains `wake_trace_buffer`, mints nameless abstraction `ConceptId`s for accepted skills,
    /// retains partially-compressed traces (`len >= 2`) for higher-order compression on later
    /// sleeps, and returns `(admitted_skill_ids, pruned_count)`.
    pub fn consolidate_procedural_skills_mdl(&mut self, epoch: u64) -> (Vec<u64>, usize) {
        let mut lib = std::mem::take(&mut self.procedural_skills);
        let mut traces: Vec<Vec<neuroaxis_core::GroundedActionStep>> =
            lib.wake_trace_buffer.drain(..).collect();
        let admitted = lib.extract_common_subskills_mdl(&mut traces, epoch, |children| {
            self.mint_abstraction_concept(children, None, epoch).ok()
        });
        for tr in traces {
            if tr.len() >= 2 {
                let _ = lib.record_wake_trace(tr, false);
            }
        }
        let pruned = lib.prune_low_utility_in_sleep(epoch, 200);
        self.procedural_skills = lib;
        self.refresh_skill_effect_delta_vecs();
        self.change_tracker.procedural_skills_dirty = true;
        (admitted, pruned)
    }

    /// Mints a first-class nameless abstraction concept composing `child_concepts` (`M125-4`).
    ///
    /// Attaches `DependsOn` and `Holonym` edges (confirmed `RelationSource::HumanDirect`) plus
    /// bidirectional associative synapses so the concept can unfold in `ThoughtIR` and later be
    /// bound to any human-taught name via [`Self::bind_lexeme_hebbian`]. Not placed in quarantine
    /// so sleep does not expire an MDL-verified abstraction.
    pub fn mint_abstraction_concept(
        &mut self,
        child_concepts: &[ConceptId],
        compositional_vec: Option<&[f32]>,
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        let mut emb = if let Some(v) = compositional_vec {
            if v.len() != self.dim {
                return Err(MemoryError::DimensionMismatch {
                    expected: self.dim,
                    actual: v.len(),
                });
            }
            l2_normalize(v)
        } else {
            vec![0.0; self.dim]
        };

        if l2_norm(&emb) <= 1e-4 {
            let mut sum = vec![0.0f32; self.dim];
            let mut seen_emb = HashSet::new();
            let mut count = 0usize;
            for &raw_child in child_concepts {
                let child = self.canonical_id(raw_child);
                if !seen_emb.insert(child) {
                    continue;
                }
                if let Some(child_emb) = self.concept_embedding(child) {
                    if child_emb.len() == self.dim {
                        for (s, &v) in sum.iter_mut().zip(child_emb.iter()) {
                            *s += v;
                        }
                        count += 1;
                    }
                }
            }
            if count > 0 {
                emb = l2_normalize(&sum);
            }
        }

        if l2_norm(&emb) <= 1e-4 {
            let mut seed = (self.concepts.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ epoch.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            for &c in child_concepts {
                seed = seed.rotate_left(7) ^ (c.0 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            }
            emb = neuroaxis_core::deterministic_unit_vec(seed, self.dim);
        }

        let new_id = self.insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Unknown,
            None,
            emb,
            None,
            epoch,
        )?;
        if let Some(node) = self.concepts.get_mut(&new_id) {
            node.nameless = true;
        }
        self.change_tracker.dirty_concepts.insert(new_id);

        let mut seen = HashSet::new();
        for &raw_child in child_concepts {
            let child = self.canonical_id(raw_child);
            if child == new_id || !self.concepts.contains_key(&child) || !seen.insert(child) {
                continue;
            }
            self.learn_relation_with_source(
                new_id,
                SemanticRelationKind::DependsOn,
                child,
                0.0,
                epoch,
                RelationSource::HumanDirect,
            );
            self.learn_relation_with_source(
                new_id,
                SemanticRelationKind::Holonym,
                child,
                0.0,
                epoch,
                RelationSource::HumanDirect,
            );
            self.add_synapse(new_id, child, 0.45);
            self.add_synapse(child, new_id, 0.35);
        }
        Ok(new_id)
    }

    /// Reifies a [`ProceduralSkill`] into a first-class nameless `ConceptId` in this memory
    /// (`M125-4`), returning the existing `concept_id` if already bound.
    /// Also computes and stores the skill's `512d` effect-delta recognition vector (`M125-6`).
    pub fn reify_procedural_skill(
        &mut self,
        skill_id: u64,
        compositional_vec: Option<&[f32]>,
        epoch: u64,
    ) -> Result<Option<ConceptId>, MemoryError> {
        let Some(skill) = self.procedural_skills.skill_by_id(skill_id).cloned() else {
            return Ok(None);
        };
        let effect_delta = self.compute_skill_effect_delta_vec(&skill);
        if let Some(existing) = skill.concept_id {
            if let Some(sk_mut) = self
                .procedural_skills
                .skills
                .iter_mut()
                .find(|s| s.id == skill_id)
            {
                if sk_mut.effect_delta_vec.len() != self.dim {
                    sk_mut.effect_delta_vec = effect_delta;
                }
            }
            return Ok(Some(existing));
        }
        let children: Vec<ConceptId> = skill.steps.iter().map(|s| s.action_kind).collect();
        let cid = self.mint_abstraction_concept(&children, compositional_vec, epoch)?;
        let _ = self.procedural_skills.bind_skill_concept(skill_id, cid);
        if let Some(sk_mut) = self
            .procedural_skills
            .skills
            .iter_mut()
            .find(|s| s.id == skill_id)
        {
            sk_mut.effect_delta_vec = effect_delta;
        }
        self.change_tracker.procedural_skills_dirty = true;
        Ok(Some(cid))
    }

    /// Computes a `dim`-dimensional normalized effect-delta embedding for a [`ProceduralSkill`]
    /// from its `add_effects`, `del_effects`, and precondition-only predicates (`M125-6`).
    /// Uses `AssociativeMemory`'s concept embeddings (quantized `i8` slab when active) and
    /// falls back to a deterministic unit vector for unregistered predicate IDs.
    pub fn compute_skill_effect_delta_vec(&self, skill: &ProceduralSkill) -> Vec<f32> {
        let mut acc = vec![0.0f32; self.dim];
        let mut seen_add = HashSet::new();
        let mut seen_del = HashSet::new();
        let mut seen_pre = HashSet::new();

        let add_scaled = |acc: &mut [f32], pred: ConceptId, scale: f32| {
            let canon = self.canonical_id(pred);
            if let Some(emb) = self.concept_embedding(canon) {
                if emb.len() == self.dim {
                    for (a, &e) in acc.iter_mut().zip(emb.iter()) {
                        *a += e * scale;
                    }
                    return;
                }
            }
            let fallback = deterministic_unit_vec((pred.0 as u64) ^ 0x51A7_E125_0001, self.dim);
            for (a, &e) in acc.iter_mut().zip(fallback.iter()) {
                *a += e * scale;
            }
        };

        for atom in &skill.add_effects {
            if seen_add.insert(atom.predicate) {
                add_scaled(&mut acc, atom.predicate, 1.0);
            }
        }
        for atom in &skill.del_effects {
            if seen_del.insert(atom.predicate) {
                add_scaled(&mut acc, atom.predicate, -1.0);
            }
        }
        for atom in &skill.preconditions {
            if !seen_del.contains(&atom.predicate) && seen_pre.insert(atom.predicate) {
                add_scaled(&mut acc, atom.predicate, -0.5);
            }
        }

        l2_normalize(&acc)
    }

    /// Refreshes `effect_delta_vec` for every skill whose vector is missing or wrong dimension (`M125-6`).
    pub fn refresh_skill_effect_delta_vecs(&mut self) {
        let updates: Vec<(usize, Vec<f32>)> = self
            .procedural_skills
            .skills
            .iter()
            .enumerate()
            .filter(|(_, sk)| sk.effect_delta_vec.len() != self.dim)
            .map(|(i, sk)| (i, self.compute_skill_effect_delta_vec(sk)))
            .collect();
        let had_updates = !updates.is_empty();
        for (i, vec) in updates {
            if let Some(sk) = self.procedural_skills.skills.get_mut(i) {
                sk.effect_delta_vec = vec;
            }
        }
        if had_updates {
            self.change_tracker.procedural_skills_dirty = true;
        }
    }

    /// Returns all invented [`RelationalAbstraction`]s (`M125-6`).
    pub fn relational_abstractions(&self) -> &[RelationalAbstraction] {
        &self.relational_abstractions
    }

    /// Finds an invented [`RelationalAbstraction`] by its minted `ConceptId` (`M125-6`).
    pub fn relational_abstraction_by_concept_id(
        &self,
        cid: ConceptId,
    ) -> Option<&RelationalAbstraction> {
        let canon = self.canonical_id(cid);
        self.relational_abstractions
            .iter()
            .find(|a| self.canonical_id(a.concept_id) == canon)
    }

    /// Registers a newly invented [`RelationalAbstraction`], deduplicating by `motif` and `concept_id` (`M125-6`).
    pub fn register_relational_abstraction(&mut self, abs: RelationalAbstraction) -> bool {
        let canon = self.canonical_id(abs.concept_id);
        let duplicate = self
            .relational_abstractions
            .iter()
            .any(|existing| existing.motif == abs.motif || self.canonical_id(existing.concept_id) == canon);
        if duplicate {
            return false;
        }
        self.relational_abstractions.push(abs);
        self.change_tracker.relational_abstractions_dirty = true;
        true
    }

    /// Replaces the full list of invented [`RelationalAbstraction`]s (used for atomic sleep rollback).
    pub fn set_relational_abstractions(&mut self, abs: Vec<RelationalAbstraction>) {
        self.relational_abstractions = abs;
        self.change_tracker.relational_abstractions_dirty = true;
    }

    /// Read-only view of the `M129k-2` Modern Hopfield step bank & Hebbian operator graph.
    pub fn hopfield_step_bank(&self) -> &HopfieldStepBank {
        &self.hopfield_step_bank
    }

    /// Removes `M67`-quarantined Dream exemplars while keeping verified Wake exemplars intact.
    pub fn clear_hopfield_dream_exemplars(&mut self) {
        let bank = &mut self.hopfield_step_bank;
        let dim = bank.dim;
        if dim == 0 || bank.scales.is_empty() {
            return;
        }
        let n = bank.scales.len();
        let mut new_keys = Vec::new();
        let mut new_scales = Vec::new();
        let mut new_prev = Vec::new();
        let mut new_next = Vec::new();
        let mut new_w = Vec::new();
        let mut new_img = Vec::new();
        let mut new_rk = Vec::new();
        let mut counts: HashMap<ConceptId, u32> = HashMap::new();
        let mut total = 0u64;
        for i in 0..n {
            if bank.is_imagination.get(i).copied().unwrap_or(false) {
                continue;
            }
            let s = i * dim;
            let e = s + dim;
            if e <= bank.keys_i8.len() {
                new_keys.extend_from_slice(&bank.keys_i8[s..e]);
                new_scales.push(bank.scales[i]);
                new_prev.push(bank.prev_ops[i]);
                let nx = bank.next_ops[i];
                new_next.push(nx);
                new_w.push(bank.weights[i]);
                new_img.push(false);
                if let Some(&rk) = bank.csls_exemplar_rk.get(i) {
                    new_rk.push(rk);
                }
                *counts.entry(ConceptId(nx)).or_insert(0) += 1;
                total = total.saturating_add(1);
            }
        }
        bank.keys_i8 = new_keys;
        bank.scales = new_scales;
        bank.prev_ops = new_prev;
        bank.next_ops = new_next;
        bank.weights = new_w;
        bank.is_imagination = new_img;
        bank.csls_exemplar_rk = new_rk;
        let mut cc: Vec<(ConceptId, u32)> = counts.into_iter().collect();
        cc.sort_by_key(|&(c, _)| c);
        bank.concept_counts = cc;
        bank.total_steps = total;
    }

    /// Accumulates an empirical `dim`-vector effect-delta prototype for operator/skill `cid`,
    /// replacing dummy seeded embeddings via `set_concept_embedding` and caching its symmetric
    /// `i8` row inside [`HopfieldStepBank`] for fast `dot_i16_i8` CSLS slab scoring.
    pub fn update_operator_prototype(
        &mut self,
        cid: ConceptId,
        effect_vec: &[f32],
        weight: f32,
    ) {
        let dim = self.dim;
        if dim == 0 || effect_vec.len() != dim || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let norm_eff = l2_normalize(effect_vec);
        if l2_norm(&norm_eff) <= 1e-6 {
            return;
        }
        self.hopfield_step_bank.dim = dim;

        let proto_pos = self
            .hopfield_step_bank
            .proto_cids
            .iter()
            .position(|&c| c == cid);
        let acc_pos = self
            .hopfield_step_bank
            .proto_acc
            .iter()
            .position(|(c, _, _)| *c == cid);
        let proto_f32 = match acc_pos {
            Some(i) => {
                let entry = &mut self.hopfield_step_bank.proto_acc[i];
                for (dst, &src) in entry.1.iter_mut().zip(norm_eff.iter()) {
                    *dst += weight * src;
                }
                entry.2 += weight;
                l2_normalize(&entry.1)
            }
            None => {
                let mut init = vec![0.0f32; dim];
                if let Some(pi) = proto_pos {
                    let s = pi * dim;
                    let e = s + dim;
                    if e <= self.hopfield_step_bank.proto_rows_i8.len() {
                        let scale = self.hopfield_step_bank.proto_scales[pi];
                        dequantize_row_i8(
                            &self.hopfield_step_bank.proto_rows_i8[s..e],
                            scale,
                            &mut init,
                        );
                    }
                }
                for (dst, &src) in init.iter_mut().zip(norm_eff.iter()) {
                    *dst += weight * src;
                }
                let out = l2_normalize(&init);
                self.hopfield_step_bank.proto_acc.push((cid, init, weight));
                out
            }
        };
        if l2_norm(&proto_f32) <= 1e-6 {
            return;
        }
        let _ = self.set_concept_embedding(cid, proto_f32.clone());
        match proto_pos {
            Some(pi) => {
                let s = pi * dim;
                let e = s + dim;
                if e <= self.hopfield_step_bank.proto_rows_i8.len() {
                    let scale = quantize_row_i8(
                        &proto_f32,
                        &mut self.hopfield_step_bank.proto_rows_i8[s..e],
                    );
                    self.hopfield_step_bank.proto_scales[pi] = scale;
                }
            }
            None => {
                let mut qrow = vec![0i8; dim];
                let scale = quantize_row_i8(&proto_f32, &mut qrow);
                self.hopfield_step_bank.proto_cids.push(cid);
                self.hopfield_step_bank
                    .proto_rows_i8
                    .extend_from_slice(&qrow);
                self.hopfield_step_bank.proto_scales.push(scale);
            }
        }
    }

    /// Directly sets a concept's quantized operator prototype vector (overwriting any prior
    /// accumulator). Used by unit tests and deterministic prototype resets.
    pub fn set_operator_prototype(&mut self, cid: ConceptId, effect_vec: &[f32]) {
        let dim = self.dim;
        if dim == 0 || effect_vec.len() != dim {
            return;
        }
        let proto_f32 = l2_normalize(effect_vec);
        if l2_norm(&proto_f32) <= 1e-6 {
            return;
        }
        self.hopfield_step_bank.dim = dim;
        if let Some(i) = self
            .hopfield_step_bank
            .proto_acc
            .iter()
            .position(|(c, _, _)| *c == cid)
        {
            self.hopfield_step_bank.proto_acc[i].1 = proto_f32.clone();
            self.hopfield_step_bank.proto_acc[i].2 = 1.0;
        } else {
            self.hopfield_step_bank
                .proto_acc
                .push((cid, proto_f32.clone(), 1.0));
        }
        let _ = self.set_concept_embedding(cid, proto_f32.clone());
        match self
            .hopfield_step_bank
            .proto_cids
            .iter()
            .position(|&c| c == cid)
        {
            Some(pi) => {
                let s = pi * dim;
                let e = s + dim;
                if e <= self.hopfield_step_bank.proto_rows_i8.len() {
                    let scale = quantize_row_i8(
                        &proto_f32,
                        &mut self.hopfield_step_bank.proto_rows_i8[s..e],
                    );
                    self.hopfield_step_bank.proto_scales[pi] = scale;
                }
            }
            None => {
                let mut qrow = vec![0i8; dim];
                let scale = quantize_row_i8(&proto_f32, &mut qrow);
                self.hopfield_step_bank.proto_cids.push(cid);
                self.hopfield_step_bank
                    .proto_rows_i8
                    .extend_from_slice(&qrow);
                self.hopfield_step_bank.proto_scales.push(scale);
            }
        }
    }

    /// Stores a verified Wake or `M67`-quarantined Dream step transition exemplar
    /// `(q_512d(S_t -> Goal), prev_op, next_op)` in [`HopfieldStepBank`].
    ///
    /// **M67 Invariant:** `is_imagination == true` NEVER touches `episodes`, `relations`,
    /// `synapses`, or `concept_programs.wake_traces`.
    pub fn record_hopfield_step(
        &mut self,
        query_vec: &[f32],
        prev_op: Option<ConceptId>,
        next_op: ConceptId,
        weight: f32,
        is_imagination: bool,
    ) {
        let dim = self.dim;
        if dim == 0 || query_vec.len() != dim || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let qn = l2_normalize(query_vec);
        if l2_norm(&qn) <= 1e-6 {
            return;
        }
        let bank = &mut self.hopfield_step_bank;
        bank.dim = dim;

        // Separate deterministic capacity caps so Dream exemplars can never evict Wake exemplars.
        let current_kind = bank
            .is_imagination
            .iter()
            .filter(|&&b| b == is_imagination)
            .count();
        let cap = if is_imagination {
            HOPFIELD_MAX_DREAM_EXEMPLARS
        } else {
            HOPFIELD_MAX_WAKE_EXEMPLARS
        };
        if current_kind >= cap {
            if let Some(evict_idx) = bank.is_imagination.iter().position(|&b| b == is_imagination) {
                let s = evict_idx * dim;
                let e = s + dim;
                if e <= bank.keys_i8.len() {
                    bank.keys_i8.drain(s..e);
                }
                bank.scales.remove(evict_idx);
                bank.prev_ops.remove(evict_idx);
                let evicted_next = ConceptId(bank.next_ops.remove(evict_idx));
                bank.weights.remove(evict_idx);
                bank.is_imagination.remove(evict_idx);
                if evict_idx < bank.csls_exemplar_rk.len() {
                    bank.csls_exemplar_rk.remove(evict_idx);
                }
                if let Ok(ci) = bank
                    .concept_counts
                    .binary_search_by_key(&evicted_next, |&(c, _)| c)
                {
                    bank.concept_counts[ci].1 = bank.concept_counts[ci].1.saturating_sub(1);
                }
                bank.total_steps = bank.total_steps.saturating_sub(1);
            }
        }

        let mut qrow = vec![0i8; dim];
        let scale = quantize_row_i8(&qn, &mut qrow);
        bank.keys_i8.extend_from_slice(&qrow);
        bank.scales.push(scale);
        bank.prev_ops.push(prev_op.map(|c| c.0).unwrap_or(0));
        bank.next_ops.push(next_op.0);
        bank.weights.push(weight);
        bank.is_imagination.push(is_imagination);
        bank.csls_exemplar_rk.push(0.0);
        bank.inc_concept_count(next_op);
    }

    /// Strengthens directed Hebbian transition `prev_op -> next_op`. When `!is_imagination`,
    /// also strengthens the main associative synapse and records a typed
    /// [`SemanticRelationKind::Precedes`] relation (`M129k-2`, `R-365`, `M67` quarantine).
    pub fn strengthen_operator_transition(
        &mut self,
        prev_op: ConceptId,
        next_op: ConceptId,
        weight: f32,
        epoch: u64,
        is_imagination: bool,
    ) {
        if prev_op == next_op || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        self.hopfield_step_bank
            .add_transition(prev_op, next_op, weight);
        if !is_imagination {
            self.strengthen_hebbian(&[(prev_op, 1.0), (next_op, 1.0)], 0.15, 0.0);
            let _ = self.learn_relation_with_source(
                prev_op,
                SemanticRelationKind::Precedes,
                next_op,
                0.85,
                epoch,
                RelationSource::HumanDirect,
            );
        }
    }

    /// Recomputes deterministic CSLS local cohort radii `r_K(c)` and `r_K(e)` (`R-366`, `R-142`,
    /// `R-228`) over up to `B = 128` evenly strided reference queries using `dot_i16_i8`.
    pub fn rebuild_hopfield_csls_cohorts(&mut self, k: usize) {
        let bank = &mut self.hopfield_step_bank;
        let dim = bank.dim;
        let k_eff = k.max(1);
        if dim == 0 {
            return;
        }
        let n_ex = bank.scales.len();
        let n_pr = bank.proto_cids.len();

        let max_refs = 128usize;
        let mut ref_q: Vec<(Vec<i16>, f32, Option<ConceptId>)> = Vec::new();
        let mut fbuf = vec![0.0f32; dim];
        if n_ex > 0 {
            let n_refs = n_ex.min(max_refs);
            for ri in 0..n_refs {
                let idx = (ri * n_ex) / n_refs;
                let s = idx * dim;
                let e = s + dim;
                if e <= bank.keys_i8.len() {
                    dequantize_row_i8(&bank.keys_i8[s..e], bank.scales[idx], &mut fbuf);
                    let mut q16 = vec![0i16; dim];
                    let qs = quantize_row_i16(&fbuf, &mut q16);
                    let rcid = bank.next_ops.get(idx).copied().map(ConceptId);
                    ref_q.push((q16, qs, rcid));
                }
            }
        } else if n_pr > 0 {
            let n_refs = n_pr.min(max_refs);
            for ri in 0..n_refs {
                let idx = (ri * n_pr) / n_refs;
                let s = idx * dim;
                let e = s + dim;
                if e <= bank.proto_rows_i8.len() {
                    dequantize_row_i8(&bank.proto_rows_i8[s..e], bank.proto_scales[idx], &mut fbuf);
                    let mut q16 = vec![0i16; dim];
                    let qs = quantize_row_i16(&fbuf, &mut q16);
                    let rcid = bank.proto_cids.get(idx).copied();
                    ref_q.push((q16, qs, rcid));
                }
            }
        }

        let topk_mean = |vals: &mut Vec<f32>| -> f32 {
            if vals.is_empty() {
                return 0.0;
            }
            let take = k_eff.min(vals.len());
            vals.sort_by(|a, b| b.total_cmp(a));
            let sum: f32 = vals[..take].iter().sum();
            sum / take as f32
        };

        let mut sims = Vec::with_capacity(ref_q.len());
        let mut concept_rk: Vec<(ConceptId, f32)> = Vec::with_capacity(n_pr);
        for pi in 0..n_pr {
            let s = pi * dim;
            let e = s + dim;
            if e > bank.proto_rows_i8.len() {
                break;
            }
            let cid = bank.proto_cids[pi];
            sims.clear();
            let row = &bank.proto_rows_i8[s..e];
            let ps = bank.proto_scales[pi];
            for (q16, qs, rcid) in &ref_q {
                if *rcid == Some(cid) {
                    continue;
                }
                let sim = dot_i16_i8(q16, *qs, row, ps);
                if n_ex == 0 && sim > 0.9999 {
                    continue;
                }
                sims.push(sim);
            }
            if sims.is_empty() {
                for (q16, qs, _) in &ref_q {
                    sims.push(dot_i16_i8(q16, *qs, row, ps));
                }
            }
            concept_rk.push((cid, topk_mean(&mut sims)));
        }
        concept_rk.sort_by_key(|&(c, _)| c);
        bank.csls_concept_rk = concept_rk;

        let mut exemplar_rk = vec![0.0f32; n_ex];
        for (ei, rk_out) in exemplar_rk.iter_mut().enumerate() {
            let s = ei * dim;
            let e = s + dim;
            if e > bank.keys_i8.len() {
                break;
            }
            let ecid = bank.next_ops.get(ei).copied().map(ConceptId);
            sims.clear();
            let row = &bank.keys_i8[s..e];
            let es = bank.scales[ei];
            for (q16, qs, rcid) in &ref_q {
                if ecid.is_some() && *rcid == ecid {
                    continue;
                }
                sims.push(dot_i16_i8(q16, *qs, row, es));
            }
            if sims.is_empty() {
                for (q16, qs, _) in &ref_q {
                    sims.push(dot_i16_i8(q16, *qs, row, es));
                }
            }
            *rk_out = topk_mean(&mut sims);
        }
        bank.csls_exemplar_rk = exemplar_rk;

        // M141: Leave-self-out CSLS cohort radii for episodic Wake `ConceptExpr` cases (`R-366`).
        let n_ep = bank.episode_scales.len();
        let mut ep_rk = vec![0.0f32; n_ep];
        if n_ep > 0 {
            let mut ep_refs: Vec<(Vec<i16>, f32, usize)> = Vec::with_capacity(n_ep.min(max_refs));
            let n_ep_refs = n_ep.min(max_refs);
            for ri in 0..n_ep_refs {
                let idx = (ri * n_ep) / n_ep_refs;
                let s = idx * dim;
                let e = s + dim;
                if e <= bank.episode_keys_i8.len() {
                    dequantize_row_i8(&bank.episode_keys_i8[s..e], bank.episode_scales[idx], &mut fbuf);
                    let mut q16 = vec![0i16; dim];
                    let qs = quantize_row_i16(&fbuf, &mut q16);
                    ep_refs.push((q16, qs, idx));
                }
            }
            for (ei, rk_out) in ep_rk.iter_mut().enumerate() {
                let s = ei * dim;
                let e = s + dim;
                if e > bank.episode_keys_i8.len() {
                    break;
                }
                sims.clear();
                let row = &bank.episode_keys_i8[s..e];
                let es = bank.episode_scales[ei];
                for (q16, qs, ridx) in &ep_refs {
                    if *ridx == ei {
                        continue;
                    }
                    sims.push(dot_i16_i8(q16, *qs, row, es));
                }
                for (q16, qs, _) in &ref_q {
                    sims.push(dot_i16_i8(q16, *qs, row, es));
                }
                *rk_out = topk_mean(&mut sims);
            }
        }
        bank.episode_csls_rk = ep_rk;
    }

    /// Stores a verified real Wake `ConceptExpr` case keyed by its `512d` Object-File Pure-Delta
    /// vector (`M141-2`, `R-363`, `R-371`, `R-372`).
    ///
    /// **M67 Invariant:** Strictly ignores `is_imagination == true` so synthetic dreams never
    /// contaminate episodic Wake cases.
    pub fn record_hopfield_episode(
        &mut self,
        query_vec: &[f32],
        expr: ConceptExpr,
        weight: f32,
        is_imagination: bool,
    ) {
        let dim = self.dim;
        if is_imagination || dim == 0 || query_vec.len() != dim || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let qn = l2_normalize(query_vec);
        if l2_norm(&qn) <= 1e-6 {
            return;
        }
        let bank = &mut self.hopfield_step_bank;
        bank.dim = dim;

        let sig = expr.canonical_signature(0);
        let mut q16_stack = [0i16; 512];
        let mut q16_heap: Vec<i16>;
        let (q16, q_scale): (&[i16], f32) = if dim <= 512 {
            let qs = quantize_row_i16(&qn, &mut q16_stack[..dim]);
            (&q16_stack[..dim], qs)
        } else {
            q16_heap = vec![0i16; dim];
            let qs = quantize_row_i16(&qn, &mut q16_heap);
            (&q16_heap[..dim], qs)
        };
        let n_ep = bank.episode_scales.len();
        for i in 0..n_ep {
            let s = i * dim;
            let e = s + dim;
            if e <= bank.episode_keys_i8.len()
                && bank.episode_exprs.get(i).is_some_and(|ex| ex.canonical_signature(0) == sig)
            {
                let sim = dot_i16_i8(q16, q_scale, &bank.episode_keys_i8[s..e], bank.episode_scales[i]);
                if sim > 0.992 {
                    if let Some(w) = bank.episode_weights.get_mut(i) {
                        *w = (*w).max(weight);
                    }
                    return;
                }
            }
        }
        if n_ep >= HOPFIELD_MAX_WAKE_EPISODES {
            if dim <= bank.episode_keys_i8.len() {
                bank.episode_keys_i8.drain(0..dim);
            }
            bank.episode_scales.remove(0);
            bank.episode_exprs.remove(0);
            bank.episode_weights.remove(0);
            if !bank.episode_csls_rk.is_empty() {
                bank.episode_csls_rk.remove(0);
            }
        }
        let mut qrow = vec![0i8; dim];
        let scale = quantize_row_i8(&qn, &mut qrow);
        bank.episode_keys_i8.extend_from_slice(&qrow);
        bank.episode_scales.push(scale);
        bank.episode_exprs.push(expr);
        bank.episode_weights.push(weight);
        bank.episode_csls_rk.push(0.0);
    }

    /// Retrieves top-K Wake episodic `ConceptExpr` cases matching `query_vec` via quantized
    /// `dot_i16_i8` with optional CSLS hubness suppression (`M141-2`, `R-363`, `R-366`, `R-372`).
    /// Returns `(expr, rank_score, raw_cosine)` sorted deterministically descending.
    pub fn retrieve_hopfield_episodes(
        &self,
        query_vec: &[f32],
        use_csls: bool,
        top_k: usize,
    ) -> Vec<(ConceptExpr, f32, f32)> {
        let bank = &self.hopfield_step_bank;
        let dim = self.dim;
        let n_ep = bank.episode_scales.len();
        if dim == 0 || query_vec.len() != dim || n_ep == 0 || top_k == 0 {
            return Vec::new();
        }
        let qn = l2_normalize(query_vec);
        if l2_norm(&qn) <= 1e-6 {
            return Vec::new();
        }
        let mut q16_stack = [0i16; 512];
        let mut q16_heap: Vec<i16>;
        let (q16, q_scale): (&[i16], f32) = if dim <= 512 {
            let qs = quantize_row_i16(&qn, &mut q16_stack[..dim]);
            (&q16_stack[..dim], qs)
        } else {
            q16_heap = vec![0i16; dim];
            let qs = quantize_row_i16(&qn, &mut q16_heap);
            (&q16_heap[..dim], qs)
        };
        let mut raw_list: Vec<(usize, f32)> = Vec::with_capacity(n_ep);
        let mut top_rk_q: Vec<f32> = Vec::with_capacity(11);
        for i in 0..n_ep {
            let s = i * dim;
            let e = s + dim;
            if e > bank.episode_keys_i8.len() {
                break;
            }
            let raw_sim = dot_i16_i8(q16, q_scale, &bank.episode_keys_i8[s..e], bank.episode_scales[i]);
            raw_list.push((i, raw_sim));
            if top_rk_q.len() < 10 || raw_sim > top_rk_q[top_rk_q.len() - 1] {
                let pos = top_rk_q.partition_point(|&v| v > raw_sim);
                top_rk_q.insert(pos, raw_sim);
                if top_rk_q.len() > 10 {
                    top_rk_q.pop();
                }
            }
        }
        let rk_q = if top_rk_q.is_empty() {
            0.0
        } else {
            top_rk_q.iter().sum::<f32>() / top_rk_q.len() as f32
        };
        let mut scored: Vec<(f32, f32, String, usize)> = Vec::with_capacity(raw_list.len());
        for (i, raw_sim) in raw_list {
            let rk_e = if use_csls {
                bank.episode_csls_rk.get(i).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let score = if use_csls {
                2.0 * raw_sim - 0.5 * rk_e - 0.5 * rk_q
            } else {
                raw_sim
            };
            if let Some(ex) = bank.episode_exprs.get(i) {
                scored.push((score, raw_sim, ex.canonical_signature(0), i));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut out = Vec::with_capacity(top_k);
        let mut seen_sigs: HashSet<String> = HashSet::new();
        for (sc, raw_sim, sig, i) in scored {
            if out.len() >= top_k {
                break;
            }
            if seen_sigs.insert(sig) {
                if let Some(ex) = bank.episode_exprs.get(i) {
                    out.push((ex.clone(), sc, raw_sim));
                }
            }
        }
        out
    }

    /// Fast Hopfield Value-to-Go (`[0.0, 1.0]`): estimates how closely residual `(S_t -> Goal)`
    /// matches known 1-step Wake/Dream exemplars in [`HopfieldStepBank`] (`M141-3`, `R-364`).
    pub fn hopfield_value_to_go(&self, query_vec: &[f32], use_csls: bool) -> f32 {
        let bank = &self.hopfield_step_bank;
        let dim = self.dim;
        let n_ex = bank.scales.len();
        if dim == 0 || query_vec.len() != dim || n_ex == 0 {
            return 0.0;
        }
        let qn = l2_normalize(query_vec);
        if l2_norm(&qn) <= 1e-6 {
            return 0.0;
        }
        let mut q16_stack = [0i16; 512];
        let mut q16_heap: Vec<i16>;
        let (q16, q_scale): (&[i16], f32) = if dim <= 512 {
            let qs = quantize_row_i16(&qn, &mut q16_stack[..dim]);
            (&q16_stack[..dim], qs)
        } else {
            q16_heap = vec![0i16; dim];
            let qs = quantize_row_i16(&qn, &mut q16_heap);
            (&q16_heap[..dim], qs)
        };
        let mut top3 = [f32::NEG_INFINITY; 3];
        for i in 0..n_ex {
            let s = i * dim;
            let e = s + dim;
            if e > bank.keys_i8.len() {
                break;
            }
            let raw_sim = dot_i16_i8(q16, q_scale, &bank.keys_i8[s..e], bank.scales[i]);
            let rk_e = if use_csls {
                bank.csls_exemplar_rk.get(i).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            let is_wake = !bank.is_imagination.get(i).copied().unwrap_or(false);
            let sc = raw_sim - 0.35 * rk_e + if is_wake { 0.04 } else { 0.0 };
            if sc > top3[2] {
                top3[2] = sc;
                if top3[2] > top3[1] {
                    top3.swap(1, 2);
                }
                if top3[1] > top3[0] {
                    top3.swap(0, 1);
                }
            }
        }
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for &v in &top3 {
            if v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0.0;
        }
        ((sum / cnt as f32 - 0.25) / 0.55).clamp(0.0, 1.0)
    }

    /// Retrieves context-relevant operators and `Top-K` skills via fused:
    /// 1. `β`-sharpened Modern Hopfield 1-shot step-exemplar attention (`R-363`, `R-364`)
    ///    with `R-334` empirical base-rate log-odds lift,
    /// 2. CSLS-debiased quantized `512d` operator prototype slab similarity (`R-366`, `R-142`),
    /// 3. 2-hop decaying Hebbian + `Precedes` spreading activation from `prev_op` (`R-365`).
    #[allow(clippy::too_many_arguments)]
    pub fn retrieve_hopfield_operators(
        &self,
        query_vec: &[f32],
        prev_op: Option<ConceptId>,
        beta: f32,
        use_csls: bool,
        use_hebbian: bool,
        skill_ids: Option<&HashSet<ConceptId>>,
        top_k_skills: usize,
    ) -> HopfieldRetrievalResult {
        let bank = &self.hopfield_step_bank;
        let dim = self.dim;
        if dim == 0 || query_vec.len() != dim || bank.is_empty() {
            return HopfieldRetrievalResult::default();
        }
        let qn = l2_normalize(query_vec);
        if l2_norm(&qn) <= 1e-6 {
            return HopfieldRetrievalResult::default();
        }

        let mut q16_stack = [0i16; 512];
        let mut q16_heap: Vec<i16>;
        let (q16, q_scale): (&[i16], f32) = if dim <= 512 {
            let qs = quantize_row_i16(&qn, &mut q16_stack[..dim]);
            (&q16_stack[..dim], qs)
        } else {
            q16_heap = vec![0i16; dim];
            let qs = quantize_row_i16(&qn, &mut q16_heap);
            (&q16_heap[..dim], qs)
        };

        let sigmoid = |x: f32| -> f32 { 1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp()) };
        let logit = |p: f32| -> f32 {
            let c = p.clamp(1e-4, 1.0 - 1e-4);
            (c / (1.0 - c)).ln()
        };

        // 1. Exemplar scan (`dot_i16_i8`) with top-K `r_K(q)` and Modern Hopfield β-softmax.
        let n_ex = bank.scales.len();
        let has_ex = n_ex > 0;
        let mut hopfield_scores: HashMap<ConceptId, f32> = HashMap::new();
        let mut has_wake_ex = false;
        let mut wake_top1_raw = f32::NEG_INFINITY;
        let mut wake_op_cids: HashSet<ConceptId> = HashSet::new();
        let mut all_cids: HashSet<ConceptId> = HashSet::new();

        if has_ex {
            let prev_raw = prev_op.map(|c| c.0).unwrap_or(0);
            let mut top_m: Vec<(f32, f32, f32, usize)> = Vec::with_capacity(65);
            for i in 0..n_ex {
                let s = i * dim;
                let e = s + dim;
                if e > bank.keys_i8.len() {
                    break;
                }
                let raw_sim = dot_i16_i8(q16, q_scale, &bank.keys_i8[s..e], bank.scales[i]);
                let is_wake = !bank.is_imagination.get(i).copied().unwrap_or(false);
                if is_wake {
                    has_wake_ex = true;
                    if raw_sim > wake_top1_raw {
                        wake_top1_raw = raw_sim;
                    }
                    if let Some(&nxt) = bank.next_ops.get(i) {
                        wake_op_cids.insert(ConceptId(nxt));
                    }
                }
                let rk_e = if use_csls {
                    bank.csls_exemplar_rk.get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let ctx_bonus = if prev_raw != 0 && bank.prev_ops.get(i).copied() == Some(prev_raw) {
                    0.06
                } else {
                    0.0
                };
                let tilde = if use_csls {
                    raw_sim - 0.5 * rk_e + ctx_bonus
                } else {
                    raw_sim + ctx_bonus
                };
                if top_m.len() < 64 || tilde > top_m[top_m.len() - 1].0 {
                    let pos = top_m.partition_point(|x| x.0 > tilde);
                    top_m.insert(pos, (tilde, raw_sim, rk_e, i));
                    if top_m.len() > 64 {
                        top_m.pop();
                    }
                }
            }
            if !top_m.is_empty() {
                let b_eff = beta.clamp(0.5, 40.0);
                let mut max_logit = f32::NEG_INFINITY;
                let mut logits = Vec::with_capacity(top_m.len());
                for &(tilde, _, _, idx) in &top_m {
                    let w = bank.weights.get(idx).copied().unwrap_or(1.0).max(1e-4);
                    let l = b_eff * tilde + w.ln();
                    if l > max_logit {
                        max_logit = l;
                    }
                    logits.push((l, idx));
                }
                let mut sum_w = 0.0f32;
                let mut p_mass: HashMap<ConceptId, f32> = HashMap::new();
                for (l, idx) in logits {
                    let ew = (l - max_logit).exp();
                    sum_w += ew;
                    let cid = ConceptId(bank.next_ops[idx]);
                    *p_mass.entry(cid).or_insert(0.0) += ew;
                    all_cids.insert(cid);
                }
                if sum_w > 1e-8 && sum_w.is_finite() {
                    let n_unique = bank.concept_counts.len().max(1) as f32;
                    let tot = bank.total_steps.max(1) as f32;
                    for (cid, raw_m) in p_mass {
                        let p_hop = raw_m / sum_w;
                        let q0 = ((bank.concept_count_of(cid) as f32 + 1.0) / (tot + n_unique))
                            .clamp(1e-4, 1.0 - 1e-4);
                        let p_smooth = 0.95 * p_hop + 0.05 * q0;
                        let lift = logit(p_smooth) - logit(q0);
                        hopfield_scores.insert(cid, sigmoid(0.60 * lift));
                    }
                }
            }
        }

        // 2. CSLS 512d quantized prototype slab scan (`dot_i16_i8`).
        let n_pr = bank.proto_cids.len();
        let has_pr = n_pr > 0;
        let mut slab_scores: HashMap<ConceptId, f32> = HashMap::new();
        if has_pr {
            let mut raw_sims: Vec<(ConceptId, f32)> = Vec::with_capacity(n_pr);
            let mut top_rk_prim: Vec<f32> = Vec::with_capacity(11);
            let mut top_rk_wake_skill: Vec<f32> = Vec::with_capacity(11);
            let mut top_rk_dream_skill: Vec<f32> = Vec::with_capacity(11);
            for pi in 0..n_pr {
                let s = pi * dim;
                let e = s + dim;
                if e > bank.proto_rows_i8.len() {
                    break;
                }
                let cid = bank.proto_cids[pi];
                let sim = dot_i16_i8(
                    q16,
                    q_scale,
                    &bank.proto_rows_i8[s..e],
                    bank.proto_scales[pi],
                );
                raw_sims.push((cid, sim));
                all_cids.insert(cid);
                let target_rk = if skill_ids.is_some_and(|ss| ss.contains(&cid)) {
                    if wake_op_cids.contains(&cid) {
                        &mut top_rk_wake_skill
                    } else {
                        &mut top_rk_dream_skill
                    }
                } else {
                    &mut top_rk_prim
                };
                if target_rk.len() < 10 || sim > target_rk[target_rk.len() - 1] {
                    let pos = target_rk.partition_point(|&v| v > sim);
                    target_rk.insert(pos, sim);
                    if target_rk.len() > 10 {
                        target_rk.pop();
                    }
                }
            }
            let global_mean = if raw_sims.is_empty() {
                0.0
            } else {
                raw_sims.iter().map(|&(_, s)| s).sum::<f32>() / raw_sims.len() as f32
            };
            let rk_q_prim = if top_rk_prim.is_empty() {
                global_mean
            } else {
                top_rk_prim.iter().sum::<f32>() / top_rk_prim.len() as f32
            };
            let rk_q_wake_skill = if top_rk_wake_skill.len() < 2 {
                rk_q_prim
            } else {
                top_rk_wake_skill.iter().sum::<f32>() / top_rk_wake_skill.len() as f32
            };
            let rk_q_dream_skill = if top_rk_dream_skill.len() < 2 {
                rk_q_prim
            } else {
                top_rk_dream_skill.iter().sum::<f32>() / top_rk_dream_skill.len() as f32
            };
            for (cid, sim) in raw_sims {
                let rk_c = if use_csls { bank.concept_rk_of(cid) } else { 0.0 };
                let rk_q_use = if skill_ids.is_some_and(|ss| ss.contains(&cid)) {
                    if wake_op_cids.contains(&cid) {
                        rk_q_wake_skill
                    } else {
                        rk_q_dream_skill
                    }
                } else {
                    rk_q_prim
                };
                let csls = if use_csls {
                    2.0 * sim - rk_q_use - rk_c
                } else {
                    sim
                };
                slab_scores.insert(cid, sigmoid(4.0 * csls));
            }
        }

        // 3. 2-hop row-normalized decaying Hebbian + `Precedes` spreading activation (`R-365`).
        let mut hebbian_scores: HashMap<ConceptId, f32> = HashMap::new();
        if use_hebbian {
            if let Some(p_cid) = prev_op {
                let collect_nbrs = |src: ConceptId| -> Vec<(ConceptId, f32)> {
                    let mut out: HashMap<ConceptId, f32> = HashMap::new();
                    for &(_, tgt, w) in bank.outgoing_transitions(src) {
                        if tgt != src && w > 0.0 {
                            *out.entry(tgt).or_insert(0.0) += w;
                        }
                    }
                    for &(rk, tgt, w) in &self.relations_for(src) {
                        if rk == SemanticRelationKind::Precedes && tgt != src && w > 0.0 {
                            *out.entry(tgt).or_insert(0.0) += w;
                        }
                    }
                    let mut res: Vec<(ConceptId, f32)> = out.into_iter().collect();
                    res.sort_by_key(|&(c, _)| c);
                    res
                };
                let nbrs1 = collect_nbrs(p_cid);
                let w1_sum: f32 = nbrs1.iter().map(|&(_, w)| w).sum();
                if w1_sum > 1e-6 {
                    let mut frontier: Vec<(ConceptId, f32)> = Vec::with_capacity(nbrs1.len());
                    for (t1, w1) in nbrs1 {
                        let a1 = w1 / w1_sum;
                        *hebbian_scores.entry(t1).or_insert(0.0) += a1;
                        frontier.push((t1, a1));
                        all_cids.insert(t1);
                    }
                    for (t1, mass) in frontier {
                        let nbrs2 = collect_nbrs(t1);
                        let w2_sum: f32 = nbrs2.iter().map(|&(_, w)| w).sum();
                        if w2_sum > 1e-6 {
                            for (t2, w2) in nbrs2 {
                                if t2 == p_cid {
                                    continue;
                                }
                                let a2 = 0.45 * mass * (w2 / w2_sum);
                                *hebbian_scores.entry(t2).or_insert(0.0) += a2;
                                all_cids.insert(t2);
                            }
                        }
                    }
                    for v in hebbian_scores.values_mut() {
                        *v = v.clamp(0.0, 1.0);
                    }
                }
            }
        }

        // 4. Cue intersection (`R-365`) & calibrated confidence.
        if let Some(sids) = skill_ids {
            for &sid in sids {
                all_cids.insert(sid);
            }
        }
        let mut scores: HashMap<ConceptId, f32> = HashMap::with_capacity(all_cids.len());
        let mut cids_sorted: Vec<ConceptId> = all_cids.into_iter().collect();
        cids_sorted.sort();
        for cid in cids_sorted {
            let p_hop = hopfield_scores.get(&cid).copied();
            let p_slab = slab_scores.get(&cid).copied();
            let vis = match (has_ex, has_pr, p_hop, p_slab) {
                (true, true, Some(ph), Some(ps)) => 0.55 * ph + 0.45 * ps,
                (true, true, Some(ph), None) => ph,
                (true, true, None, Some(ps)) => 0.85 * ps + 0.15 * 0.45,
                (true, true, None, None) => 0.40,
                (true, false, ph, _) => ph.unwrap_or(0.40),
                (false, true, _, ps) => ps.unwrap_or(0.40),
                _ => 0.50,
            };
            let sc = if prev_op.is_some() && use_hebbian {
                let a = hebbian_scores.get(&cid).copied().unwrap_or(0.0);
                (vis * (0.75 + 0.50 * a) + 0.15 * a).clamp(0.0, 1.0)
            } else {
                vis.clamp(0.0, 1.0)
            };
            scores.insert(cid, sc);
        }

        // R-342 / R-329: Calibrate OOD search confidence strictly from real Wake exemplar cosine
        // similarity (`!is_imagination`), mirroring `JepaProgramProposer::ood_trust`. CSLS remains
        // active for operator ranking, while OOD trust is neither inflated by dreams nor crushed
        // by dense in-distribution clusters.
        let confidence = if has_wake_ex && wake_top1_raw.is_finite() {
            ((wake_top1_raw - 0.50) / 0.35).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut top_skills: Vec<(ConceptId, f32)> = Vec::new();
        if top_k_skills > 0 {
            if let Some(sids) = skill_ids {
                let thresh = 0.50f32;
                let mut wake_cands: Vec<(ConceptId, f32)> = Vec::new();
                let mut dream_cands: Vec<(ConceptId, f32)> = Vec::new();
                for &sid in sids {
                    let sc = scores.get(&sid).copied().unwrap_or(0.0);
                    if sc > thresh {
                        if wake_op_cids.contains(&sid) {
                            wake_cands.push((sid, sc));
                        } else {
                            dream_cands.push((sid, sc));
                        }
                    }
                }
                let cmp_desc = |a: &(ConceptId, f32), b: &(ConceptId, f32)| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                };
                wake_cands.sort_by(cmp_desc);
                dream_cands.sort_by(cmp_desc);
                if !wake_cands.is_empty() && !dream_cands.is_empty() {
                    let wake_quota = ((top_k_skills * 2) / 3).max(1);
                    let dream_quota = top_k_skills.saturating_sub(wake_quota);
                    let w_take = wake_cands.len().min(wake_quota);
                    let d_take = dream_cands.len().min(dream_quota);
                    top_skills.extend_from_slice(&wake_cands[..w_take]);
                    top_skills.extend_from_slice(&dream_cands[..d_take]);
                    let mut rem = top_k_skills.saturating_sub(top_skills.len());
                    if rem > 0 && w_take < wake_cands.len() {
                        let extra = (wake_cands.len() - w_take).min(rem);
                        top_skills.extend_from_slice(&wake_cands[w_take..w_take + extra]);
                        rem -= extra;
                    }
                    if rem > 0 && d_take < dream_cands.len() {
                        let extra = (dream_cands.len() - d_take).min(rem);
                        top_skills.extend_from_slice(&dream_cands[d_take..d_take + extra]);
                    }
                    top_skills.sort_by(cmp_desc);
                } else {
                    top_skills = if !wake_cands.is_empty() {
                        wake_cands
                    } else {
                        dream_cands
                    };
                    if top_skills.is_empty() && sids.len() <= 6 {
                        let mut fallback: Vec<(ConceptId, f32)> = sids
                            .iter()
                            .map(|&sid| (sid, scores.get(&sid).copied().unwrap_or(0.0)))
                            .collect();
                        fallback.sort_by(cmp_desc);
                        fallback.truncate(2.min(top_k_skills));
                        top_skills = fallback;
                    } else {
                        top_skills.truncate(top_k_skills);
                    }
                }
            }
        }

        HopfieldRetrievalResult {
            scores,
            top_skills,
            confidence,
            hopfield_scores,
            slab_scores,
            hebbian_scores,
        }
    }

    /// Returns a read-only reference to the unified [`ConceptProgramLibrary`] (`M128-1`).
    pub fn concept_programs(&self) -> &ConceptProgramLibrary {
        &self.concept_programs
    }

    /// Returns a mutable reference to the unified [`ConceptProgramLibrary`] (`M128-1`).
    pub fn concept_programs_mut(&mut self) -> &mut ConceptProgramLibrary {
        self.change_tracker.concept_programs_dirty = true;
        &mut self.concept_programs
    }

    /// Replaces the full [`ConceptProgramLibrary`] (used for atomic sleep rollback).
    pub fn set_concept_programs(&mut self, lib: ConceptProgramLibrary) {
        self.concept_programs = lib;
        self.change_tracker.concept_programs_dirty = true;
    }

    /// Finds a [`ConceptProgram`] by canonical [`ConceptId`] (`M128-1`).
    pub fn concept_program_by_concept_id(&self, cid: ConceptId) -> Option<&ConceptProgram> {
        let canon = self.canonical_id(cid);
        self.concept_programs
            .programs
            .iter()
            .find(|p| self.canonical_id(p.concept_id) == canon)
    }

    /// Computes a `dim`-dimensional normalized recognition embedding for a [`ConceptProgram`]
    /// from its referenced dependency concepts (`M128-3` / `M128-4`).
    pub fn compute_program_effect_delta_vec(&self, prog: &ConceptProgram) -> Vec<f32> {
        let mut acc = vec![0.0f32; self.dim];
        for (i, &dep) in prog.dependencies.iter().enumerate() {
            let canon = self.canonical_id(dep);
            let scale = 1.0 / (1.0 + i as f32 * 0.1);
            if let Some(emb) = self.concept_embedding(canon) {
                if emb.len() == self.dim {
                    for (a, &e) in acc.iter_mut().zip(emb.iter()) {
                        *a += e * scale;
                    }
                    continue;
                }
            }
            let fallback = deterministic_unit_vec((dep.0 as u64) ^ 0xC09C_E970_1280, self.dim);
            for (a, &e) in acc.iter_mut().zip(fallback.iter()) {
                *a += e * scale;
            }
        }
        l2_normalize(&acc)
    }

    /// Registers/updates a dual-faced [`ConceptProgram`] in memory (`M128-1`).
    pub fn register_concept_program(&mut self, mut program: ConceptProgram) {
        if program.effect_delta_vec.len() != self.dim {
            program.effect_delta_vec = self.compute_program_effect_delta_vec(&program);
        }
        self.concept_programs.upsert(program);
        self.change_tracker.concept_programs_dirty = true;
    }

    /// Records a verified wake `ConceptExpr` trace for Sleep Stitch compression (`M67` enforced).
    pub fn record_wake_program_trace(&mut self, trace: ProgramTrace, is_imagination: bool) -> bool {
        let stored = self.concept_programs.record_wake_trace(trace, is_imagination);
        if stored {
            self.change_tracker.concept_programs_dirty = true;
        }
        stored
    }

    /// Runs pure-Rust Stitch-style top-down MDL compression over buffered wake `ProgramTrace`s,
    /// minting dual-faced nameless `ConceptId`s with compositional `512d` embeddings and
    /// `DependsOn`/`Holonym` edges (`M128-2`).
    pub fn consolidate_concept_programs_stitch(
        &mut self,
        cfg: &StitchConfig,
        host: Option<&mut dyn ProgramHost>,
        epoch: u64,
    ) -> StitchConsolidationReport {
        let mut lib = std::mem::take(&mut self.concept_programs);
        let mut traces: Vec<ProgramTrace> = lib.wake_traces.drain(..).collect();
        let report = stitch_compress_traces(&mut lib, &mut traces, cfg, epoch, host, |children| {
            self.mint_abstraction_concept(children, None, epoch).ok()
        });
        for tr in traces {
            let _ = lib.record_wake_trace(tr, false);
        }
        self.concept_programs = lib;
        for cid in &report.admitted_concepts {
            if let Some(prog) = self.concept_programs.get(*cid) {
                if prog.effect_delta_vec.len() != self.dim {
                    let vec = self.compute_program_effect_delta_vec(prog);
                    if let Some(pm) = self.concept_programs.get_mut(*cid) {
                        pm.effect_delta_vec = vec;
                    }
                }
            }
        }
        self.change_tracker.concept_programs_dirty = true;
        report
    }

    /// Runs `Stitch` MDL compression over ephemeral dream/play traces (`is_imagination: true`,
    /// `M129h`) WITHOUT storing any dream trace in `self.concept_programs.wake_traces` (strict
    /// `M67` imagination quarantine). Newly minted concepts are admitted directly into
    /// `self.concept_programs` with compositional `effect_delta_vec` embeddings.
    pub fn consolidate_dream_program_traces(
        &mut self,
        dream_traces: &mut [ProgramTrace],
        cfg: &StitchConfig,
        host: Option<&mut dyn ProgramHost>,
        epoch: u64,
    ) -> StitchConsolidationReport {
        let mut lib = std::mem::take(&mut self.concept_programs);
        let report = stitch_compress_traces(&mut lib, dream_traces, cfg, epoch, host, |children| {
            self.mint_abstraction_concept(children, None, epoch).ok()
        });
        self.concept_programs = lib;
        for cid in &report.admitted_concepts {
            if let Some(prog) = self.concept_programs.get(*cid) {
                if prog.effect_delta_vec.len() != self.dim {
                    let vec = self.compute_program_effect_delta_vec(prog);
                    if let Some(pm) = self.concept_programs.get_mut(*cid) {
                        pm.effect_delta_vec = vec;
                    }
                }
            }
        }
        self.change_tracker.concept_programs_dirty = true;
        report
    }

    /// Runs Sleep 5-layer self-healing repair & cascade retirement over `concept_programs` (`M128-3`).
    pub fn repair_concept_programs_in_sleep(
        &mut self,
        cfg: &RepairConfig,
        candidate_predicates: &[ConceptId],
        host: &mut dyn ProgramHost,
        epoch: u64,
    ) -> RepairReport {
        let mut lib = std::mem::take(&mut self.concept_programs);
        let report =
            repair_concept_programs_in_sleep(&mut lib, cfg, candidate_predicates, host, epoch);
        self.concept_programs = lib;
        self.change_tracker.concept_programs_dirty = true;
        report
    }

    /// Applies an explicit `HumanDirect` correction to an invented abstraction (`M128-3` Layer 5).
    /// Rejects non-`RelationSource::HumanDirect` sources.
    pub fn correct_abstraction(
        &mut self,
        cid: ConceptId,
        correction: HumanProgramCorrection,
        source: RelationSource,
        host: Option<&mut dyn ProgramHost>,
    ) -> Result<HumanCorrectionReport, String> {
        if source != RelationSource::HumanDirect {
            return Err("correct_abstraction requires RelationSource::HumanDirect".to_string());
        }
        let report = self.concept_programs.apply_human_correction(
            cid,
            correction,
            host,
            EvalBudget::default(),
        )?;
        self.change_tracker.concept_programs_dirty = true;
        Ok(report)
    }

    /// Returns a read-only reference to the multi-agent [`EpistemicWorldState`] (`M62`).
    pub fn epistemic_state(&self) -> &EpistemicWorldState {
        &self.epistemic_state
    }

    /// Returns a mutable reference to the multi-agent [`EpistemicWorldState`] (`M62`).
    pub fn epistemic_state_mut(&mut self) -> &mut EpistemicWorldState {
        self.change_tracker.epistemic_dirty = true;
        &mut self.epistemic_state
    }

    /// Returns a read-only reference to the Plane-3 [`SpeakerMemory`] (`M79`).
    pub fn speaker_memory(&self) -> &SpeakerMemory {
        &self.speaker_memory
    }

    /// Returns a mutable reference to the Plane-3 [`SpeakerMemory`] (`M79`).
    pub fn speaker_memory_mut(&mut self) -> &mut SpeakerMemory {
        &mut self.speaker_memory
    }

    /// Identifies an existing speaker prototype or mints a **nameless** `ConceptId` with
    /// zero lexical labels (`M79`, invariant 6).
    pub fn identify_or_mint_speaker(
        &mut self,
        embedding: &[f32],
        voiced_secs: f32,
        epoch: u64,
        active_tts_playback: bool,
    ) -> SpeakerMatchResult {
        let dim = self.dim;
        let mut minted_id: Option<ConceptId> = None;
        let res = {
            // Check self-echo or match without borrowing `self` twice.
            let u = l2_normalize(embedding);
            if u.is_empty() || u.iter().any(|x| !x.is_finite()) {
                return SpeakerMatchResult::AbstainedShortUtterance {
                    voiced_secs: 0.0,
                    best_candidate: None,
                };
            }
            let preview = self.speaker_memory.identify_or_mint_with(
                &u,
                0.0,
                epoch,
                active_tts_playback,
                || ConceptId(0),
            );
            match preview {
                SpeakerMatchResult::AbstainedShortUtterance { .. } => {
                    if voiced_secs < self.speaker_memory.config.min_voiced_secs_for_mint {
                        self.speaker_memory.identify_or_mint_with(
                            &u,
                            voiced_secs,
                            epoch,
                            active_tts_playback,
                            || ConceptId(0),
                        )
                    } else {
                        let cid = self
                            .insert_concept(
                                SemanticCategory::LivingBeing,
                                PartOfSpeech::Noun,
                                None,
                                vec![0.0; dim],
                                None,
                                epoch,
                            )
                            .unwrap_or(ConceptId(0));
                        if cid.0 == 0 {
                            return SpeakerMatchResult::AbstainedShortUtterance {
                                voiced_secs,
                                best_candidate: None,
                            };
                        }
                        if let Some(node) = self.concepts.get_mut(&cid) {
                            node.nameless = true;
                        }
                        minted_id = Some(cid);
                        self.speaker_memory.identify_or_mint_with(
                            &u,
                            voiced_secs,
                            epoch,
                            active_tts_playback,
                            || cid,
                        )
                    }
                }
                _ => self.speaker_memory.identify_or_mint_with(
                    &u,
                    voiced_secs,
                    epoch,
                    active_tts_playback,
                    || ConceptId(0),
                ),
            }
        };
        if let Some(cid) = minted_id {
            if matches!(res, SpeakerMatchResult::Minted { concept_id, .. } if concept_id == cid) {
                self.epistemic_state.register_agent(cid);
                self.change_tracker.epistemic_dirty = true;
            }
        }
        res
    }

    /// Enrolls (or EMA-updates) `neuroaxis`'s own TTS self-voice prototype (`M79`, `R-230`).
    pub fn enroll_self_voice(&mut self, embedding: &[f32], epoch: u64) -> ConceptId {
        let self_id = match self.speaker_memory.self_voice_id {
            Some(id) => id,
            None => {
                let cid = self
                    .insert_concept(
                        SemanticCategory::LivingBeing,
                        PartOfSpeech::Noun,
                        None,
                        vec![0.0; self.dim],
                        None,
                        epoch,
                    )
                    .unwrap_or(ConceptId(0));
                if let Some(node) = self.concepts.get_mut(&cid) {
                    node.nameless = true;
                }
                cid
            }
        };
        self.speaker_memory
            .enroll_self_voice(self_id, embedding, epoch);
        self_id
    }

    /// `SimToM` (`R-115`) perspective filter: returns recent episodic traces in which `agent`
    /// participated (as primary agent, extra agent, recipient, or active concept).
    pub fn filter_episodes_for_agent(&self, agent: ConceptId) -> Vec<&EpisodicTrace> {
        let canon = self.canonical_id(agent);
        self.episodes
            .iter()
            .filter(|ep| {
                ep.roles.agent.map(|a| self.canonical_id(a)) == Some(canon)
                    || ep.roles.recipient.map(|r| self.canonical_id(r)) == Some(canon)
                    || ep
                        .roles
                        .extra_agents
                        .iter()
                        .any(|(a, _)| self.canonical_id(*a) == canon)
                    || ep
                        .active_concepts
                        .iter()
                        .any(|(c, _)| self.canonical_id(*c) == canon)
            })
            .collect()
    }

    /// Last observed wall-clock Unix timestamp (seconds) recorded in memory or episodes.
    pub fn last_observed_unix_secs(&self) -> u64 {
        self.last_observed_unix_secs
    }

    /// Monotonically advances the recorded wall-clock Unix timestamp when `ts > 0`.
    pub fn record_observed_unix_secs(&mut self, ts: u64) {
        if ts > 0 {
            self.last_observed_unix_secs = self.last_observed_unix_secs.max(ts);
        }
    }

    /// Number of transient `provisional` / `nameless` concepts currently held in quarantine.
    pub fn quarantined_count(&self) -> usize {
        self.quarantine.len()
    }

    /// Returns `true` if `id` is currently tracked in quarantine.
    pub fn is_quarantined(&self, id: ConceptId) -> bool {
        self.quarantine.contains_key(&id)
    }

    /// Number of freed tombstone embedding rows available for immediate in-place reuse.
    pub fn free_row_count(&self) -> usize {
        self.free_rows.len()
    }

    /// Returns `true` when structural changes exceed delta budget and require base CBOR compaction.
    pub fn needs_compaction(&self) -> bool {
        self.change_tracker.needs_compaction
    }

    /// Updates sighting metadata for a quarantined concept and applies spaced-repetition exercise
    /// stability growth (`R-051`, Roediger & Karpicke 2006 / Bjork & Bjork 1992) when retrieved
    /// across spaced epochs (`gap >= 2`).
    pub fn touch_concept_sighting(&mut self, id: ConceptId, epoch: u64) {
        self.last_observed_epoch = self.last_observed_epoch.max(epoch);
        let cid = self.canonical_id(id);
        let doc_seq = self.document_seq;
        if let Some(node) = self.concepts.get_mut(&cid) {
            if node.last_exercised_epoch == 0 {
                node.last_exercised_epoch = epoch;
            } else if epoch >= node.last_exercised_epoch.saturating_add(2) {
                let gap = (epoch - node.last_exercised_epoch) as f32;
                let cur_stab = node.stability.max(1.0);
                let delta = 0.30 * (1.0 + (gap / 4.0).ln_1p()) / (1.0 + 0.15 * cur_stab);
                node.stability = (cur_stab + delta).min(30.0);
                node.exercise_count = node.exercise_count.saturating_add(1);
                node.last_exercised_epoch = epoch;
                self.change_tracker.dirty_concepts.insert(cid);
            }
        }
        if let Some(entry) = self.quarantine.get_mut(&cid) {
            if entry.last_document_seq != doc_seq {
                entry.last_document_seq = doc_seq;
                entry.distinct_documents = entry.distinct_documents.saturating_add(1);
                self.change_tracker.dirty_quarantine.insert(cid);
            }
            if epoch <= entry.last_seen_epoch {
                return;
            }
            entry.last_seen_epoch = epoch;
            entry.sightings = entry.sightings.saturating_add(1);
            entry.stability_score = if entry.is_noise_like {
                (entry.sightings as f32) * 0.25
            } else {
                entry.sightings as f32
            };
            self.change_tracker.dirty_quarantine.insert(cid);
        }
    }

    /// Returns the epistemic entrenchment score (`R-049`) for canonical concept `id`.
    pub fn concept_entrenchment(&self, id: ConceptId) -> f32 {
        let cid = self.canonical_id(id);
        self.concepts
            .get(&cid)
            .map(ConceptNode::epistemic_entrenchment)
            .unwrap_or(0.0)
    }

    /// Records new contextual/perceptual category evidence for an existing non-foundational concept
    /// and reconsolidates its stored `(category, canonical_pos)` in place once spaced counter-evidence
    /// overcomes its epistemic entrenchment (`R-049`, `R-050`, Lee, Nader & Schiller 2017).
    /// Returns `Some((old_category, new_category))` when a belief revision occurs.
    pub fn record_category_evidence(
        &mut self,
        id: ConceptId,
        observed_cat: SemanticCategory,
        observed_pos: PartOfSpeech,
        confidence: f32,
        source: RelationSource,
        epoch: u64,
    ) -> Option<(SemanticCategory, SemanticCategory)> {
        if matches!(
            source,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
        ) || observed_cat == SemanticCategory::Unknown
        {
            return None;
        }
        let cid = self.canonical_id(id);
        if self.is_grounded_lexicon_concept(cid) {
            return None;
        }
        let (old_cat, is_prov, entrenchment) = {
            let node = self.concepts.get(&cid)?;
            (node.category, node.provisional, node.epistemic_entrenchment())
        };

        if observed_cat == old_cat {
            self.category_counter_evidence.remove(&cid);
            self.touch_concept_sighting(cid, epoch);
            return None;
        }

        let src_w = match source {
            RelationSource::Dictionary => 2.0,
            RelationSource::HumanDirect => 1.25,
            RelationSource::Corpus => 0.70,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis => 0.0,
        };
        let base_w = src_w * confidence.clamp(0.3, 1.0);
        let entry = self
            .category_counter_evidence
            .entry(cid)
            .or_default()
            .entry(observed_cat)
            .or_insert((0.0, 0, 0));
        let is_spaced = entry.2 == 0 || epoch >= entry.2.saturating_add(1);
        if is_spaced {
            entry.0 += base_w;
            entry.1 = entry.1.saturating_add(1);
            entry.2 = epoch;
        } else {
            entry.0 += base_w * 0.15;
        }
        let (sum_w, spaced_cnt) = (entry.0, entry.1);

        let should_revise = sum_w >= entrenchment * 0.95
            && (spaced_cnt >= 2
                || is_prov
                || (source == RelationSource::HumanDirect && entrenchment <= 1.6));
        if !should_revise {
            return None;
        }

        if let Some(node) = self.concepts.get_mut(&cid) {
            node.category = observed_cat;
            if observed_pos != PartOfSpeech::Unknown {
                node.canonical_pos = observed_pos;
            }
            node.provisional = false;
            node.stability = 1.2;
            node.last_exercised_epoch = epoch;
        }
        self.quarantine.remove(&cid);
        self.category_counter_evidence.remove(&cid);
        self.change_tracker.dirty_concepts.insert(cid);

        let cat_proto = self.category_prototype(observed_cat);
        if let Some(cur_emb) = self.concept_embedding(cid).map(ToOwned::to_owned) {
            if l2_norm(&cat_proto) > 1e-4 {
                let blended = blend_unit_vecs(&[(&cur_emb, 0.75), (&cat_proto, 0.25)], self.dim);
                self.set_concept_embedding(cid, blended);
            }
        }
        Some((old_cat, observed_cat))
    }

    /// Removes `id` from quarantine (marking it grounded).
    pub fn promote_from_quarantine(&mut self, id: ConceptId) {
        let cid = self.canonical_id(id);
        self.quarantine.remove(&cid);
    }

    /// Marks the start of a new independent document (curriculum item / stream switch) so
    /// quarantined corpus concepts can accumulate cross-document corroboration.
    pub fn begin_new_document(&mut self) {
        self.document_seq = self.document_seq.saturating_add(1);
    }

    /// Current runtime document sequence number.
    pub fn document_seq(&self) -> u64 {
        self.document_seq
    }

    /// Places a freshly corpus-induced concept into quarantine so it stays out of associative
    /// recall until it is corroborated in at least `corpus_promote_min_documents` documents.
    /// No-op for concepts already quarantined.
    pub fn quarantine_corpus_induced(&mut self, id: ConceptId, epoch: u64) {
        let cid = self.canonical_id(id);
        if !self.concepts.contains_key(&cid) || self.quarantine.contains_key(&cid) {
            return;
        }
        let noise_like = self
            .label_for(cid, &LanguageTag::en())
            .split_whitespace()
            .next()
            .is_some_and(is_noise_like_surface);
        self.quarantine.insert(
            cid,
            QuarantineEntry {
                created_epoch: epoch,
                last_seen_epoch: epoch,
                sightings: 1,
                sleep_cycles_survived: 0,
                stability_score: if noise_like { 0.25 } else { 1.0 },
                is_noise_like: noise_like,
                corpus_origin: true,
                distinct_documents: 1,
                last_document_seq: self.document_seq,
            },
        );
        self.change_tracker.dirty_quarantine.insert(cid);
    }

    /// Embedding vector dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of dense matrix rows allocated in `embedding_data` (including absorbed alias rows).
    pub fn embedding_row_count(&self) -> usize {
        self.concept_order.len()
    }

    /// Number of registered concepts.
    pub fn concept_count(&self) -> usize {
        self.concepts.len()
    }

    /// Resolves `id` through any sleep-time concept unifications (`merged_into`) to its canonical `ConceptId`.
    pub fn canonical_id(&self, mut id: ConceptId) -> ConceptId {
        if self.merged_into.is_empty() {
            return id;
        }
        for _ in 0..16 {
            let Some(&next) = self.merged_into.get(&id) else {
                break;
            };
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    /// Number of currently live nameless perceptual concepts (without any surface words yet).
    pub fn nameless_concept_count(&self) -> usize {
        self.concepts.values().filter(|n| n.nameless).count()
    }

    /// Number of concept aliases merged into canonical concepts via sleep unification.
    pub fn merged_alias_count(&self) -> usize {
        self.merged_into.len()
    }

    /// Returns `true` if `id` (or its canonical target) currently has no attached surface words.
    pub fn is_nameless(&self, id: ConceptId) -> bool {
        let cid = self.canonical_id(id);
        self.concepts.get(&cid).map(|n| n.nameless).unwrap_or(false)
    }

    /// Returns all sorted [`ModalityId`] channels currently grounded for `id` (including `"text"` if named).
    pub fn concept_modalities(&self, id: ConceptId) -> Vec<ModalityId> {
        let cid = self.canonical_id(id);
        let mut mods: Vec<ModalityId> = self
            .modality_prototypes
            .keys()
            .filter(|(c, _)| *c == cid)
            .map(|(_, m)| m.clone())
            .collect();
        if self.visual_prototypes.contains_key(&cid) && !mods.contains(&ModalityId::vision()) {
            mods.push(ModalityId::vision());
        }
        if self.concepts.get(&cid).map(|n| !n.nameless).unwrap_or(false) {
            mods.push(ModalityId::text());
        }
        mods.sort();
        mods.dedup();
        mods
    }

    /// Number of stored episodic snapshots.
    pub fn episode_count(&self) -> usize {
        self.episodes.len()
    }

    /// Read-only access to the Modern Hopfield episodic ring buffer.
    pub fn episodes(&self) -> &VecDeque<EpisodicTrace> {
        &self.episodes
    }

    /// Adjusts the bounded episodic ring-buffer capacity.
    pub fn set_max_episodes(&mut self, max_episodes: usize) {
        self.max_episodes = max_episodes.max(1);
        while self.episodes.len() > self.max_episodes {
            self.evict_oldest_episode();
        }
    }

    /// Number of durable autobiographical [`EpisodicChapter`] nodes currently indexed in memory (`M61`).
    pub fn episodic_chapter_count(&self) -> usize {
        self.episodic_chapters.len()
    }

    /// Read-only access to durable autobiographical [`EpisodicChapter`] nodes (`M61`).
    pub fn episodic_chapters(&self) -> &[EpisodicChapter] {
        &self.episodic_chapters
    }

    /// Cumulative count of episodes evicted from the fast Modern Hopfield ring buffer (`M61`).
    pub fn total_evicted_episodes(&self) -> u64 {
        self.total_evicted_episodes
    }

    /// Attaches (or detaches) the disk-backed `cold_episodes.cborlog` archive path (`M61`).
    pub fn set_cold_archive_path(&mut self, path: Option<PathBuf>) {
        self.cold_archive_path = path;
    }

    /// Current cold episodic archive path, if attached.
    pub fn cold_archive_path(&self) -> Option<&Path> {
        self.cold_archive_path.as_deref()
    }

    /// Enables or disables sleep-time autobiographical chapter compression on eviction (`M61`).
    pub fn set_episodic_compression_enabled(&mut self, enabled: bool) {
        self.episodic_compression_cfg.enabled = enabled;
    }

    /// Overrides the episodic chapter compression configuration (`M61`).
    pub fn set_episodic_compression_config(&mut self, cfg: EpisodicCompressionConfig) {
        self.episodic_compression_cfg = cfg;
    }

    /// Estimates resident CPU RAM (bytes) occupied by the in-memory `episodic_chapters` index.
    pub fn estimated_episodic_chapter_ram_bytes(&self) -> usize {
        self.episodic_chapters
            .iter()
            .map(|ch| {
                std::mem::size_of::<EpisodicChapter>()
                    + ch.centroid_vec.len() * std::mem::size_of::<f32>()
                    + ch.key_concepts.len() * std::mem::size_of::<(ConceptId, f32)>()
                    + ch.all_concept_ids.len() * std::mem::size_of::<ConceptId>()
                    + ch.roles_summary.len() * std::mem::size_of::<EpisodeRoles>()
                    + ch.modalities.len() * std::mem::size_of::<ModalityId>()
            })
            .sum()
    }

    fn evict_oldest_episode(&mut self) {
        let Some(oldest) = self.episodes.pop_front() else {
            return;
        };
        self.total_evicted_episodes = self.total_evicted_episodes.saturating_add(1);
        if !self.episodic_compression_cfg.enabled {
            return;
        }
        self.evicted_staging.push(oldest);
        let auto_flush_threshold = self
            .episodic_compression_cfg
            .chapter_cluster_size
            .max(1)
            .saturating_mul(2);
        if self.evicted_staging.len() >= auto_flush_threshold {
            let _ = self.flush_one_staging_cluster();
        }
    }

    fn build_chapter_from_cluster(&mut self, cluster: Vec<EpisodicTrace>) -> Option<EpisodicChapter> {
        if cluster.is_empty() {
            return None;
        }
        let start_epoch = cluster.iter().map(|e| e.origin_epoch).min().unwrap_or(0);
        let end_epoch = cluster.iter().map(|e| e.origin_epoch).max().unwrap_or(0);
        let start_unix_secs = cluster
            .iter()
            .filter(|e| e.timestamp_unix_secs > 0)
            .map(|e| e.timestamp_unix_secs)
            .min()
            .unwrap_or(0);
        let end_unix_secs = cluster
            .iter()
            .map(|e| e.timestamp_unix_secs)
            .max()
            .unwrap_or(0);

        let mut centroid = vec![0.0f32; self.dim];
        let mut concept_weights: HashMap<ConceptId, f32> = HashMap::new();
        let mut all_concept_set: HashSet<ConceptId> = HashSet::new();
        let mut roles_summary: Vec<EpisodeRoles> = Vec::new();
        let mut mods_set: HashSet<ModalityId> = HashSet::new();
        let mut speaker_set: HashSet<ConceptId> = HashSet::new();
        let mut surprise_sum = 0.0f32;
        let mut valence_sum = 0.0f32;
        let mut heard_val_sum = 0.0f32;
        let mut heard_val_n = 0usize;

        for ep in &cluster {
            if ep.context_vec.len() == self.dim {
                for (dst, &src) in centroid.iter_mut().zip(ep.context_vec.iter()) {
                    *dst += src;
                }
            }
            for &(raw_c, w) in &ep.active_concepts {
                if w > 0.0 && w.is_finite() {
                    let canon = self.canonical_id(raw_c);
                    all_concept_set.insert(canon);
                    let entry = concept_weights.entry(canon).or_insert(0.0);
                    *entry = entry.max(w);
                }
            }
            if !ep.roles.is_empty() && roles_summary.len() < 16 {
                roles_summary.push(ep.roles.clone());
            }
            for m in &ep.modalities {
                mods_set.insert(m.clone());
            }
            if let Some(sp) = ep.speaker_id {
                speaker_set.insert(self.canonical_id(sp));
            }
            if let Some(hv) = ep.heard_prosody_valence {
                if hv.is_finite() {
                    heard_val_sum += hv;
                    heard_val_n += 1;
                }
            }
            surprise_sum += ep.prediction_surprise;
            valence_sum += ep.affect_valence;
        }

        let centroid_vec = l2_normalize(&centroid);
        let mut key_concepts: Vec<(ConceptId, f32)> = concept_weights.into_iter().collect();
        key_concepts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        key_concepts.truncate(self.episodic_compression_cfg.max_key_concepts.max(1));

        let mut all_concept_ids: Vec<ConceptId> = all_concept_set.into_iter().collect();
        all_concept_ids.sort_unstable();

        let mut modalities: Vec<ModalityId> = mods_set.into_iter().collect();
        modalities.sort();
        let mut speaker_ids: Vec<ConceptId> = speaker_set.into_iter().collect();
        speaker_ids.sort_unstable();

        let episode_count = cluster.len();
        let denom = episode_count as f32;
        let mean_surprise = if denom > 0.0 { surprise_sum / denom } else { 0.0 };
        let mean_valence = if denom > 0.0 { valence_sum / denom } else { 0.0 };

        let (cold_archive_offset, cold_archive_len) = match self.cold_archive_path.as_deref() {
            Some(path) => match ColdEpisodeArchive::append_chapter_episodes(path, &cluster) {
                Ok((off, len)) => (Some(off), len),
                Err(_) => (None, 0),
            },
            None => (None, 0),
        };

        let chapter_id = self.next_chapter_id.max(1);
        self.next_chapter_id = chapter_id.saturating_add(1);

        Some(EpisodicChapter {
            chapter_id,
            start_epoch,
            end_epoch,
            start_unix_secs,
            end_unix_secs,
            centroid_vec,
            key_concepts,
            all_concept_ids,
            roles_summary,
            modalities,
            episode_count,
            mean_surprise,
            mean_valence,
            cold_archive_offset,
            cold_archive_len,
            speaker_ids,
            mean_heard_prosody_valence: (heard_val_n > 0)
                .then_some(heard_val_sum / heard_val_n as f32),
        })
    }

    fn flush_one_staging_cluster(&mut self) -> bool {
        if self.evicted_staging.is_empty() {
            return false;
        }
        let max_size = self.episodic_compression_cfg.chapter_cluster_size.max(1);
        let min_cos = self.episodic_compression_cfg.min_cohesion_cos;
        let mut take_n = 1usize;
        let mut running = if self.evicted_staging[0].context_vec.len() == self.dim {
            self.evicted_staging[0].context_vec.clone()
        } else {
            vec![0.0f32; self.dim]
        };
        while take_n < self.evicted_staging.len() && take_n < max_size {
            if take_n >= 4 && self.evicted_staging[take_n].context_vec.len() == self.dim {
                let norm_run = l2_normalize(&running);
                let sim = cosine_similarity(&norm_run, &self.evicted_staging[take_n].context_vec);
                if sim < min_cos {
                    break;
                }
            }
            if self.evicted_staging[take_n].context_vec.len() == self.dim {
                for (dst, &src) in running
                    .iter_mut()
                    .zip(self.evicted_staging[take_n].context_vec.iter())
                {
                    *dst += src;
                }
            }
            take_n += 1;
        }
        let cluster: Vec<EpisodicTrace> = self.evicted_staging.drain(0..take_n).collect();
        if let Some(chapter) = self.build_chapter_from_cluster(cluster) {
            self.episodic_chapters.push(chapter);
            let max_ch = self.episodic_compression_cfg.max_chapters_in_ram.max(1);
            if self.episodic_chapters.len() > max_ch {
                let excess = self.episodic_chapters.len() - max_ch;
                self.episodic_chapters.drain(0..excess);
                self.change_tracker.chapters_override_needed = true;
            }
            return true;
        }
        false
    }

    /// Flushes all staged evicted episodes into durable [`EpisodicChapter`] nodes (and appends
    /// raw clusters to `cold_episodes.cborlog` when a cold archive path is attached).
    pub fn flush_evicted_staging_to_chapters(&mut self) -> usize {
        if !self.episodic_compression_cfg.enabled || self.evicted_staging.is_empty() {
            return 0;
        }
        let mut created = 0usize;
        while !self.evicted_staging.is_empty() {
            if self.flush_one_staging_cluster() {
                created += 1;
            } else {
                break;
            }
        }
        created
    }

    /// Sleep-time autobiographical chapter compression (`M61`): compresses all staged evicted
    /// episodes into timestamped [`EpisodicChapter`] nodes without mutating Hebbian synapses.
    pub fn compress_evicted_episodes_in_sleep(&mut self) -> usize {
        self.flush_evicted_staging_to_chapters()
    }

    /// Returns the dense slice of L2-normalized embeddings for rows `[start_row..end_row]`.
    pub fn embedding_slice_range(&self, start_row: usize, end_row: usize) -> &[f32] {
        if self.quantized_storage {
            return &[];
        }
        let n = self.concept_order.len();
        let s_row = start_row.min(n);
        let e_row = end_row.min(n).max(s_row);
        let Some(s) = s_row.checked_mul(self.dim) else {
            return &[];
        };
        let Some(e) = e_row.checked_mul(self.dim) else {
            return &[];
        };
        self.embedding_data.get(s..e).unwrap_or(&[])
    }

    /// Compacts dense `f32` concept embeddings into symmetric row-wise `i8` storage (`M44`)
    /// and frees the dense `f32` buffer (`~4.1×` RAM reduction at `250k` concepts).
    pub fn compact_to_quantized_i8(&mut self) {
        if self.quantized_storage || self.dim == 0 {
            return;
        }
        let n = self.concept_order.len();
        let mut q_rows = vec![0i8; n.saturating_mul(self.dim)];
        let mut q_scales = vec![0.0f32; n];
        for (row, scale_slot) in q_scales.iter_mut().enumerate().take(n) {
            let s = row * self.dim;
            let e = s + self.dim;
            if let Some(src) = self.embedding_data.get(s..e) {
                *scale_slot = quantize_row_i8(src, &mut q_rows[s..e]);
            }
        }
        self.quantized_slab = SharedQuantizedSlab::from_slab(QuantizedEmbeddingSlab {
            rows_i8: q_rows,
            scales: q_scales,
        });
        self.embedding_data = Vec::new();
        self.embedding_data.shrink_to_fit();
        self.quantized_storage = true;
    }

    /// Returns a zero-copy `Arc<RwLock<QuantizedEmbeddingSlab>>` handle when
    /// `is_quantized_storage()` is `true` (`M44`), eliminating CPU/VRAM buffer duplication
    /// and avoiding `Arc::make_mut` full-slab clones on live concept writes.
    pub fn shared_quantized_slab(&self) -> Option<Arc<RwLock<QuantizedEmbeddingSlab>>> {
        if !self.quantized_storage {
            return None;
        }
        Some(self.quantized_slab.share_handle())
    }

    /// Returns `true` when concept embeddings are stored in compact symmetric `i8` form (`M44`).
    pub fn is_quantized_storage(&self) -> bool {
        self.quantized_storage
    }

    /// Exact CPU RAM bytes currently occupied by the concept embedding table (`f32` or `i8`).
    pub fn embedding_ram_bytes(&self) -> usize {
        let q_bytes = if self.quantized_storage {
            let guard = self.quantized_slab.read();
            guard.rows_i8.capacity() * std::mem::size_of::<i8>()
                + guard.scales.capacity() * std::mem::size_of::<f32>()
        } else {
            0
        };
        self.embedding_data.capacity() * std::mem::size_of::<f32>() + q_bytes
    }

    /// Copies (or dequantizes) matrix `row` into `out` (`out.len() == self.dim`), working
    /// transparently in both dense `f32` and quantized `i8` storage modes (`M44`).
    pub fn embedding_row_into(&self, row: usize, out: &mut [f32]) -> bool {
        if self.dim == 0 || out.len() != self.dim {
            return false;
        }
        let Some(start) = row.checked_mul(self.dim) else {
            return false;
        };
        let Some(end) = start.checked_add(self.dim) else {
            return false;
        };
        if self.quantized_storage {
            let guard = self.quantized_slab.read();
            let Some(q) = guard.rows_i8.get(start..end) else {
                return false;
            };
            let Some(&scale) = guard.scales.get(row) else {
                return false;
            };
            dequantize_row_i8(q, scale, out);
            true
        } else if let Some(src) = self.embedding_data.get(start..end) {
            out.copy_from_slice(src);
            true
        } else {
            false
        }
    }

    /// Returns an owned normalized `Vec<f32>` embedding for `id` (resolving canonical aliases),
    /// working transparently in both dense `f32` and quantized `i8` storage modes (`M44`).
    pub fn concept_embedding_vec(&self, id: ConceptId) -> Option<Vec<f32>> {
        let cid = self.canonical_id(id);
        let &row = self.concept_to_row.get(&cid)?;
        let mut out = vec![0.0f32; self.dim];
        self.embedding_row_into(row, &mut out).then_some(out)
    }

    fn write_row_embedding(&mut self, row: usize, norm_emb: &[f32]) {
        if let (Some(start), Some(dim)) = (row.checked_mul(self.dim), Some(self.dim)) {
            if let Some(end) = start.checked_add(dim) {
                if self.quantized_storage {
                    let mut guard = self.quantized_slab.write();
                    if let Some(dst) = guard.rows_i8.get_mut(start..end) {
                        let scale = quantize_row_i8(norm_emb, dst);
                        if let Some(s) = guard.scales.get_mut(row) {
                            *s = scale;
                        }
                    }
                } else if let Some(dst) = self.embedding_data.get_mut(start..end) {
                    dst.copy_from_slice(norm_emb);
                }
            }
        }
    }

    fn append_row_embedding(&mut self, norm_emb: &[f32]) {
        if self.quantized_storage {
            let mut guard = self.quantized_slab.write();
            let start = guard.rows_i8.len();
            guard.rows_i8.resize(start.saturating_add(self.dim), 0i8);
            let scale = quantize_row_i8(norm_emb, &mut guard.rows_i8[start..]);
            guard.scales.push(scale);
        } else {
            self.embedding_data.extend_from_slice(norm_emb);
        }
    }

    /// Maps a dense matrix row `0..N` back to its [`ConceptId`].
    pub fn concept_id_at_row(&self, row: usize) -> Option<ConceptId> {
        self.concept_order.get(row).copied()
    }

    /// Dense ordered slice of registered concept IDs matching `embedding_data` rows.
    pub fn concept_order(&self) -> &[ConceptId] {
        &self.concept_order
    }

    /// Total number of undirected associative synapses across memory.
    pub fn total_synapse_count(&self) -> usize {
        self.synapses.iter().map(Vec::len).sum::<usize>() / 2
    }

    /// Average outgoing synaptic degree across all stored concepts.
    pub fn mean_synapse_degree(&self) -> f32 {
        if self.concept_order.is_empty() {
            return 0.0;
        }
        let sum: usize = self.synapses.iter().map(Vec::len).sum();
        sum as f32 / (self.concept_order.len() as f32)
    }

    /// Maximum outgoing synaptic degree of any concept in memory.
    pub fn max_synapse_degree(&self) -> usize {
        self.synapses.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Prototype vector representing the `Location` semantic category.
    pub fn location_prototype(&self) -> &[f32] {
        &self.location_anchor
    }

    /// Prototype vector representing a given [`SemanticCategory`].
    pub fn category_prototype(&self, category: SemanticCategory) -> Vec<f32> {
        if category == SemanticCategory::Location {
            self.location_anchor.clone()
        } else {
            deterministic_unit_vec(stable_hash(format!("category:{category:?}").as_bytes()), self.dim)
        }
    }

    /// Evaluates a visual embedding against stored visual prototypes grouped by semantic category,
    /// returning top-3 mean cosine similarity for `[Location, PhysicalObject, Action, Property]`.
    pub fn visual_category_similarities(&self, visual_embedding: &[f32]) -> [(SemanticCategory, f32); 4] {
        let targets = [
            SemanticCategory::Location,
            SemanticCategory::PhysicalObject,
            SemanticCategory::Action,
            SemanticCategory::Property,
        ];
        let mut buckets: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        if visual_embedding.len() == self.dim && neuroaxis_core::l2_norm(visual_embedding) > 1e-4 {
            for (&cid, proto) in &self.visual_prototypes {
                let Some(cat) = self.concepts.get(&cid).map(|c| c.category) else {
                    continue;
                };
                if let Some(slot) = targets.iter().position(|&t| t == cat) {
                    let sim = cosine_similarity(visual_embedding, proto);
                    if sim.is_finite() && sim > 0.0 {
                        buckets[slot].push(sim);
                    }
                }
            }
        }
        let mut out = [
            (SemanticCategory::Location, 0.0),
            (SemanticCategory::PhysicalObject, 0.0),
            (SemanticCategory::Action, 0.0),
            (SemanticCategory::Property, 0.0),
        ];
        for (idx, sims) in buckets.iter_mut().enumerate() {
            if sims.is_empty() {
                continue;
            }
            sims.sort_by(|a, b| b.total_cmp(a));
            let take_n = sims.len().min(3);
            let mean = sims[..take_n].iter().sum::<f32>() / (take_n as f32);
            out[idx] = (targets[idx], mean);
        }
        out
    }

    /// Registers a concept with its conceptual embedding and optional visual prototype.
    pub fn insert_concept(
        &mut self,
        category: SemanticCategory,
        canonical_pos: PartOfSpeech,
        definition: Option<String>,
        embedding: Vec<f32>,
        visual_prototype: Option<Vec<f32>>,
        origin_epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        self.insert_concept_with_synset(
            category,
            canonical_pos,
            definition,
            None,
            embedding,
            visual_prototype,
            origin_epoch,
        )
    }

    /// Registers a concept with an optional WordNet synset identifier, conceptual embedding,
    /// and optional visual prototype.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_concept_with_synset(
        &mut self,
        category: SemanticCategory,
        canonical_pos: PartOfSpeech,
        definition: Option<String>,
        synset_key: Option<String>,
        embedding: Vec<f32>,
        visual_prototype: Option<Vec<f32>>,
        origin_epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        if embedding.len() != self.dim {
            return Err(MemoryError::DimensionMismatch {
                expected: self.dim,
                actual: embedding.len(),
            });
        }
        if let Some(ref vis) = visual_prototype {
            if vis.len() != self.dim {
                return Err(MemoryError::DimensionMismatch {
                    expected: self.dim,
                    actual: vis.len(),
                });
            }
        }

        let id = ConceptId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        self.last_observed_epoch = self.last_observed_epoch.max(origin_epoch);

        let node = ConceptNode {
            id,
            category,
            canonical_pos,
            definition,
            synset_key,
            has_visual_prototype: visual_prototype.is_some(),
            origin_epoch,
            provisional: false,
            emergent_category: None,
            origin_modality: None,
            nameless: false,
            exercise_count: 0,
            last_exercised_epoch: origin_epoch,
            stability: 1.0,
            is_ontology_root: false,
        };

        let norm_emb = l2_normalize(&embedding);
        self.concepts.insert(id, node);
        if let Some(reused_row) = self.free_rows.pop() {
            if let Some(slot) = self.concept_order.get_mut(reused_row) {
                *slot = id;
            }
            self.concept_to_row.insert(id, reused_row);
            self.write_row_embedding(reused_row, &norm_emb);
            if let Some(adj) = self.synapses.get_mut(reused_row) {
                adj.clear();
            }
            if !self.dirty_embedding_rows.contains(&reused_row) {
                self.dirty_embedding_rows.push(reused_row);
            }
            self.mark_synapse_row_dirty(reused_row);
        } else {
            let row = self.concept_order.len();
            self.concept_to_row.insert(id, row);
            self.concept_order.push(id);
            self.append_row_embedding(&norm_emb);
            self.synapses.push(Vec::new());
        }
        self.change_tracker.dirty_concepts.insert(id);
        if let Some(vis) = visual_prototype {
            let norm_vis = l2_normalize(&vis);
            self.visual_prototypes.insert(id, norm_vis.clone());
            self.modality_prototypes
                .insert((id, ModalityId::vision()), norm_vis);
            self.change_tracker
                .dirty_modality_prototypes
                .insert((id, ModalityId::vision()));
            self.dirty_vram_modality_prototypes
                .insert((id, ModalityId::vision()));
        }

        Ok(id)
    }

    fn mark_synapse_row_dirty(&mut self, row: usize) {
        self.change_tracker.dirty_synapse_rows.insert(row);
        if self.change_tracker.dirty_synapse_rows.len() > 4096 {
            self.change_tracker.needs_compaction = true;
        }
    }

    /// Registers an irregular morphological exception (`inflected -> base_lemma`) for `lang`.
    pub fn register_inflection(&mut self, lang: LanguageTag, inflected: &str, base_lemma: &str) {
        let inf = normalize_token(inflected);
        let base = normalize_token(base_lemma);
        if !inf.is_empty() && !base.is_empty() && inf != base {
            self.exceptions.insert((lang, inf), base);
            self.change_tracker.exceptions_dirty = true;
        }
    }

    fn pos_match_bonus(&self, cid: ConceptId, hint: PartOfSpeech) -> f32 {
        let actual = self
            .concepts
            .get(&cid)
            .map(|c| c.canonical_pos)
            .unwrap_or(PartOfSpeech::Unknown);
        match hint {
            PartOfSpeech::MotionVerb => match actual {
                PartOfSpeech::MotionVerb => 0.35,
                PartOfSpeech::Verb => 0.20,
                _ => 0.0,
            },
            PartOfSpeech::Verb => match actual {
                PartOfSpeech::MotionVerb => 0.30,
                PartOfSpeech::Verb => 0.25,
                _ => 0.0,
            },
            PartOfSpeech::Noun => match actual {
                PartOfSpeech::Noun | PartOfSpeech::ProperNoun => 0.20,
                _ => 0.0,
            },
            other if other != PartOfSpeech::Unknown && actual == other => 0.25,
            _ => 0.0,
        }
    }

    fn rank_hits_by_pos_and_surface(
        &self,
        hits: &[(ConceptId, f32)],
        lang: &LanguageTag,
        norm: &str,
        pos_hint: Option<PartOfSpeech>,
    ) -> Vec<(ConceptId, f32)> {
        if pos_hint.is_none() && hits.len() <= 1 {
            return hits.to_vec();
        }
        let mut ranked = hits.to_vec();
        ranked.sort_by(|&(cid_a, conf_a), &(cid_b, conf_b)| {
            let pos_a = pos_hint.map_or(0.0, |h| self.pos_match_bonus(cid_a, h));
            let pos_b = pos_hint.map_or(0.0, |h| self.pos_match_bonus(cid_b, h));
            let exact_a = if normalize_token(&self.label_for(cid_a, lang)) == norm {
                0.15
            } else {
                0.0
            };
            let exact_b = if normalize_token(&self.label_for(cid_b, lang)) == norm {
                0.15
            } else {
                0.0
            };
            let score_a = conf_a + pos_a + exact_a;
            let score_b = conf_b + pos_b + exact_b;
            score_b
                .total_cmp(&score_a)
                .then_with(|| conf_b.total_cmp(&conf_a))
                .then_with(|| cid_a.cmp(&cid_b))
        });
        ranked
    }

    fn collect_morphological_hits(
        &self,
        lang: &LanguageTag,
        norm: &str,
    ) -> Vec<(ConceptId, f32)> {
        let mut merged: Vec<(ConceptId, f32)> = Vec::new();
        let mut push_hit = |cid: ConceptId, conf: f32| {
            let canon = self.canonical_id(cid);
            if !self.concepts.contains_key(&canon) {
                return;
            }
            if let Some(ex) = merged.iter_mut().find(|(id, _)| *id == canon) {
                ex.1 = ex.1.max(conf);
            } else {
                merged.push((canon, conf));
            }
        };

        if let Some(base) = self.exceptions.get(&(lang.clone(), norm.to_string())) {
            if let Some(hits) = self.lexicon.get(&(lang.clone(), base.clone())) {
                for &(cid, conf) in hits {
                    push_hit(cid, conf * 0.95);
                }
            }
        }

        let candidates = self.lemma_candidates_with_pos(lang, norm);

        for (candidate, morph_hint) in candidates {
            if candidate == norm {
                continue;
            }
            if let Some(hits) = self.lexicon.get(&(lang.clone(), candidate)) {
                for &(cid, conf) in hits {
                    if let Some(mh) = morph_hint {
                        if self.pos_match_bonus(cid, mh) <= 0.0 {
                            continue;
                        }
                    }
                    push_hit(cid, conf * 0.95);
                }
            }
        }
        merged
    }

    /// Resolves a surface token to candidate `(ConceptId, confidence)` pairs, checking exact
    /// lexical entries first, then registered irregular exceptions, then lemma candidates.
    pub fn resolve_lexeme(&self, lang: &LanguageTag, surface: &str) -> Vec<(ConceptId, f32)> {
        self.resolve_lexeme_with_hint(lang, surface, None)
    }

    /// Resolves a surface token with an optional syntactic POS preference, merging morphological
    /// verb/noun candidates whenever exact surface hits miss `pos_hint` (e.g., `"eu banco"` -> `"bancar"`).
    pub fn resolve_lexeme_with_hint(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
    ) -> Vec<(ConceptId, f32)> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            let needs_morph_union = pos_hint.is_some_and(|hint| {
                !hits
                    .iter()
                    .any(|&(cid, _)| self.pos_match_bonus(cid, hint) > 0.0)
            });
            if !needs_morph_union {
                return self.rank_hits_by_pos_and_surface(hits, lang, &norm, pos_hint);
            }
            let mut combined = hits.to_vec();
            for (cid, conf) in self.collect_morphological_hits(lang, &norm) {
                if let Some(ex) = combined
                    .iter_mut()
                    .find(|(id, _)| self.canonical_id(*id) == cid)
                {
                    ex.1 = ex.1.max(conf);
                } else {
                    combined.push((cid, conf));
                }
            }
            return self.rank_hits_by_pos_and_surface(&combined, lang, &norm, pos_hint);
        }

        let morph_hits = self.collect_morphological_hits(lang, &norm);
        if !morph_hits.is_empty() {
            let mut effective_hint = pos_hint;
            if effective_hint.is_none() {
                let candidates = self.lemma_candidates_with_pos(lang, &norm);
                for (cand, mh) in candidates {
                    if cand != norm
                        && mh.is_some()
                        && self.lexicon.contains_key(&(lang.clone(), cand))
                    {
                        effective_hint = mh;
                        break;
                    }
                }
            }
            return self.rank_hits_by_pos_and_surface(&morph_hits, lang, &norm, effective_hint);
        }
        Vec::new()
    }

    /// Resolves `surface` in `lang` across **both** exact lexical senses and POS-valid
    /// morphological lemmas, ranked by lexical confidence, `pos_hint`, and `512d` latent proximity
    /// (`0.65 * emb_sim + 0.35 * neighbor_synapse_sim`). Returns `(cid, combined_score, latent_sim)`.
    pub fn resolve_lexeme_in_context(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        context_vec: &[f32],
        active_neighbors: &[(ConceptId, f32)],
    ) -> Vec<(ConceptId, f32, f32)> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut pool: Vec<(ConceptId, f32)> = Vec::new();
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            for &(cid, conf) in hits {
                let canon = self.canonical_id(cid);
                if !self.concepts.contains_key(&canon) {
                    continue;
                }
                if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == canon) {
                    ex.1 = ex.1.max(conf);
                } else {
                    pool.push((canon, conf));
                }
            }
        }
        for (cid, conf) in self.collect_morphological_hits(lang, &norm) {
            if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == cid) {
                ex.1 = ex.1.max(conf);
            } else {
                pool.push((cid, conf));
            }
        }
        if pool.is_empty() {
            return Vec::new();
        }

        let has_ctx =
            self.dim > 0 && context_vec.len() == self.dim && l2_norm(context_vec) > 1e-4;
        let norm_ctx = has_ctx.then(|| l2_normalize(context_vec));

        let mut scored: Vec<(ConceptId, f32, f32, f32)> = pool
            .into_iter()
            .map(|(cid, conf)| {
                let emb_sim = norm_ctx
                    .as_ref()
                    .and_then(|nc| self.concept_embedding(cid).map(|e| cosine_similarity(nc, e)))
                    .unwrap_or(0.0);
                let nbr_sim = active_neighbors
                    .iter()
                    .filter(|&&(nid, _)| self.canonical_id(nid) != cid)
                    .map(|&(nid, act)| {
                        (self.synapse_weight(cid, nid) * act.clamp(0.0, 1.0)).clamp(0.0, 1.0)
                    })
                    .fold(0.0f32, f32::max);
                let latent_sim = if has_ctx {
                    (0.65 * emb_sim + 0.35 * nbr_sim).clamp(-1.0, 1.0)
                } else {
                    nbr_sim
                };
                let pos_bonus = pos_hint.map(|h| self.pos_match_bonus(cid, h)).unwrap_or(0.0);
                let combined = conf + pos_bonus + 0.75 * latent_sim;
                (cid, combined, latent_sim, conf)
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        scored
            .into_iter()
            .map(|(cid, combined, lsim, _)| (cid, combined, lsim))
            .collect()
    }

    /// Computes cosine similarity between a normalized active-topic vector and a sense's
    /// embedding plus its hypernym / confirmed-relation / top-synapse neighborhood (`M102`).
    pub fn sense_neighborhood_similarity(&self, cid: ConceptId, norm_topic: &[f32]) -> f32 {
        if self.dim == 0 || norm_topic.len() != self.dim || l2_norm(norm_topic) <= 1e-4 {
            return 0.0;
        }
        let canon = self.canonical_id(cid);
        let direct_sim = self
            .concept_embedding(canon)
            .map(|e| cosine_similarity(norm_topic, e))
            .unwrap_or(0.0);

        let mut nbr_ids: Vec<ConceptId> = Vec::new();
        for &(hid, _) in &self.hypernym_chain(canon, 2) {
            let hc = self.canonical_id(hid);
            if hc != canon && !nbr_ids.contains(&hc) {
                nbr_ids.push(hc);
            }
        }
        for rel in self.all_relations_for(canon) {
            if rel.is_confirmed() && rel.weight > 0.2 {
                let tc = self.canonical_id(rel.target);
                if tc != canon && !nbr_ids.contains(&tc) {
                    nbr_ids.push(tc);
                }
            }
        }
        if nbr_ids.len() < 4 {
            for (nid, _, _) in self.top_neighbors(canon, &LanguageTag::en(), 8) {
                let nc = self.canonical_id(nid);
                if nc != canon && !nbr_ids.contains(&nc) {
                    nbr_ids.push(nc);
                }
            }
        }

        let mut sims: Vec<f32> = nbr_ids
            .into_iter()
            .filter_map(|nid| {
                self.concept_embedding(nid)
                    .map(|e| cosine_similarity(norm_topic, e))
            })
            .collect();
        if sims.is_empty() {
            return direct_sim.clamp(-1.0, 1.0);
        }
        sims.sort_by(|a, b| b.total_cmp(a));
        let top1 = sims[0];
        let k = sims.len().min(3);
        let mean_top3 = sims[..k].iter().sum::<f32>() / k as f32;
        let nbr_emb_sim = 0.5 * top1 + 0.5 * mean_top3;
        (0.45 * direct_sim + 0.55 * nbr_emb_sim).clamp(-1.0, 1.0)
    }

    /// Topic-conditioned lexeme resolution (`M102`). When `surface` is monosemous or no active
    /// topic/neighbors are supplied, delegates identically to [`Self::resolve_lexeme_with_hint`].
    /// When `surface` is polysemous and topic context exists, biases candidate ranking by
    /// cosine similarity between each sense's embedding + neighborhood and the active topic vector
    /// plus direct/1-hop neighbor overlap (zero hardcoded word lists, Invariant 1).
    pub fn resolve_lexeme_with_topic(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        topic_vec: &[f32],
        active_neighbors: &[(ConceptId, f32)],
    ) -> Vec<(ConceptId, f32, f32)> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut pool: Vec<(ConceptId, f32)> = Vec::new();
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            for &(cid, conf) in hits {
                let canon = self.canonical_id(cid);
                if !self.concepts.contains_key(&canon) {
                    continue;
                }
                if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == canon) {
                    ex.1 = ex.1.max(conf);
                } else {
                    pool.push((canon, conf));
                }
            }
        }
        for (cid, conf) in self.collect_morphological_hits(lang, &norm) {
            if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == cid) {
                ex.1 = ex.1.max(conf);
            } else {
                pool.push((cid, conf));
            }
        }
        if pool.is_empty() {
            return Vec::new();
        }

        let has_topic = self.dim > 0 && topic_vec.len() == self.dim && l2_norm(topic_vec) > 1e-4;
        if pool.len() <= 1 || (!has_topic && active_neighbors.is_empty()) {
            return self
                .resolve_lexeme_with_hint(lang, surface, pos_hint)
                .into_iter()
                .map(|(cid, conf)| (cid, conf, 0.0))
                .collect();
        }

        let norm_topic = has_topic.then(|| l2_normalize(topic_vec));

        let mut scored: Vec<(ConceptId, f32, f32, f32)> = pool
            .into_iter()
            .map(|(cid, conf)| {
                let topic_sim = norm_topic
                    .as_ref()
                    .map(|nt| self.sense_neighborhood_similarity(cid, nt))
                    .unwrap_or(0.0);
                let mut nbr_sim = 0.0f32;
                if !active_neighbors.is_empty() {
                    let direct_hyps: Vec<ConceptId> = self
                        .hypernym_chain(cid, 2)
                        .into_iter()
                        .map(|(h, _)| self.canonical_id(h))
                        .collect();
                    let rel_targets: Vec<ConceptId> = self
                        .all_relations_for(cid)
                        .into_iter()
                        .filter(|r| r.is_confirmed() && r.weight > 0.2)
                        .map(|r| self.canonical_id(r.target))
                        .collect();
                    for &(raw_nid, act) in active_neighbors {
                        let nid = self.canonical_id(raw_nid);
                        if nid == cid {
                            continue;
                        }
                        let a = act.clamp(0.0, 1.0);
                        let syn = (self.synapse_weight(cid, nid) * a).clamp(0.0, 1.0);
                        nbr_sim = nbr_sim.max(syn);
                        if direct_hyps.contains(&nid) || rel_targets.contains(&nid) {
                            nbr_sim = nbr_sim.max(0.85 * a);
                        } else if !direct_hyps.is_empty() {
                            let n_hyps = self.hypernym_chain(nid, 1);
                            if n_hyps
                                .iter()
                                .any(|(nh, _)| direct_hyps.contains(&self.canonical_id(*nh)))
                            {
                                nbr_sim = nbr_sim.max(0.85 * a);
                            }
                        }
                    }
                }
                let pos_bonus = pos_hint.map(|h| self.pos_match_bonus(cid, h)).unwrap_or(0.0);
                let combined = conf + pos_bonus + 1.20 * topic_sim + 0.45 * nbr_sim;
                (cid, combined, topic_sim, conf)
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        scored
            .into_iter()
            .map(|(cid, combined, tsim, _)| (cid, combined, tsim))
            .collect()
    }

    /// Returns all distinct canonical [`ConceptId`] senses bound to `surface` in `lang`
    /// (exact entries plus POS-compatible morphological lemma hits).
    pub fn all_senses_for(&self, lang: &LanguageTag, surface: &str) -> Vec<ConceptId> {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return Vec::new();
        }
        let mut senses: Vec<ConceptId> = Vec::new();
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            for &(cid, _) in hits {
                let canon = self.canonical_id(cid);
                if self.concepts.contains_key(&canon) && !senses.contains(&canon) {
                    senses.push(canon);
                }
            }
        }
        for (cid, _) in self.collect_morphological_hits(lang, &norm) {
            if !senses.contains(&cid) {
                senses.push(cid);
            }
        }
        senses
    }

    /// Collects up to `limit` known surface lemmas bound in `lang` whose canonical concept
    /// matches `pos` and `category`.
    pub fn lemmas_for_pos_category(
        &self,
        lang: &LanguageTag,
        pos: PartOfSpeech,
        category: SemanticCategory,
        limit: usize,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for ((entry_lang, surface), hits) in &self.lexicon {
            if entry_lang != lang {
                continue;
            }
            if let Some(&(cid, _)) = hits.first() {
                if let Some(node) = self.concepts.get(&cid) {
                    if node.canonical_pos == pos && node.category == category {
                        out.push(surface.clone());
                    }
                }
            }
        }
        out.sort();
        out.truncate(limit);
        out
    }

    /// Returns metadata for a concept if present (resolving canonical aliases).
    pub fn concept(&self, id: ConceptId) -> Option<&ConceptNode> {
        let cid = self.canonical_id(id);
        self.concepts.get(&cid)
    }

    /// Returns the concept embedding slice if present (resolving canonical aliases).
    pub fn concept_embedding(&self, id: ConceptId) -> Option<&[f32]> {
        let cid = self.canonical_id(id);
        let &row = self.concept_to_row.get(&cid)?;
        let start = row.checked_mul(self.dim)?;
        let end = start.checked_add(self.dim)?;
        self.embedding_data.get(start..end)
    }

    /// Returns the visual prototype embedding for a concept if grounded visually.
    pub fn visual_prototype(&self, id: ConceptId) -> Option<&[f32]> {
        let cid = self.canonical_id(id);
        self.visual_prototypes.get(&cid).map(Vec::as_slice)
    }

    /// Sets or updates a normalized perceptual prototype for `(id, modality)`.
    pub fn set_modality_prototype(
        &mut self,
        id: ConceptId,
        modality: ModalityId,
        proto: Vec<f32>,
    ) -> Result<(), MemoryError> {
        if proto.len() != self.dim {
            return Err(MemoryError::DimensionMismatch {
                expected: self.dim,
                actual: proto.len(),
            });
        }
        let cid = self.canonical_id(id);
        if !self.concepts.contains_key(&cid) {
            return Ok(());
        }
        let norm = l2_normalize(&proto);
        if modality == ModalityId::vision() {
            self.visual_prototypes.insert(cid, norm.clone());
            if let Some(node) = self.concepts.get_mut(&cid) {
                node.has_visual_prototype = true;
            }
            self.change_tracker.dirty_concepts.insert(cid);
        }
        self.modality_prototypes.insert((cid, modality.clone()), norm);
        self.change_tracker
            .dirty_modality_prototypes
            .insert((cid, modality.clone()));
        if modality != ModalityId::text() {
            self.dirty_vram_modality_prototypes.insert((cid, modality));
        }
        Ok(())
    }

    /// Updates a concept's perceptual prototype for `modality` after sleep adapter consolidation,
    /// optionally syncing its primary `embedding_data` row (with dirty VRAM tracking) only while nameless.
    pub fn update_perceptual_embedding(
        &mut self,
        id: ConceptId,
        modality: ModalityId,
        proto: Vec<f32>,
        update_primary_if_nameless: bool,
    ) -> Result<(), MemoryError> {
        let cid = self.canonical_id(id);
        let norm = l2_normalize(&proto);
        self.set_modality_prototype(cid, modality, norm.clone())?;
        if update_primary_if_nameless && self.is_nameless(cid) {
            self.set_concept_embedding(cid, norm);
        }
        Ok(())
    }

    /// Returns all canonical `(ConceptId, prototype)` entries stored for `modality`
    /// (including legacy `visual_prototypes` when `modality == ModalityId::vision()`).
    pub fn modality_prototypes_for(&self, modality: &ModalityId) -> Vec<(ConceptId, Vec<f32>)> {
        let mut by_id: HashMap<ConceptId, Vec<f32>> = HashMap::new();
        for ((cid, mod_id), proto) in &self.modality_prototypes {
            let canon = self.canonical_id(*cid);
            if mod_id == modality && self.concepts.contains_key(&canon) {
                by_id.entry(canon).or_insert_with(|| proto.clone());
            }
        }
        if *modality == ModalityId::vision() {
            for (&cid, proto) in &self.visual_prototypes {
                let canon = self.canonical_id(cid);
                if self.concepts.contains_key(&canon) {
                    by_id.entry(canon).or_insert_with(|| proto.clone());
                }
            }
        }
        let mut out: Vec<(ConceptId, Vec<f32>)> = by_id.into_iter().collect();
        out.sort_by_key(|(cid, _)| *cid);
        out
    }

    /// Returns a sorted, deduplicated list of all non-text modalities that have stored prototypes.
    pub fn active_non_text_modalities(&self) -> Vec<ModalityId> {
        let mut mods: HashSet<ModalityId> = HashSet::new();
        for (cid, mod_id) in self.modality_prototypes.keys() {
            let canon = self.canonical_id(*cid);
            if *mod_id != ModalityId::text() && self.concepts.contains_key(&canon) {
                mods.insert(mod_id.clone());
            }
        }
        if self
            .visual_prototypes
            .keys()
            .any(|cid| self.concepts.contains_key(&self.canonical_id(*cid)))
        {
            mods.insert(ModalityId::vision());
        }
        let mut out: Vec<ModalityId> = mods.into_iter().collect();
        out.sort();
        out
    }

    /// Drains pending `(ConceptId, ModalityId)` prototype upserts and full-modality rebuild triggers
    /// for incremental [`VramMemoryIndex`](../neuroaxis_workspace/struct.VramMemoryIndex.html) sync
    /// without clearing WAL delta change tracking.
    pub fn take_dirty_vram_modality_updates(&mut self) -> (Vec<(ConceptId, ModalityId)>, Vec<ModalityId>) {
        let updates: Vec<(ConceptId, ModalityId)> =
            self.dirty_vram_modality_prototypes.drain().collect();
        let mut rebuilds: Vec<ModalityId> = self.dirty_vram_modality_removals.drain().collect();
        rebuilds.sort();
        rebuilds.dedup();
        (updates, rebuilds)
    }

    /// Returns the perceptual prototype embedding stored for `(id, modality)` if present.
    pub fn modality_prototype(&self, id: ConceptId, modality: &ModalityId) -> Option<&[f32]> {
        let cid = self.canonical_id(id);
        if let Some(p) = self.modality_prototypes.get(&(cid, modality.clone())) {
            return Some(p.as_slice());
        }
        if *modality == ModalityId::vision() {
            return self.visual_prototypes.get(&cid).map(Vec::as_slice);
        }
        None
    }

    /// Matches `embedding` against all live concepts holding a prototype in `modality`.
    pub fn match_modality_prototype(
        &self,
        modality: &ModalityId,
        embedding: &[f32],
        min_similarity: f32,
    ) -> Vec<(ConceptId, f32)> {
        if embedding.len() != self.dim || l2_norm(embedding) <= 1e-4 {
            return Vec::new();
        }
        let mut matches: Vec<(ConceptId, f32)> = self
            .modality_prototypes
            .iter()
            .filter_map(|((cid, mod_id), proto)| {
                if mod_id != modality || !self.concepts.contains_key(cid) {
                    return None;
                }
                let sim = cosine_similarity(embedding, proto);
                (sim >= min_similarity).then_some((*cid, sim))
            })
            .collect();
        if *modality == ModalityId::vision() && matches.is_empty() {
            for (&cid, proto) in &self.visual_prototypes {
                if !self.concepts.contains_key(&cid) {
                    continue;
                }
                let sim = cosine_similarity(embedding, proto);
                if sim >= min_similarity {
                    matches.push((cid, sim));
                }
            }
        }
        matches.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        matches
    }

    /// Matches an incoming perceptual vector against existing prototypes in `modality`, or
    /// induces a brand-new **nameless** perceptual concept when unfamiliar (`best_sim < match_threshold`).
    /// Returns `(concept_id, similarity, was_induced)`.
    pub fn match_or_induce_perceptual_concept(
        &mut self,
        modality: ModalityId,
        embedding: &[f32],
        match_threshold: f32,
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<(ConceptId, f32, bool), MemoryError> {
        self.match_or_induce_perceptual_concept_with_hint(
            modality,
            embedding,
            match_threshold,
            active_neighbors,
            epoch,
            None,
        )
    }

    /// Variant of [`Self::match_or_induce_perceptual_concept`] accepting an optional GPU-precomputed
    /// top match `Some(hit)` (or `Some(None)` when VRAM already confirmed no prototype met threshold).
    pub fn match_or_induce_perceptual_concept_with_hint(
        &mut self,
        modality: ModalityId,
        embedding: &[f32],
        match_threshold: f32,
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
        precomputed_best: Option<Option<(ConceptId, f32)>>,
    ) -> Result<(ConceptId, f32, bool), MemoryError> {
        if embedding.len() != self.dim {
            return Err(MemoryError::DimensionMismatch {
                expected: self.dim,
                actual: embedding.len(),
            });
        }
        let norm = l2_normalize(embedding);
        if l2_norm(&norm) <= 1e-4 {
            return Err(MemoryError::DimensionMismatch {
                expected: self.dim,
                actual: 0,
            });
        }

        let best_hit = match precomputed_best {
            Some(Some((raw_cid, sim))) => {
                let canon = self.canonical_id(raw_cid);
                (sim >= match_threshold && self.concepts.contains_key(&canon))
                    .then_some((canon, sim))
            }
            Some(None) => None,
            None => self
                .match_modality_prototype(&modality, &norm, match_threshold)
                .first()
                .copied(),
        };
        if let Some((best_cid, best_sim)) = best_hit {
            if self
                .concepts
                .get(&best_cid)
                .map(|n| n.nameless)
                .unwrap_or(false)
            {
                if let Some(old_proto) = self.modality_prototype(best_cid, &modality).map(ToOwned::to_owned) {
                    let blended = blend_unit_vecs(&[(&old_proto, 0.90), (&norm, 0.10)], self.dim);
                    self.set_modality_prototype(best_cid, modality, blended)?;
                }
                if let Some(old_emb) = self.concept_embedding(best_cid).map(ToOwned::to_owned) {
                    let updated_emb = blend_unit_vecs(&[(&old_emb, 0.90), (&norm, 0.10)], self.dim);
                    self.set_concept_embedding(best_cid, updated_emb);
                }
            }
            self.touch_concept_sighting(best_cid, epoch);
            return Ok((best_cid, best_sim, false));
        }

        let vis_opt = if modality == ModalityId::vision() {
            Some(norm.clone())
        } else {
            None
        };
        let new_id = self.insert_concept(
            SemanticCategory::Unknown,
            PartOfSpeech::Unknown,
            None,
            norm.clone(),
            vis_opt,
            epoch,
        )?;
        if let Some(node) = self.concepts.get_mut(&new_id) {
            node.origin_modality = Some(modality.clone());
            node.nameless = true;
        }
        self.set_modality_prototype(new_id, modality, norm)?;
        self.quarantine.insert(
            new_id,
            QuarantineEntry {
                created_epoch: epoch,
                last_seen_epoch: epoch,
                sightings: 1,
                sleep_cycles_survived: 0,
                stability_score: 1.0,
                is_noise_like: false,
                corpus_origin: false,
                distinct_documents: 1,
                last_document_seq: self.document_seq,
            },
        );
        self.change_tracker.dirty_concepts.insert(new_id);
        self.change_tracker.dirty_quarantine.insert(new_id);
        for &(nbr, act) in active_neighbors {
            if act > 0.15 {
                self.add_synapse(new_id, nbr, (0.35 * act).clamp(0.15, 0.70));
            }
        }
        Ok((new_id, 1.0, true))
    }

    /// Looks up all `(ConceptId, confidence)` bindings for `(lang, surface)`.
    pub fn lookup_lexeme(&self, lang: &LanguageTag, surface: &str) -> Option<&[(ConceptId, f32)]> {
        let key = (lang.clone(), normalize_token(surface));
        self.lexicon.get(&key).map(Vec::as_slice)
    }

    /// Returns all `(surface, confidence)` lexemes bound to `(cid, lang)` in O(1).
    pub fn lexemes_for_concept(&self, cid: ConceptId, lang: &LanguageTag) -> &[(String, f32)] {
        let canon = self.canonical_id(cid);
        self.reverse_lexicon
            .get(&(canon, lang.clone()))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Returns the canonical `PartOfSpeech` for the highest-confidence concept bound to `surface`.
    pub fn primary_pos(&self, lang: &LanguageTag, surface: &str) -> Option<PartOfSpeech> {
        let hits = self.lookup_lexeme(lang, surface)?;
        let top_id = hits.first()?.0;
        self.concepts.get(&top_id).map(|c| c.canonical_pos)
    }

    /// Rebuilds the derived O(1) fallback label index from `canonical_labels` and `reverse_lexicon`.
    fn rebuild_any_label_index(&mut self) {
        self.any_label_index.clear();
        for ((cid, _lang), canon) in &self.canonical_labels {
            if !canon.is_empty() {
                self.any_label_index
                    .entry(*cid)
                    .or_insert_with(|| canon.clone());
            }
        }
        for ((cid, _lang), entries) in &self.reverse_lexicon {
            if let Some((word, _)) = entries.first() {
                if !word.is_empty() {
                    self.any_label_index
                        .entry(*cid)
                        .or_insert_with(|| word.clone());
                }
            }
        }
    }

    /// Registers the preferred canonical display lemma for `(id, lang)` so `label_for`
    /// surfaces the human-natural headword (e.g. `"walk"`, `"open"`) over rare synonyms.
    pub fn set_canonical_label(&mut self, id: ConceptId, lang: LanguageTag, label: &str) {
        let cid = self.canonical_id(id);
        let normalized = normalize_token(label);
        if !normalized.is_empty() && self.concepts.contains_key(&cid) {
            self.any_label_index
                .entry(cid)
                .or_insert_with(|| normalized.clone());
            self.canonical_labels.insert((cid, lang.clone()), normalized);
            self.change_tracker.dirty_canonical_labels.insert((cid, lang));
        }
    }

    /// Returns the explicitly registered canonical display label for `(id, lang)`, if set.
    pub fn canonical_label(&self, id: ConceptId, lang: &LanguageTag) -> Option<&str> {
        let cid = self.canonical_id(id);
        self.canonical_labels
            .get(&(cid, lang.clone()))
            .map(String::as_str)
    }

    /// Returns a human-readable label for `id` in `preferred_lang`, preferring canonical headwords,
    /// falling back to `"en"`, `[modality:id]` for nameless concepts, other bound languages, or `id`.
    /// Boosts an ephemeral per-dialogue lexical priming weight for `(id, lang, surface)` (`M97`, `R-242`).
    pub fn prime_lexeme(&mut self, id: ConceptId, lang: LanguageTag, surface: &str, boost: f32) {
        let cid = self.canonical_id(id);
        let norm = normalize_token(surface);
        if norm.is_empty() || !self.concepts.contains_key(&cid) || !boost.is_finite() || boost <= 0.0 {
            return;
        }
        let entries = self.lexical_priming.entry((cid, lang)).or_default();
        if let Some((_, w)) = entries.iter_mut().find(|(s, _)| s == &norm) {
            *w = (*w + boost).min(2.5);
        } else {
            entries.push((norm, boost.min(2.5)));
        }
        entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries.truncate(4);
    }

    /// Decays all ephemeral per-dialogue lexical priming weights by `factor` and prunes weak entries.
    pub fn decay_lexical_priming(&mut self, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            self.lexical_priming.clear();
            return;
        }
        let f = factor.clamp(0.0, 1.0);
        self.lexical_priming.retain(|_, entries| {
            for (_, w) in entries.iter_mut() {
                *w *= f;
            }
            entries.retain(|(_, w)| *w >= 0.15);
            !entries.is_empty()
        });
    }

    /// Returns the highest-weighted primed surface for `(id, lang)` if above the mirror threshold.
    pub fn primed_label(&self, id: ConceptId, lang: &LanguageTag) -> Option<&str> {
        let cid = self.canonical_id(id);
        self.lexical_priming
            .get(&(cid, lang.clone()))
            .and_then(|v| v.first())
            .filter(|(_, w)| *w >= 0.20)
            .map(|(s, _)| s.as_str())
    }

    /// Returns the active primed surface if present, else the persisted canonical label (`M97`).
    pub fn preferred_label(&self, id: ConceptId, lang: &LanguageTag) -> Option<&str> {
        self.primed_label(id, lang)
            .or_else(|| self.canonical_label(id, lang))
    }

    /// Clears all ephemeral per-dialogue lexical priming weights (e.g. on dialogue boundary reset).
    pub fn clear_lexical_priming(&mut self) {
        self.lexical_priming.clear();
    }

    pub fn label_for(&self, id: ConceptId, preferred_lang: &LanguageTag) -> String {
        let cid = self.canonical_id(id);
        if let Some(primed) = self.primed_label(cid, preferred_lang) {
            return primed.to_string();
        }
        if let Some(canon) = self.canonical_labels.get(&(cid, preferred_lang.clone())) {
            return canon.clone();
        }
        if let Some(entries) = self.reverse_lexicon.get(&(cid, preferred_lang.clone())) {
            if let Some((word, _)) = entries.first() {
                return word.clone();
            }
        }
        if let Some(canon) = self.canonical_labels.get(&(cid, LanguageTag::en())) {
            return canon.clone();
        }
        if let Some(entries) = self.reverse_lexicon.get(&(cid, LanguageTag::en())) {
            if let Some((word, _)) = entries.first() {
                return word.clone();
            }
        }
        if self.concepts.get(&cid).is_some_and(|n| n.nameless) {
            if let Some(Some(mod_id)) = self.concepts.get(&cid).map(|n| &n.origin_modality) {
                return format!("[{mod_id}:{cid}]");
            }
            return format!("{cid}");
        }
        if let Some(fallback) = self.any_label_index.get(&cid) {
            return fallback.clone();
        }
        if let Some(Some(mod_id)) = self.concepts.get(&cid).map(|n| &n.origin_modality) {
            return format!("[{mod_id}:{cid}]");
        }
        format!("{cid}")
    }

    /// Returns a surface label strictly verified in `lang` (primed → canonical → reverse lexicon),
    /// with **zero** cross-language fallback to English or other languages (`M138`).
    pub fn label_exact_lang(&self, id: ConceptId, lang: &LanguageTag) -> Option<&str> {
        let cid = self.canonical_id(id);
        if let Some(primed) = self.primed_label(cid, lang) {
            return Some(primed);
        }
        if let Some(canon) = self.canonical_labels.get(&(cid, lang.clone())) {
            return Some(canon.as_str());
        }
        if let Some(entries) = self.reverse_lexicon.get(&(cid, lang.clone())) {
            if let Some((word, _)) = entries.first() {
                return Some(word.as_str());
            }
        }
        None
    }

    /// Binds or strengthens `(lang, surface) -> concept` online without retraining neural weights.
    pub fn bind_lexeme_hebbian(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        concept: ConceptId,
        confidence_delta: f32,
    ) -> f32 {
        let normalized = normalize_token(surface);
        let concept = self.canonical_id(concept);
        if normalized.is_empty() || !self.concepts.contains_key(&concept) {
            return 0.0;
        }
        if let Some(node) = self.concepts.get_mut(&concept) {
            node.nameless = false;
        }
        self.change_tracker.dirty_concepts.insert(concept);
        self.change_tracker
            .dirty_lexemes
            .insert((lang.clone(), normalized.clone()));

        let entries = self.lexicon.entry((lang.clone(), normalized.clone())).or_default();
        let new_conf = if let Some(existing) = entries.iter_mut().find(|(cid, _)| *cid == concept) {
            existing.1 = (existing.1 + confidence_delta).clamp(0.0, 1.0);
            existing.1
        } else {
            let c = confidence_delta.clamp(0.0, 1.0);
            entries.push((concept, c));
            c
        };
        entries.sort_by(|a, b| b.1.total_cmp(&a.1));

        let rev = self.reverse_lexicon.entry((concept, lang)).or_default();
        if let Some(existing) = rev.iter_mut().find(|(w, _)| *w == normalized) {
            existing.1 = new_conf;
        } else {
            rev.push((normalized.clone(), new_conf));
        }
        rev.sort_by(|a, b| b.1.total_cmp(&a.1));
        self.any_label_index
            .entry(concept)
            .or_insert(normalized);

        new_conf
    }

    fn upsert_directed_synapse(&mut self, row: usize, target: ConceptId, weight: f32) {
        if let Some(adj) = self.synapses.get_mut(row) {
            if let Some(existing) = adj.iter_mut().find(|(cid, _)| *cid == target) {
                existing.1 = weight;
            } else {
                adj.push((target, weight));
            }
        }
    }

    /// Adds or reinforces a symmetric associative synapse between two concepts.
    pub fn add_synapse(&mut self, a: ConceptId, b: ConceptId, weight: f32) {
        let a = self.canonical_id(a);
        let b = self.canonical_id(b);
        if a == b {
            return;
        }
        let (Some(&row_a), Some(&row_b)) = (self.concept_to_row.get(&a), self.concept_to_row.get(&b))
        else {
            return;
        };
        let clamped = weight.clamp(0.0, 1.0);
        self.upsert_directed_synapse(row_a, b, clamped);
        self.upsert_directed_synapse(row_b, a, clamped);
        self.mark_synapse_row_dirty(row_a);
        self.mark_synapse_row_dirty(row_b);
    }

    /// Returns the synaptic weight between `a` and `b`.
    pub fn synapse_weight(&self, a: ConceptId, b: ConceptId) -> f32 {
        let a = self.canonical_id(a);
        let b = self.canonical_id(b);
        let Some(&row_a) = self.concept_to_row.get(&a) else {
            return 0.0;
        };
        self.synapses
            .get(row_a)
            .and_then(|adj| adj.iter().find(|(cid, _)| *cid == b).map(|(_, w)| *w))
            .unwrap_or(0.0)
    }

    fn strengthen_hebbian_counting(
        &mut self,
        activations: &[(ConceptId, f32)],
        lr: f32,
        decay: f32,
    ) -> usize {
        let mut strengthened = 0usize;
        for (i, &(ci, ai)) in activations.iter().enumerate() {
            if ai <= 0.0 {
                continue;
            }
            for &(cj, aj) in activations.iter().skip(i + 1) {
                if ci == cj || aj <= 0.0 {
                    continue;
                }
                if !self.concepts.contains_key(&ci) || !self.concepts.contains_key(&cj) {
                    continue;
                }
                let prev = self.synapse_weight(ci, cj);
                let updated = ((1.0 - decay) * prev + lr * ai * aj).clamp(0.0, 1.0);
                self.add_synapse(ci, cj, updated);
                if updated > prev + 1e-6 {
                    strengthened += 1;
                }
            }
        }
        strengthened
    }

    /// Bounded online Hebbian update over co-active concepts in the current epoch.
    pub fn strengthen_hebbian(&mut self, activations: &[(ConceptId, f32)], lr: f32, decay: f32) {
        let _ = self.strengthen_hebbian_counting(activations, lr, decay);
    }

    /// Stores a context vector snapshot in the bounded episodic Modern Hopfield ring buffer.
    pub fn store_episode(&mut self, context_vec: Vec<f32>) {
        self.store_episodic_trace(context_vec, Vec::new(), 0.0, 0);
    }

    /// Stores a full episodic trace (context vector, co-active concepts, surprise, and epoch)
    /// for both Modern Hopfield retrieval and offline sleep replay.
    pub fn store_episodic_trace(
        &mut self,
        context_vec: Vec<f32>,
        active_concepts: Vec<(ConceptId, f32)>,
        prediction_surprise: f32,
        epoch: u64,
    ) {
        self.store_episodic_trace_with_modalities(
            context_vec,
            active_concepts,
            prediction_surprise,
            epoch,
            Vec::new(),
        );
    }

    /// Stores a full episodic trace annotated with the active sensory [`ModalityId`]s present at `epoch`.
    pub fn store_episodic_trace_with_modalities(
        &mut self,
        context_vec: Vec<f32>,
        active_concepts: Vec<(ConceptId, f32)>,
        prediction_surprise: f32,
        epoch: u64,
        modalities: Vec<ModalityId>,
    ) {
        self.store_episodic_trace_with_modalities_and_timestamp(
            context_vec,
            active_concepts,
            prediction_surprise,
            epoch,
            modalities,
            0,
        );
    }

    /// Stores a full episodic trace annotated with active [`ModalityId`]s and wall-clock `timestamp_unix_secs`.
    pub fn store_episodic_trace_with_modalities_and_timestamp(
        &mut self,
        context_vec: Vec<f32>,
        active_concepts: Vec<(ConceptId, f32)>,
        prediction_surprise: f32,
        epoch: u64,
        modalities: Vec<ModalityId>,
        timestamp_unix_secs: u64,
    ) {
        self.store_episodic_trace_with_affect(
            context_vec,
            active_concepts,
            prediction_surprise,
            epoch,
            modalities,
            timestamp_unix_secs,
            0.0,
            0.0,
        );
    }

    /// Stores a full episodic trace annotated with modalities, wall-clock timestamp, and
    /// affective salience `(affect_valence, affect_pain)` (`M32`) for valence-weighted sleep replay.
    #[allow(clippy::too_many_arguments)]
    pub fn store_episodic_trace_with_affect(
        &mut self,
        context_vec: Vec<f32>,
        active_concepts: Vec<(ConceptId, f32)>,
        prediction_surprise: f32,
        epoch: u64,
        modalities: Vec<ModalityId>,
        timestamp_unix_secs: u64,
        affect_valence: f32,
        affect_pain: f32,
    ) {
        if context_vec.len() != self.dim || self.max_episodes == 0 {
            return;
        }
        let normalized = l2_normalize(&context_vec);
        while self.episodes.len() >= self.max_episodes {
            self.evict_oldest_episode();
        }
        let clean_surprise = if prediction_surprise.is_finite() {
            prediction_surprise.max(0.0)
        } else {
            0.0
        };
        let clean_valence = if affect_valence.is_finite() {
            affect_valence.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let clean_pain = if affect_pain.is_finite() {
            affect_pain.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let mut clean_mods = modalities;
        clean_mods.sort();
        clean_mods.dedup();
        self.last_observed_epoch = self.last_observed_epoch.max(epoch);
        self.record_observed_unix_secs(timestamp_unix_secs);
        let ep = EpisodicTrace {
            context_vec: normalized,
            active_concepts,
            prediction_surprise: clean_surprise,
            origin_epoch: epoch,
            replay_count: 0,
            consolidated: false,
            modalities: clean_mods,
            timestamp_unix_secs,
            affect_valence: clean_valence,
            affect_pain: clean_pain,
            document_seq: self.document_seq,
            roles: EpisodeRoles::default(),
            speaker_id: None,
            heard_prosody_valence: None,
        };
        if self.change_tracker.episodes_written.len() >= self.max_episodes {
            self.change_tracker.episodes_written.remove(0);
        }
        self.change_tracker.episodes_written.push(ep.clone());
        self.episodes.push_back(ep);
    }

    /// Returns the active document/discourse sequence counter stamped onto newly stored episodes.
    pub fn current_document_seq(&self) -> u64 {
        self.document_seq
    }

    /// Returns the highest epoch observed or persisted in this memory.
    pub fn last_observed_epoch(&self) -> u64 {
        self.last_observed_epoch
    }

    /// Attaches construction-grammar [`EpisodeRoles`] to the most recently stored episodic trace.
    pub fn set_latest_episode_roles(&mut self, roles: EpisodeRoles) {
        if roles.is_empty() {
            return;
        }
        if let Some(ep) = self.episodes.back_mut() {
            ep.roles = roles.clone();
        }
        if let Some(ep) = self.change_tracker.episodes_written.last_mut() {
            ep.roles = roles;
        }
    }

    fn hopfield_retrieve_with_bias(
        &self,
        query: &[f32],
        beta: f32,
        bias_fn: impl Fn(&EpisodicTrace) -> f32,
    ) -> Vec<f32> {
        if self.episodes.is_empty() || query.len() != self.dim {
            return vec![0.0; self.dim];
        }
        let q = l2_normalize(query);
        let mut logits = Vec::with_capacity(self.episodes.len());
        let mut max_logit = f32::NEG_INFINITY;
        for ep in &self.episodes {
            let dot: f32 = q
                .iter()
                .zip(ep.context_vec.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let logit = beta * dot + bias_fn(ep);
            if logit > max_logit {
                max_logit = logit;
            }
            logits.push(logit);
        }

        let mut weights = Vec::with_capacity(logits.len());
        let mut sum_w = 0.0f32;
        for l in logits {
            let w = (l - max_logit).exp();
            sum_w += w;
            weights.push(w);
        }
        if sum_w <= 1e-8 || !sum_w.is_finite() {
            return vec![0.0; self.dim];
        }

        let mut out = vec![0.0f32; self.dim];
        for (ep, w) in self.episodes.iter().zip(weights.iter()) {
            let p = *w / sum_w;
            for (dst, &src) in out.iter_mut().zip(ep.context_vec.iter()) {
                *dst += p * src;
            }
        }
        l2_normalize(&out)
    }

    /// Modern Hopfield retrieval over stored episodic context vectors:
    /// $\text{softmax}(\beta \langle q, E^T \rangle) E$.
    pub fn hopfield_retrieve(&self, query: &[f32], beta: f32) -> Vec<f32> {
        self.hopfield_retrieve_with_bias(query, beta, |_| 0.0)
    }

    /// Recency-biased Modern Hopfield retrieval adding an exponential wall-clock recency bonus
    /// for timestamped episodes while leaving legacy `timestamp_unix_secs == 0` traces unpenalized.
    pub fn hopfield_retrieve_recency_weighted(
        &self,
        query: &[f32],
        beta: f32,
        now_unix_secs: u64,
        recency_weight: f32,
        half_life_secs: f32,
    ) -> Vec<f32> {
        self.hopfield_retrieve_with_bias(query, beta, |ep| {
            if now_unix_secs > 0
                && ep.timestamp_unix_secs > 0
                && recency_weight > 0.0
                && recency_weight.is_finite()
                && half_life_secs.is_finite()
                && half_life_secs > 1e-3
            {
                let age_secs = now_unix_secs.saturating_sub(ep.timestamp_unix_secs) as f32;
                recency_weight * (-age_secs * std::f32::consts::LN_2 / half_life_secs).exp()
            } else {
                0.0
            }
        })
    }

    fn episode_matches_any_concept(&self, ep: &EpisodicTrace, targets: &[ConceptId]) -> bool {
        if targets.is_empty() {
            return false;
        }
        ep.active_concepts.iter().any(|&(c, w)| {
            w > 0.0 && {
                let canon = self.canonical_id(c);
                targets.contains(&canon)
            }
        })
    }

    /// Returns the most recent episodic trace involving canonical `target`.
    pub fn latest_episode_for_concept(&self, target: ConceptId) -> Option<&EpisodicTrace> {
        let canon = self.canonical_id(target);
        self.latest_episode_for_any_concept(&[canon])
    }

    /// Returns the most recent episodic trace involving any canonical concept in `targets`.
    pub fn latest_episode_for_any_concept(&self, targets: &[ConceptId]) -> Option<&EpisodicTrace> {
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        self.episodes
            .iter()
            .rev()
            .find(|ep| self.episode_matches_any_concept(ep, &canons))
    }

    /// Returns up to `limit` immediately preceding episodes (newest-first) before the latest
    /// occurrence of canonical `target`.
    pub fn episodes_before_concept(&self, target: ConceptId, limit: usize) -> Vec<&EpisodicTrace> {
        let canon = self.canonical_id(target);
        self.episodes_before_any_concept(&[canon], limit)
    }

    /// Returns up to `limit` immediately preceding episodes (newest-first) before the latest
    /// occurrence of any canonical concept in `targets`.
    pub fn episodes_before_any_concept(
        &self,
        targets: &[ConceptId],
        limit: usize,
    ) -> Vec<&EpisodicTrace> {
        if limit == 0 || self.episodes.is_empty() || targets.is_empty() {
            return Vec::new();
        }
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        let Some(idx) = self
            .episodes
            .iter()
            .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
        else {
            return Vec::new();
        };
        self.episodes.range(0..idx).rev().take(limit).collect()
    }

    /// Returns up to `limit` subsequent episodes (chronological order) following the latest
    /// occurrence of canonical `target` that has subsequent episodes (falling back to latest occurrence).
    pub fn episodes_after_concept(&self, target: ConceptId, limit: usize) -> Vec<&EpisodicTrace> {
        let canon = self.canonical_id(target);
        self.episodes_after_any_concept(&[canon], limit)
    }

    /// Returns up to `limit` subsequent episodes (chronological order) following the latest
    /// occurrence of any canonical concept in `targets` that has subsequent episodes.
    pub fn episodes_after_any_concept(
        &self,
        targets: &[ConceptId],
        limit: usize,
    ) -> Vec<&EpisodicTrace> {
        if limit == 0 || self.episodes.is_empty() || targets.is_empty() {
            return Vec::new();
        }
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        let len = self.episodes.len();
        let Some(idx) = self
            .episodes
            .iter()
            .enumerate()
            .rev()
            .find(|(i, ep)| *i + 1 < len && self.episode_matches_any_concept(ep, &canons))
            .map(|(i, _)| i)
            .or_else(|| {
                self.episodes
                    .iter()
                    .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
            })
        else {
            return Vec::new();
        };
        ((idx + 1)..len)
            .take(limit)
            .filter_map(|i| self.episodes.get(i))
            .collect()
    }

    fn chapter_matches_any_concept(&self, ch: &EpisodicChapter, canons: &[ConceptId]) -> bool {
        if canons.is_empty() {
            return false;
        }
        if self.merged_into.is_empty() {
            canons
                .iter()
                .any(|c| ch.all_concept_ids.binary_search(c).is_ok())
        } else {
            ch.all_concept_ids.iter().any(|&raw| {
                let canon = self.canonical_id(raw);
                canons.contains(&canon)
            })
        }
    }

    fn hydrate_chapter_episodes(&self, ch: &EpisodicChapter) -> Vec<EpisodicTrace> {
        if let (Some(path), Some(offset)) = (self.cold_archive_path.as_deref(), ch.cold_archive_offset) {
            if ch.cold_archive_len > 0 {
                if let Ok(eps) =
                    ColdEpisodeArchive::read_chapter_episodes(path, offset, ch.cold_archive_len)
                {
                    if !eps.is_empty() {
                        return eps;
                    }
                }
            }
        }
        vec![EpisodicTrace {
            context_vec: ch.centroid_vec.clone(),
            active_concepts: ch.key_concepts.clone(),
            prediction_surprise: ch.mean_surprise,
            origin_epoch: ch.end_epoch,
            replay_count: 1,
            consolidated: true,
            modalities: ch.modalities.clone(),
            timestamp_unix_secs: ch.end_unix_secs,
            affect_valence: ch.mean_valence,
            affect_pain: 0.0,
            document_seq: 0,
            roles: ch.roles_summary.last().cloned().unwrap_or_default(),
            speaker_id: ch.speaker_ids.first().copied(),
            heard_prosody_valence: ch.mean_heard_prosody_valence,
        }]
    }

    /// Two-tier hierarchical episodic lookup (`M61`): searches the fast Modern Hopfield ring first
    /// (zero disk I/O), then staging, then compressed [`EpisodicChapter`]s newest-first with
    /// on-demand hydration from `cold_episodes.cborlog`.
    pub fn latest_episode_hierarchical(&self, targets: &[ConceptId]) -> Option<EpisodicTrace> {
        if targets.is_empty() {
            return None;
        }
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        if let Some(ep) = self
            .episodes
            .iter()
            .rev()
            .find(|ep| self.episode_matches_any_concept(ep, &canons))
        {
            return Some(ep.clone());
        }
        if !self.episodic_compression_cfg.enabled {
            return None;
        }
        if let Some(ep) = self
            .evicted_staging
            .iter()
            .rev()
            .find(|ep| self.episode_matches_any_concept(ep, &canons))
        {
            return Some(ep.clone());
        }
        for ch in self.episodic_chapters.iter().rev() {
            if self.chapter_matches_any_concept(ch, &canons) {
                let hydrated = self.hydrate_chapter_episodes(ch);
                if let Some(ep) = hydrated
                    .into_iter()
                    .rev()
                    .find(|ep| self.episode_matches_any_concept(ep, &canons))
                {
                    return Some(ep);
                }
            }
        }
        None
    }

    /// Two-tier hierarchical predecessor lookup (`M61`): returns up to `limit` immediately preceding
    /// episodes (newest-first) before the latest occurrence of any concept in `targets`, crossing
    /// seamlessly from the fast ring into staging and archived [`EpisodicChapter`]s.
    pub fn episodes_before_hierarchical(
        &self,
        targets: &[ConceptId],
        limit: usize,
    ) -> Vec<EpisodicTrace> {
        if limit == 0 || targets.is_empty() {
            return Vec::new();
        }
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        // Tier 1: fast ring
        if let Some(idx) = self
            .episodes
            .iter()
            .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
        {
            let mut out: Vec<EpisodicTrace> = self
                .episodes
                .range(0..idx)
                .rev()
                .take(limit)
                .cloned()
                .collect();
            if out.len() < limit && self.episodic_compression_cfg.enabled {
                for ep in self.evicted_staging.iter().rev() {
                    if out.len() >= limit {
                        break;
                    }
                    out.push(ep.clone());
                }
                for ch in self.episodic_chapters.iter().rev() {
                    if out.len() >= limit {
                        break;
                    }
                    for ep in self.hydrate_chapter_episodes(ch).into_iter().rev() {
                        if out.len() >= limit {
                            break;
                        }
                        out.push(ep);
                    }
                }
            }
            return out;
        }
        if !self.episodic_compression_cfg.enabled {
            return Vec::new();
        }
        // Staging buffer
        if let Some(idx) = self
            .evicted_staging
            .iter()
            .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
        {
            let mut out: Vec<EpisodicTrace> = self.evicted_staging[0..idx]
                .iter()
                .rev()
                .take(limit)
                .cloned()
                .collect();
            for ch in self.episodic_chapters.iter().rev() {
                if out.len() >= limit {
                    break;
                }
                for ep in self.hydrate_chapter_episodes(ch).into_iter().rev() {
                    if out.len() >= limit {
                        break;
                    }
                    out.push(ep);
                }
            }
            return out;
        }
        // Tier 2: archived chapters newest-first
        for ch_idx in (0..self.episodic_chapters.len()).rev() {
            if !self.chapter_matches_any_concept(&self.episodic_chapters[ch_idx], &canons) {
                continue;
            }
            let hydrated = self.hydrate_chapter_episodes(&self.episodic_chapters[ch_idx]);
            if let Some(pos) = hydrated
                .iter()
                .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
            {
                let mut out: Vec<EpisodicTrace> = hydrated[0..pos]
                    .iter()
                    .rev()
                    .take(limit)
                    .cloned()
                    .collect();
                let mut prev_ch = ch_idx;
                while out.len() < limit && prev_ch > 0 {
                    prev_ch -= 1;
                    for ep in self
                        .hydrate_chapter_episodes(&self.episodic_chapters[prev_ch])
                        .into_iter()
                        .rev()
                    {
                        if out.len() >= limit {
                            break;
                        }
                        out.push(ep);
                    }
                }
                return out;
            }
        }
        Vec::new()
    }

    /// Two-tier hierarchical successor lookup (`M61`): returns up to `limit` immediately following
    /// episodes (chronological order) after the latest occurrence of any concept in `targets`,
    /// crossing seamlessly from archived [`EpisodicChapter`]s into subsequent chapters, staging,
    /// and the fast ring.
    pub fn episodes_after_hierarchical(
        &self,
        targets: &[ConceptId],
        limit: usize,
    ) -> Vec<EpisodicTrace> {
        if limit == 0 || targets.is_empty() {
            return Vec::new();
        }
        let canons: Vec<ConceptId> = targets.iter().map(|&c| self.canonical_id(c)).collect();
        // Tier 1: fast ring
        let fast = self.episodes_after_any_concept(&canons, limit);
        if !fast.is_empty() {
            return fast.into_iter().cloned().collect();
        }
        if !self.episodic_compression_cfg.enabled {
            return Vec::new();
        }
        // Staging buffer
        if let Some(idx) = self
            .evicted_staging
            .iter()
            .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
        {
            let mut out: Vec<EpisodicTrace> = self.evicted_staging[(idx + 1)..]
                .iter()
                .take(limit)
                .cloned()
                .collect();
            for ep in &self.episodes {
                if out.len() >= limit {
                    break;
                }
                out.push(ep.clone());
            }
            return out;
        }
        // Tier 2: archived chapters newest-first
        for ch_idx in (0..self.episodic_chapters.len()).rev() {
            if !self.chapter_matches_any_concept(&self.episodic_chapters[ch_idx], &canons) {
                continue;
            }
            let hydrated = self.hydrate_chapter_episodes(&self.episodic_chapters[ch_idx]);
            if let Some(pos) = hydrated
                .iter()
                .rposition(|ep| self.episode_matches_any_concept(ep, &canons))
            {
                let mut out: Vec<EpisodicTrace> = hydrated[(pos + 1)..]
                    .iter()
                    .take(limit)
                    .cloned()
                    .collect();
                let mut next_ch = ch_idx + 1;
                while out.len() < limit && next_ch < self.episodic_chapters.len() {
                    for ep in self.hydrate_chapter_episodes(&self.episodic_chapters[next_ch]) {
                        if out.len() >= limit {
                            break;
                        }
                        out.push(ep);
                    }
                    next_ch += 1;
                }
                for ep in &self.evicted_staging {
                    if out.len() >= limit {
                        break;
                    }
                    out.push(ep.clone());
                }
                for ep in &self.episodes {
                    if out.len() >= limit {
                        break;
                    }
                    out.push(ep.clone());
                }
                return out;
            }
        }
        Vec::new()
    }

    fn score_episode_for_query_idf(
        &self,
        ep: &EpisodicTrace,
        q_norm: &[f32],
        q_canons: &[(ConceptId, f32)],
        q_idf_denom: f32,
    ) -> f32 {
        let vec_sim = if q_norm.len() == self.dim && ep.context_vec.len() == self.dim {
            cosine_similarity(q_norm, &ep.context_vec).max(0.0)
        } else {
            0.0
        };
        if q_canons.is_empty() || q_idf_denom <= 0.0 {
            return vec_sim;
        }
        let mut hit_idf = 0.0f32;
        for &(qc, idf) in q_canons {
            if ep
                .active_concepts
                .iter()
                .any(|&(c, w)| w > 0.0 && self.canonical_id(c) == qc)
            {
                hit_idf += idf;
            }
        }
        let overlap = (hit_idf / q_idf_denom).clamp(0.0, 1.0);
        0.38 * vec_sim + 0.62 * overlap
    }

    /// Two-tier hierarchical episodic search (`M61`) combining fast-ring episodes with on-demand
    /// disk-hydrated candidates from top-matching [`EpisodicChapter`]s using IDF-weighted concept
    /// overlap + semantic vector cosine.
    pub fn search_episodes_hierarchical_weighted(
        &self,
        query: &[f32],
        weighted_concepts: &[(ConceptId, f32)],
        top_k: usize,
        top_chapters: usize,
    ) -> Vec<(EpisodicTrace, f32)> {
        if top_k == 0 {
            return Vec::new();
        }
        let q_norm = if query.len() == self.dim {
            l2_normalize(query)
        } else {
            Vec::new()
        };

        // Deduplicate caller-provided weighted concepts keeping the maximum weight per canonical id.
        let mut w_map: HashMap<ConceptId, f32> = HashMap::new();
        for &(raw_c, raw_w) in weighted_concepts {
            if !raw_w.is_finite() || raw_w <= 0.0 {
                continue;
            }
            let c = self.canonical_id(raw_c);
            w_map
                .entry(c)
                .and_modify(|cur| *cur = cur.max(raw_w))
                .or_insert(raw_w);
        }

        // Compute exact unsupervised IDF across hot ring + evicted staging + archived chapters
        // so short hot-only conversations do not collapse to `df == 0`.
        let total_docs = (self.episodes.len()
            + self.evicted_staging.len()
            + self
                .episodic_chapters
                .iter()
                .map(|c| c.episode_count.max(1))
                .sum::<usize>())
        .max(1) as f32;

        let mut avg_len_sum = 0.0f32;
        let mut avg_len_cnt = 0usize;
        for ep in self.episodes.iter().chain(self.evicted_staging.iter()) {
            avg_len_sum += ep.active_concepts.len().max(1) as f32;
            avg_len_cnt += 1;
        }
        let avg_ep_len = if avg_len_cnt > 0 {
            (avg_len_sum / avg_len_cnt as f32).max(1.0)
        } else {
            8.0
        };

        let mut df_map: HashMap<ConceptId, usize> = w_map.keys().map(|&qc| (qc, 0usize)).collect();
        if !df_map.is_empty() {
            let no_merges = self.merged_into.is_empty();
            let mut ep_seen: Vec<ConceptId> = Vec::with_capacity(32);
            for ep in self.episodes.iter().chain(self.evicted_staging.iter()) {
                ep_seen.clear();
                for &(raw_c, w) in &ep.active_concepts {
                    if w <= 0.0 {
                        continue;
                    }
                    let c = if no_merges {
                        raw_c
                    } else {
                        self.canonical_id(raw_c)
                    };
                    if let Some(df_entry) = df_map.get_mut(&c) {
                        if !ep_seen.contains(&c) {
                            ep_seen.push(c);
                            *df_entry += 1;
                        }
                    }
                }
            }
        }

        let mut q_canon_map: HashMap<ConceptId, f32> = HashMap::with_capacity(w_map.len());
        let mut q_w_denom = 0.0f32;
        for (qc, caller_w) in w_map {
            let mut df = df_map.get(&qc).copied().unwrap_or(0);
            if self.episodic_compression_cfg.enabled {
                for ch in &self.episodic_chapters {
                    let present = if self.merged_into.is_empty() {
                        ch.all_concept_ids.binary_search(&qc).is_ok()
                    } else {
                        ch.all_concept_ids
                            .iter()
                            .any(|&raw| self.canonical_id(raw) == qc)
                    };
                    if present {
                        df += ch.episode_count.clamp(1, 4);
                    }
                }
            }
            let idf = ((total_docs + 1.0) / (df as f32 + 1.0)).ln().max(0.25);
            let combined_w = idf * caller_w;
            q_w_denom += combined_w;
            q_canon_map.insert(qc, combined_w);
        }

        let no_merges = self.merged_into.is_empty();
        let score_ep_bm25 = |ep: &EpisodicTrace| -> f32 {
            let vec_sim = if q_norm.len() == self.dim && ep.context_vec.len() == self.dim {
                cosine_similarity(&q_norm, &ep.context_vec).max(0.0)
            } else {
                0.0
            };
            if q_canon_map.is_empty() || q_w_denom <= 0.0 {
                return vec_sim;
            }
            let mut hit_w = 0.0f32;
            let mut seen_ep: Vec<ConceptId> = Vec::new();
            for &(raw_c, w) in &ep.active_concepts {
                if w <= 0.0 {
                    continue;
                }
                let c = if no_merges {
                    raw_c
                } else {
                    self.canonical_id(raw_c)
                };
                if let Some(&cw) = q_canon_map.get(&c) {
                    if !seen_ep.contains(&c) {
                        seen_ep.push(c);
                        hit_w += cw;
                    }
                }
            }
            let ep_len = ep.active_concepts.len().max(1) as f32;
            let len_norm = (1.0 - 0.35 + 0.35 * (ep_len / avg_ep_len)).max(0.5);
            let overlap = (hit_w / q_w_denom).clamp(0.0, 1.0);
            let bm25_ov = (overlap / len_norm).clamp(0.0, 1.2);
            0.28 * vec_sim + 0.72 * bm25_ov
        };

        let mut scored: Vec<(EpisodicTrace, f32)> = Vec::new();
        for ep in &self.episodes {
            let s = score_ep_bm25(ep);
            if s > 0.0 {
                scored.push((ep.clone(), s));
            }
        }
        if self.episodic_compression_cfg.enabled {
            for ep in &self.evicted_staging {
                let s = score_ep_bm25(ep);
                if s > 0.0 {
                    scored.push((ep.clone(), s));
                }
            }
            if top_chapters > 0 && !self.episodic_chapters.is_empty() {
                let mut ch_scores: Vec<(usize, f32)> = self
                    .episodic_chapters
                    .iter()
                    .enumerate()
                    .map(|(idx, ch)| {
                        let c_sim = if q_norm.len() == self.dim && ch.centroid_vec.len() == self.dim
                        {
                            cosine_similarity(&q_norm, &ch.centroid_vec).max(0.0)
                        } else {
                            0.0
                        };
                        let c_ov = if q_canon_map.is_empty() || q_w_denom <= 0.0 {
                            0.0
                        } else {
                            let mut hit_w = 0.0f32;
                            for (&qc, &cw) in &q_canon_map {
                                let present = if self.merged_into.is_empty() {
                                    ch.all_concept_ids.binary_search(&qc).is_ok()
                                } else {
                                    ch.all_concept_ids
                                        .iter()
                                        .any(|&raw| self.canonical_id(raw) == qc)
                                };
                                if present {
                                    hit_w += cw;
                                }
                            }
                            (hit_w / q_w_denom).clamp(0.0, 1.0)
                        };
                        let sc = if q_canon_map.is_empty() {
                            c_sim
                        } else {
                            0.20 * c_sim + 0.80 * c_ov
                        };
                        (idx, sc)
                    })
                    .filter(|&(_, s)| s > 0.0)
                    .collect();
                ch_scores.sort_by(|a, b| {
                    b.1.total_cmp(&a.1).then_with(|| {
                        self.episodic_chapters[b.0]
                            .end_epoch
                            .cmp(&self.episodic_chapters[a.0].end_epoch)
                    })
                });
                ch_scores.truncate(top_chapters);
                for (ch_idx, _) in ch_scores {
                    let hydrated = self.hydrate_chapter_episodes(&self.episodic_chapters[ch_idx]);
                    for ep in hydrated {
                        let s = score_ep_bm25(&ep);
                        if s > 0.0 {
                            scored.push((ep, s));
                        }
                    }
                }
            }
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.0.timestamp_unix_secs.cmp(&a.0.timestamp_unix_secs))
                .then_with(|| b.0.origin_epoch.cmp(&a.0.origin_epoch))
        });
        let mut deduped: Vec<(EpisodicTrace, f32)> = Vec::with_capacity(top_k.min(scored.len()));
        let mut seen_keys: HashSet<(u64, u64)> = HashSet::new();
        for (ep, sc) in scored {
            if seen_keys.insert((ep.origin_epoch, ep.timestamp_unix_secs)) {
                deduped.push((ep, sc));
                if deduped.len() >= top_k {
                    break;
                }
            }
        }
        deduped
    }

    pub fn search_episodes_hierarchical(
        &self,
        query: &[f32],
        query_concepts: &[ConceptId],
        top_k: usize,
        top_chapters: usize,
    ) -> Vec<(EpisodicTrace, f32)> {
        if top_k == 0 {
            return Vec::new();
        }
        let q_norm = if query.len() == self.dim {
            l2_normalize(query)
        } else {
            Vec::new()
        };
        let mut raw_canons: Vec<ConceptId> = query_concepts
            .iter()
            .map(|&c| self.canonical_id(c))
            .collect();
        raw_canons.sort_unstable();
        raw_canons.dedup();

        // Compute exact unsupervised IDF weights over archived chapters + fast ring so rare entity
        // concepts dominate over frequent generic words in large multi-thousand-episode timelines.
        let n_docs = (self.episodic_chapters.len() + (self.episodes.len() / 16).max(1)) as f32;
        let mut q_canons: Vec<(ConceptId, f32)> = Vec::with_capacity(raw_canons.len());
        let mut q_idf_denom = 0.0f32;
        for qc in raw_canons {
            let mut df = 0usize;
            if self.episodic_compression_cfg.enabled {
                for ch in &self.episodic_chapters {
                    let present = if self.merged_into.is_empty() {
                        ch.all_concept_ids.binary_search(&qc).is_ok()
                    } else {
                        ch.all_concept_ids
                            .iter()
                            .any(|&raw| self.canonical_id(raw) == qc)
                    };
                    if present {
                        df += 1;
                    }
                }
            }
            let idf = ((n_docs + 1.0) / (df as f32 + 1.0)).ln().max(0.25);
            q_idf_denom += idf;
            q_canons.push((qc, idf));
        }

        let mut scored: Vec<(EpisodicTrace, f32)> = Vec::new();
        for ep in &self.episodes {
            let s = self.score_episode_for_query_idf(ep, &q_norm, &q_canons, q_idf_denom);
            if s > 0.0 {
                scored.push((ep.clone(), s));
            }
        }
        if self.episodic_compression_cfg.enabled {
            for ep in &self.evicted_staging {
                let s = self.score_episode_for_query_idf(ep, &q_norm, &q_canons, q_idf_denom);
                if s > 0.0 {
                    scored.push((ep.clone(), s));
                }
            }
            if top_chapters > 0 && !self.episodic_chapters.is_empty() {
                let mut ch_scores: Vec<(usize, f32)> = self
                    .episodic_chapters
                    .iter()
                    .enumerate()
                    .map(|(idx, ch)| {
                        let c_sim = if q_norm.len() == self.dim && ch.centroid_vec.len() == self.dim
                        {
                            cosine_similarity(&q_norm, &ch.centroid_vec).max(0.0)
                        } else {
                            0.0
                        };
                        let c_ov = if q_canons.is_empty() || q_idf_denom <= 0.0 {
                            0.0
                        } else {
                            let mut hit_idf = 0.0f32;
                            for &(qc, idf) in &q_canons {
                                let present = if self.merged_into.is_empty() {
                                    ch.all_concept_ids.binary_search(&qc).is_ok()
                                } else {
                                    ch.all_concept_ids
                                        .iter()
                                        .any(|&raw| self.canonical_id(raw) == qc)
                                };
                                if present {
                                    hit_idf += idf;
                                }
                            }
                            (hit_idf / q_idf_denom).clamp(0.0, 1.0)
                        };
                        let sc = if q_canons.is_empty() {
                            c_sim
                        } else {
                            0.25 * c_sim + 0.75 * c_ov
                        };
                        (idx, sc)
                    })
                    .filter(|&(_, s)| s > 0.0)
                    .collect();
                ch_scores.sort_by(|a, b| {
                    b.1.total_cmp(&a.1).then_with(|| {
                        self.episodic_chapters[b.0]
                            .end_epoch
                            .cmp(&self.episodic_chapters[a.0].end_epoch)
                    })
                });
                ch_scores.truncate(top_chapters);
                for (ch_idx, _) in ch_scores {
                    let hydrated = self.hydrate_chapter_episodes(&self.episodic_chapters[ch_idx]);
                    for ep in hydrated {
                        let s =
                            self.score_episode_for_query_idf(&ep, &q_norm, &q_canons, q_idf_denom);
                        if s > 0.0 {
                            scored.push((ep, s));
                        }
                    }
                }
            }
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.0.timestamp_unix_secs.cmp(&a.0.timestamp_unix_secs))
                .then_with(|| b.0.origin_epoch.cmp(&a.0.origin_epoch))
        });
        let mut deduped: Vec<(EpisodicTrace, f32)> = Vec::with_capacity(top_k.min(scored.len()));
        let mut seen_keys: HashSet<(u64, u64)> = HashSet::new();
        for (ep, sc) in scored {
            if seen_keys.insert((ep.origin_epoch, ep.timestamp_unix_secs)) {
                deduped.push((ep, sc));
                if deduped.len() >= top_k {
                    break;
                }
            }
        }
        deduped
    }

    /// Two-tier Modern Hopfield retrieval (`M61`) blending the fast episodic ring with hydrated
    /// episodes from top-matching [`EpisodicChapter`]s so long-range associations survive eviction.
    pub fn hopfield_retrieve_hierarchical(
        &self,
        query: &[f32],
        beta: f32,
        top_chapters: usize,
    ) -> Vec<f32> {
        if query.len() != self.dim {
            return vec![0.0; self.dim];
        }
        if !self.episodic_compression_cfg.enabled
            || (self.episodic_chapters.is_empty() && self.evicted_staging.is_empty())
        {
            return self.hopfield_retrieve(query, beta);
        }
        let q = l2_normalize(query);
        let mut vecs: Vec<Vec<f32>> = self
            .episodes
            .iter()
            .filter(|e| e.context_vec.len() == self.dim)
            .map(|e| e.context_vec.clone())
            .collect();
        for ep in &self.evicted_staging {
            if ep.context_vec.len() == self.dim {
                vecs.push(ep.context_vec.clone());
            }
        }
        if top_chapters > 0 && !self.episodic_chapters.is_empty() {
            let mut ch_rank: Vec<(usize, f32)> = self
                .episodic_chapters
                .iter()
                .enumerate()
                .filter(|(_, ch)| ch.centroid_vec.len() == self.dim)
                .map(|(i, ch)| (i, cosine_similarity(&q, &ch.centroid_vec)))
                .collect();
            ch_rank.sort_by(|a, b| b.1.total_cmp(&a.1));
            ch_rank.truncate(top_chapters);
            for (idx, _) in ch_rank {
                for ep in self.hydrate_chapter_episodes(&self.episodic_chapters[idx]) {
                    if ep.context_vec.len() == self.dim {
                        vecs.push(ep.context_vec);
                    }
                }
            }
        }
        if vecs.is_empty() {
            return vec![0.0; self.dim];
        }
        let mut logits = Vec::with_capacity(vecs.len());
        let mut max_logit = f32::NEG_INFINITY;
        for v in &vecs {
            let dot: f32 = q.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            let l = beta * dot;
            if l > max_logit {
                max_logit = l;
            }
            logits.push(l);
        }
        let mut weights = Vec::with_capacity(logits.len());
        let mut sum_w = 0.0f32;
        for l in logits {
            let w = (l - max_logit).exp();
            sum_w += w;
            weights.push(w);
        }
        if sum_w <= 1e-8 || !sum_w.is_finite() {
            return vec![0.0; self.dim];
        }
        let mut out = vec![0.0f32; self.dim];
        for (v, w) in vecs.iter().zip(weights.iter()) {
            let p = *w / sum_w;
            for (dst, &src) in out.iter_mut().zip(v.iter()) {
                *dst += p * src;
            }
        }
        l2_normalize(&out)
    }

    /// Collects ordered multi-scale episode index pairs `(i, j, dt_secs)` with `i < j` and `dt_secs > 0`.
    pub fn timestamped_episode_pairs(&self, max_pairs: usize) -> Vec<(usize, usize, f32)> {
        if max_pairs == 0 || self.episodes.len() < 2 {
            return Vec::new();
        }
        let n = self.episodes.len();
        let mut pairs = Vec::with_capacity(max_pairs.min(n * 4));
        for gap in [1usize, 2, 4, 8, 16, 32, 64] {
            if gap >= n || pairs.len() >= max_pairs {
                break;
            }
            for i in (0..(n - gap)).rev() {
                if pairs.len() >= max_pairs {
                    break;
                }
                let j = i + gap;
                let a = &self.episodes[i];
                let b = &self.episodes[j];
                let dt = if a.timestamp_unix_secs > 0
                    && b.timestamp_unix_secs > a.timestamp_unix_secs
                {
                    (b.timestamp_unix_secs - a.timestamp_unix_secs) as f32
                } else if b.origin_epoch > a.origin_epoch {
                    (b.origin_epoch - a.origin_epoch) as f32
                } else {
                    0.0
                };
                if dt > 0.0 && dt.is_finite() {
                    pairs.push((i, j, dt));
                }
            }
        }
        pairs
    }

    /// Combines Hebbian spreading activation, conceptual embedding similarity, and
    /// Modern Hopfield episodic retrieval to return `(blended_memory_vec, top_recalled_concepts)`.
    pub fn recall(
        &self,
        query: &[f32],
        active: &[(ConceptId, f32)],
        preferred_lang: &LanguageTag,
        top_k: usize,
    ) -> (Vec<f32>, Vec<(ConceptId, String, f32)>) {
        let mut semantic_hits = Vec::new();
        if query.len() == self.dim && neuroaxis_core::l2_norm(query) > 1e-4 && self.dim > 0 {
            if self.quantized_storage {
                let q_norm = l2_normalize(query);
                let mut q_i8 = vec![0i8; self.dim];
                let q_scale = quantize_row_i8(&q_norm, &mut q_i8);
                let guard = self.quantized_slab.read();
                for (row, (emb_i8, &r_scale)) in guard
                    .rows_i8
                    .chunks_exact(self.dim)
                    .zip(guard.scales.iter())
                    .enumerate()
                {
                    let sim = dot_i8_quantized(&q_i8, q_scale, emb_i8, r_scale).max(0.0);
                    if sim > 0.15 {
                        if let Some(&cid) = self.concept_order.get(row) {
                            semantic_hits.push((cid, sim));
                        }
                    }
                }
            } else {
                for (row, emb) in self.embedding_data.chunks_exact(self.dim).enumerate() {
                    let sim = cosine_similarity(query, emb).max(0.0);
                    if sim > 0.15 {
                        if let Some(&cid) = self.concept_order.get(row) {
                            semantic_hits.push((cid, sim));
                        }
                    }
                }
            }
        }
        self.recall_with_candidates(query, active, preferred_lang, top_k, &semantic_hits, None)
    }

    /// Returns `true` when `cid` is a closed-class function word, copula/auxiliary verb, or
    /// negation particle that should not crowd out substantive semantic recalls.
    pub fn is_recall_stop_concept(&self, cid: ConceptId) -> bool {
        let canon = self.canonical_id(cid);
        let Some(node) = self.concepts.get(&canon) else {
            return false;
        };
        if matches!(
            node.canonical_pos,
            PartOfSpeech::Determiner
                | PartOfSpeech::Pronoun
                | PartOfSpeech::Conjunction
                | PartOfSpeech::Preposition
                | PartOfSpeech::SpatialPreposition
        ) {
            return true;
        }
        let check_label = |raw: &str| -> bool {
            let s = raw.trim().to_lowercase();
            if matches!(
                s.as_str(),
                "is" | "was"
                    | "are"
                    | "were"
                    | "be"
                    | "been"
                    | "being"
                    | "am"
                    | "do"
                    | "does"
                    | "did"
                    | "not"
                    | "no"
                    | "yes"
                    | "é"
                    | "era"
                    | "são"
                    | "sao"
                    | "ser"
                    | "estar"
                    | "foi"
                    | "eram"
                    | "não"
                    | "nao"
                    | "sim"
            ) {
                return true;
            }
            if matches!(
                node.canonical_pos,
                PartOfSpeech::Verb | PartOfSpeech::Adverb | PartOfSpeech::Unknown
            ) && matches!(
                s.as_str(),
                "have"
                    | "has"
                    | "had"
                    | "will"
                    | "would"
                    | "could"
                    | "should"
                    | "can"
                    | "may"
                    | "might"
                    | "must"
                    | "ter"
                    | "tem"
                    | "tinha"
                    | "pode"
            ) {
                return true;
            }
            false
        };
        let en = self.label_for(canon, &LanguageTag::en());
        if !en.starts_with('#') && check_label(&en) {
            return true;
        }
        let pt = self.label_for(canon, &LanguageTag::pt());
        !pt.starts_with('#') && check_label(&pt)
    }

    /// Returns `true` when canonical `cid` is still in quarantine or marked provisional.
    pub fn is_quarantined_or_provisional(&self, cid: ConceptId) -> bool {
        let canon = self.canonical_id(cid);
        self.quarantine.contains_key(&canon)
            || self.concepts.get(&canon).is_some_and(|n| n.provisional)
    }

    fn hub_damp_factor(&self, cid: ConceptId) -> f32 {
        let canon = self.canonical_id(cid);
        let deg = self
            .concept_to_row
            .get(&canon)
            .and_then(|&row| self.synapses.get(row))
            .map(Vec::len)
            .unwrap_or(0);
        if deg > 12 {
            1.0 / (1.0 + ((deg as f32) / 12.0).ln())
        } else {
            1.0
        }
    }

    /// Same recall combination as [`Self::recall`], accepting GPU-accelerated semantic cosine
    /// candidates and an optional GPU-computed Modern Hopfield trace.
    pub fn recall_with_candidates(
        &self,
        query: &[f32],
        active: &[(ConceptId, f32)],
        preferred_lang: &LanguageTag,
        top_k: usize,
        semantic_hits: &[(ConceptId, f32)],
        precomputed_hopfield: Option<&[f32]>,
    ) -> (Vec<f32>, Vec<(ConceptId, String, f32)>) {
        let mut scores: HashMap<ConceptId, f32> = HashMap::new();

        // 1. Hebbian spreading activation from currently active concepts (hub-damped, content-only).
        for &(cid, act) in active {
            if let Some(&row) = self.concept_to_row.get(&cid) {
                if let Some(neighbors) = self.synapses.get(row) {
                    for &(neighbor_id, w) in neighbors {
                        let canon = self.canonical_id(neighbor_id);
                        if self.is_recall_stop_concept(canon)
                            || self.is_quarantined_or_provisional(canon)
                        {
                            continue;
                        }
                        let damp = self.hub_damp_factor(canon);
                        *scores.entry(canon).or_insert(0.0) += act * w * 1.4 * damp;
                    }
                }
            }
        }

        // 2. Semantic embedding cosine candidates from workspace query.
        for &(cid, sim) in semantic_hits {
            let cid = self.canonical_id(cid);
            if sim > 0.15
                && sim.is_finite()
                && self.concepts.contains_key(&cid)
                && !self.is_recall_stop_concept(cid)
                && !self.is_quarantined_or_provisional(cid)
            {
                let damp = self.hub_damp_factor(cid);
                *scores.entry(cid).or_insert(0.0) += sim * 0.65 * damp;
            }
        }

        // Exclude concepts explicitly present in the active direct input set so recalls highlight
        // genuinely associated concepts brought into consciousness.
        for &(cid, _) in active {
            scores.remove(&self.canonical_id(cid));
        }

        let mut ranked: Vec<(ConceptId, f32)> = scores
            .into_iter()
            .filter(|(_, s)| *s > 0.05 && s.is_finite())
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);

        let recalled_labels: Vec<(ConceptId, String, f32)> = ranked
            .iter()
            .map(|&(cid, s)| (cid, self.label_for(cid, preferred_lang), s))
            .collect();

        // 3. Blend recalled concept embeddings with Hopfield episodic trace.
        let mut owned_vecs: Vec<(Vec<f32>, f32)> = Vec::new();
        let mut weighted_vecs: Vec<(&[f32], f32)> = Vec::new();
        if self.quantized_storage {
            for &(cid, score) in &ranked {
                if let Some(emb) = self.concept_embedding_vec(cid) {
                    owned_vecs.push((emb, score));
                }
            }
            for (emb, score) in &owned_vecs {
                weighted_vecs.push((emb.as_slice(), *score));
            }
        } else {
            for &(cid, score) in &ranked {
                if let Some(emb) = self.concept_embedding(cid) {
                    weighted_vecs.push((emb, score));
                }
            }
        }
        let fallback_hopfield;
        let hopfield_slice = match precomputed_hopfield {
            Some(vec) if vec.len() == self.dim => vec,
            _ => {
                fallback_hopfield = self.hopfield_retrieve(query, 4.0);
                fallback_hopfield.as_slice()
            }
        };
        weighted_vecs.push((hopfield_slice, 0.45));

        let blended = blend_unit_vecs(&weighted_vecs, self.dim);
        (blended, recalled_labels)
    }

    /// Applies multiplicative homeostatic synaptic scaling, weak-link pruning, degree capping,
    /// and strict symmetry enforcement across the associative graph.
    pub fn apply_homeostasis(
        &mut self,
        cfg: &HomeostasisConfig,
        apply_global_decay: bool,
    ) -> HomeostasisReport {
        let total_synapses_before = self.total_synapse_count();
        let mut concepts_scaled = 0usize;
        let decay_factor = if apply_global_decay && cfg.global_decay > 0.0 {
            (1.0 - cfg.global_decay).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if (decay_factor - 1.0).abs() > f32::EPSILON {
            self.change_tracker.global_synapse_decay_factor *= decay_factor;
            self.change_tracker.global_synapse_decay_floor = self
                .change_tracker
                .global_synapse_decay_floor
                .max(cfg.consolidated_floor);
        }

        let mut modified_rows = Vec::new();
        for (row_idx, adj) in self.synapses.iter_mut().enumerate() {
            let mut row_changed = false;
            if (decay_factor - 1.0).abs() > f32::EPSILON {
                for (_, w) in adj.iter_mut() {
                    apply_synapse_decay(w, decay_factor, cfg.consolidated_floor);
                }
            }

            let weight_sum: f32 = adj.iter().map(|(_, w)| (*w).max(0.0)).sum();
            if cfg.target_weight_budget > 0.0 && weight_sum > cfg.target_weight_budget {
                let scale = cfg.target_weight_budget / weight_sum;
                for (_, w) in adj.iter_mut() {
                    *w *= scale;
                }
                concepts_scaled += 1;
                row_changed = true;
            }

            let before_len = adj.len();
            adj.retain(|(_, w)| w.is_finite() && *w >= cfg.prune_threshold);
            if adj.len() != before_len {
                row_changed = true;
            }
            for (_, w) in adj.iter_mut() {
                *w = w.clamp(0.0, 1.0);
            }
            adj.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if adj.len() > cfg.max_degree_per_concept {
                adj.truncate(cfg.max_degree_per_concept);
                row_changed = true;
            }
            if row_changed {
                modified_rows.push(row_idx);
            }
        }

        // Enforce strict symmetry: keep (u, v) only when both u and v retained the link,
        // averaging directional weights so degree bounds remain intact on both endpoints.
        let n = self.concept_order.len();
        let mut symmetric: Vec<Vec<(ConceptId, f32)>> = vec![Vec::new(); n];
        for (row_u, &cid_u) in self.concept_order.iter().enumerate() {
            let Some(adj_u) = self.synapses.get(row_u) else {
                continue;
            };
            for &(cid_v, w_uv) in adj_u {
                let Some(&row_v) = self.concept_to_row.get(&cid_v) else {
                    continue;
                };
                if row_v <= row_u {
                    continue;
                }
                let Some(adj_v) = self.synapses.get(row_v) else {
                    continue;
                };
                if let Some(&(_, w_vu)) = adj_v.iter().find(|&&(c, _)| c == cid_u) {
                    let avg = (0.5 * (w_uv + w_vu)).clamp(0.0, 1.0);
                    if avg >= cfg.prune_threshold {
                        if let Some(su) = symmetric.get_mut(row_u) {
                            su.push((cid_v, avg));
                        }
                        if let Some(sv) = symmetric.get_mut(row_v) {
                            sv.push((cid_u, avg));
                        }
                        if (w_uv - w_vu).abs() > 1e-4 {
                            modified_rows.push(row_u);
                            modified_rows.push(row_v);
                        }
                    } else {
                        modified_rows.push(row_u);
                        modified_rows.push(row_v);
                    }
                } else {
                    modified_rows.push(row_u);
                    modified_rows.push(row_v);
                }
            }
        }
        self.synapses = symmetric;
        for row_idx in modified_rows {
            self.mark_synapse_row_dirty(row_idx);
        }

        let total_synapses_after = self.total_synapse_count();
        HomeostasisReport {
            concepts_scaled,
            synapses_pruned: total_synapses_before.saturating_sub(total_synapses_after),
            total_synapses_before,
            total_synapses_after,
            mean_degree: self.mean_synapse_degree(),
            max_degree: self.max_synapse_degree(),
        }
    }

    /// Selects the highest-priority episodic traces for offline sleep consolidation, weighting
    /// high prediction surprise while down-ranking repeatedly replayed traces.
    pub fn select_sleep_replay_indices(&self, max_episodes: usize) -> Vec<usize> {
        if max_episodes == 0 {
            return Vec::new();
        }
        let mut candidates: Vec<(usize, f32, u64)> = self
            .episodes
            .iter()
            .enumerate()
            .filter_map(|(idx, ep)| {
                let affect_salience =
                    ep.affect_pain.abs() * 0.85 + ep.affect_valence.abs() * 0.40;
                if ep.active_concepts.is_empty()
                    || (ep.replay_count >= 3
                        && ep.prediction_surprise < 0.15
                        && affect_salience < 0.20)
                {
                    return None;
                }
                let priority =
                    (ep.prediction_surprise + affect_salience + 0.10) / (1.0 + ep.replay_count as f32);
                Some((idx, priority, ep.origin_epoch))
            })
            .collect();

        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.0.cmp(&a.0))
        });
        candidates.truncate(max_episodes);
        candidates.into_iter().map(|(idx, _, _)| idx).collect()
    }

    /// Performs one offline sleep consolidation cycle: applies global downscaling first, replays
    /// high-surprise episodes to strengthen Hebbian clusters and semantic bridges, and finishes
    /// with structural homeostasis + pruning and emergent category discovery.
    pub fn consolidate_sleep(
        &mut self,
        cfg: &SleepConfig,
        episode_semantic_bridges: &[(usize, Vec<(ConceptId, f32)>)],
    ) -> SleepConsolidationReport {
        self.consolidate_sleep_at_cycle(cfg, episode_semantic_bridges, 0)
    }

    /// Performs one offline sleep consolidation cycle tagged with `sleep_cycle`.
    pub fn consolidate_sleep_at_cycle(
        &mut self,
        cfg: &SleepConfig,
        episode_semantic_bridges: &[(usize, Vec<(ConceptId, f32)>)],
        sleep_cycle: u64,
    ) -> SleepConsolidationReport {
        let ep = self.last_observed_epoch;
        self.consolidate_sleep_at_cycle_and_epoch(cfg, episode_semantic_bridges, sleep_cycle, ep)
    }

    /// Performs one offline sleep consolidation cycle tagged with both `sleep_cycle` and `current_epoch`.
    pub fn consolidate_sleep_at_cycle_and_epoch(
        &mut self,
        cfg: &SleepConfig,
        episode_semantic_bridges: &[(usize, Vec<(ConceptId, f32)>)],
        sleep_cycle: u64,
        current_epoch: u64,
    ) -> SleepConsolidationReport {
        let effective_epoch = current_epoch.max(self.last_observed_epoch);
        self.last_observed_epoch = effective_epoch;
        if cfg.homeostasis.global_decay > 0.0 {
            let decay_factor = (1.0 - cfg.homeostasis.global_decay).clamp(0.0, 1.0);
            for adj in &mut self.synapses {
                for (_, w) in adj.iter_mut() {
                    apply_synapse_decay(w, decay_factor, cfg.homeostasis.consolidated_floor);
                }
            }
            self.change_tracker.global_synapse_decay_factor *= decay_factor;
            self.change_tracker.global_synapse_decay_floor = self
                .change_tracker
                .global_synapse_decay_floor
                .max(cfg.homeostasis.consolidated_floor);
        }

        let mut replayed_episodes = 0usize;
        let mut synapses_strengthened = 0usize;

        for (ep_idx, bridges) in episode_semantic_bridges {
            let Some((active, surprise)) = self
                .episodes
                .get(*ep_idx)
                .map(|ep| (ep.active_concepts.clone(), ep.prediction_surprise))
            else {
                continue;
            };
            replayed_episodes += 1;

            if active.len() >= 2 {
                let lr = cfg.replay_hebbian_lr * (1.0 + surprise.min(1.5));
                synapses_strengthened += self.strengthen_hebbian_counting(&active, lr, 0.0);
            }

            if let Some(&(top_cid, _)) = active.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                for &(bridge_cid, sim) in bridges {
                    if bridge_cid == top_cid
                        || sim <= 0.35
                        || !sim.is_finite()
                        || active.iter().any(|&(c, _)| c == bridge_cid)
                    {
                        continue;
                    }
                    let prev = self.synapse_weight(top_cid, bridge_cid);
                    let updated = prev.max((cfg.bridge_weight * sim).clamp(0.0, 1.0));
                    if updated > prev + 1e-6 {
                        self.add_synapse(top_cid, bridge_cid, updated);
                        synapses_strengthened += 1;
                    }
                }
            }

            if let Some(ep) = self.episodes.get_mut(*ep_idx) {
                ep.replay_count = ep.replay_count.saturating_add(1);
                ep.consolidated = true;
                self.change_tracker
                    .episode_updates
                    .insert(ep.origin_epoch, (ep.replay_count, ep.consolidated));
            }
        }

        let homeostasis = self.apply_homeostasis(&cfg.homeostasis, false);
        let _ = self.prune_relations_in_sleep(effective_epoch);
        self.pending_sense_clusters.retain(|_, clusters| {
            clusters.retain(|(_, _, _, last_ep)| effective_epoch.saturating_sub(*last_ep) <= 500);
            !clusters.is_empty()
        });
        if self.dim > 0 {
            let prov_cids: Vec<ConceptId> = self
                .concepts
                .iter()
                .filter_map(|(&cid, node)| {
                    (node.provisional && !self.is_grounded_lexicon_concept(cid)).then_some(cid)
                })
                .collect();
            for cid in prov_cids {
                let Some(&row) = self.concept_to_row.get(&cid) else {
                    continue;
                };
                let Some(adj) = self.synapses.get(row) else {
                    continue;
                };
                if adj.len() < 2 {
                    continue;
                }
                let mut sorted_nbrs: Vec<(ConceptId, f32)> = adj
                    .iter()
                    .copied()
                    .filter(|&(nid, w)| {
                        nid != cid
                            && w > 0.0
                            && self
                                .concepts
                                .get(&self.canonical_id(nid))
                                .is_some_and(|n| !n.provisional && !n.nameless)
                    })
                    .collect();
                if sorted_nbrs.len() < 2 {
                    continue;
                }
                sorted_nbrs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                sorted_nbrs.truncate(6);
                let nbr_vecs: Vec<(Vec<f32>, f32)> = sorted_nbrs
                    .into_iter()
                    .filter_map(|(nid, w)| self.concept_embedding(nid).map(|e| (e.to_vec(), w)))
                    .collect();
                if nbr_vecs.len() < 2 {
                    continue;
                }
                let parts: Vec<(&[f32], f32)> =
                    nbr_vecs.iter().map(|(v, w)| (v.as_slice(), *w)).collect();
                let centroid = blend_unit_vecs(&parts, self.dim);
                if l2_norm(&centroid) > 1e-4 {
                    if let Some(cur) = self.concept_embedding(cid).map(ToOwned::to_owned) {
                        let next_emb =
                            blend_unit_vecs(&[(&cur, 0.92), (&centroid, 0.08)], self.dim);
                        self.set_concept_embedding(cid, next_emb);
                    }
                }
            }
        }
        self.reconcile_converged_senses_in_sleep(effective_epoch);
        self.align_cross_lingual_abstract_concepts_in_sleep(effective_epoch);
        let _ = self.compress_evicted_episodes_in_sleep();
        let speaker_merges = self.speaker_memory.consolidate_sleep_merges();
        for (absorbed, keep) in speaker_merges {
            self.epistemic_state.remap_agent_id(absorbed, keep);
            self.change_tracker.epistemic_dirty = true;
            self.merged_into.insert(absorbed, keep);
            self.change_tracker.dirty_merged.insert(absorbed);
        }
        let materialized_categories = self.discover_emergent_categories(cfg, sleep_cycle);
        let unified_concepts = self.unify_concepts_in_sleep(cfg);
        let quarantine = self.sweep_quarantine_in_sleep(&cfg.quarantine, effective_epoch);
        SleepConsolidationReport {
            replayed_episodes,
            synapses_strengthened,
            homeostasis,
            materialized_categories,
            unified_concepts,
            quarantine,
        }
    }

    fn substantive_neighbors_for_reconcile(&self, cid: ConceptId) -> HashSet<ConceptId> {
        let canon = self.canonical_id(cid);
        let mut out = HashSet::new();
        let mut maybe_insert = |raw_id: ConceptId| {
            let nc = self.canonical_id(raw_id);
            if nc != canon
                && self.concepts.contains_key(&nc)
                && !self.is_recall_stop_concept(nc)
                && !self.is_quarantined_or_provisional(nc)
            {
                out.insert(nc);
            }
        };
        if let Some(&row) = self.concept_to_row.get(&canon) {
            if let Some(adj) = self.synapses.get(row) {
                for &(nid, w) in adj {
                    if w > 0.05 {
                        maybe_insert(nid);
                    }
                }
            }
        }
        for (_, target_id, _) in self.relations_for(canon) {
            maybe_insert(target_id);
        }
        out
    }

    fn reconcile_converged_senses_in_sleep(&mut self, epoch: u64) {
        if self.dim == 0 {
            return;
        }
        let mut pairs_to_merge: Vec<(ConceptId, ConceptId)> = Vec::new();
        for hits in self.lexicon.values() {
            if hits.len() < 2 {
                continue;
            }
            let mut distinct: Vec<ConceptId> = Vec::with_capacity(hits.len());
            for &(cid, _) in hits {
                let canon = self.canonical_id(cid);
                if self.concepts.contains_key(&canon) && !distinct.contains(&canon) {
                    distinct.push(canon);
                }
            }
            if distinct.len() < 2 {
                continue;
            }
            let nbr_sets: Vec<HashSet<ConceptId>> = distinct
                .iter()
                .map(|&c| self.substantive_neighbors_for_reconcile(c))
                .collect();
            for i in 0..distinct.len() {
                for j in (i + 1)..distinct.len() {
                    let a = distinct[i];
                    let b = distinct[j];
                    let (Some(na), Some(nb)) = (self.concepts.get(&a), self.concepts.get(&b)) else {
                        continue;
                    };
                    let a_grounded = self.is_grounded_lexicon_concept(a);
                    let b_grounded = self.is_grounded_lexicon_concept(b);
                    if !((na.provisional || !a_grounded) || (nb.provisional || !b_grounded)) {
                        continue;
                    }
                    let pos_compat = na.canonical_pos == nb.canonical_pos
                        || na.canonical_pos == PartOfSpeech::Unknown
                        || nb.canonical_pos == PartOfSpeech::Unknown;
                    if !pos_compat {
                        continue;
                    }
                    let cos = match (self.concept_embedding(a), self.concept_embedding(b)) {
                        (Some(ea), Some(eb)) => cosine_similarity(ea, eb),
                        _ => -1.0,
                    };
                    let shared_nbrs = nbr_sets[i].intersection(&nbr_sets[j]).count();
                    let direct_syn = self.synapse_weight(a, b) >= 0.18;
                    if cos >= 0.72
                        || shared_nbrs >= 2
                        || (shared_nbrs >= 1 && cos >= 0.45)
                        || (direct_syn && cos >= 0.35)
                    {
                        pairs_to_merge.push((a, b));
                    }
                }
            }
        }
        for (a, b) in pairs_to_merge {
            self.record_explicit_identity(a, b, epoch);
        }
    }

    /// Returns `true` when `cid` is an invented abstraction (program, procedural skill, or
    /// relational abstraction) reified inside `AssociativeMemory` (`M137`).
    pub fn is_invented_abstraction(&self, cid: ConceptId) -> bool {
        let c = self.canonical_id(cid);
        self.concept_programs.get(c).is_some()
            || self
                .procedural_skills
                .skills
                .iter()
                .any(|s| s.concept_id == Some(c))
            || self
                .relational_abstractions
                .iter()
                .any(|ra| ra.concept_id == c)
    }

    /// Returns `true` for generic meta-ontology root nouns excluded from emergent categories (`M137`).
    fn is_generic_ontology_root(&self, cid: ConceptId) -> bool {
        let c = self.canonical_id(cid);
        if self
            .concepts
            .get(&c)
            .is_some_and(|node| node.is_ontology_root)
        {
            return true;
        }
        let dict_hyponyms = self
            .relations
            .iter()
            .filter(|r| {
                r.relation == SemanticRelationKind::Hypernym
                    && r.source == RelationSource::Dictionary
                    && r.target == c
            })
            .count();
        dict_hyponyms >= 24
    }

    /// Exposes active cross-lingual derivational suffix bridges (`M137`).
/// Registers declarative or bootstrap cross-lingual suffix bridges (e.g. synced from
/// `GrammarRuleStore`, `M140-4`), merging without dropping sleep-induced support counts.
    pub fn register_cross_lingual_suffix_bridges(
        &mut self,
        bridges: Vec<CrossLingualSuffixBridge>,
    ) {
        for b in bridges {
            if let Some(existing) = self
                .cross_lingual_suffix_bridges
                .iter_mut()
                .find(|e| e.src_suffix == b.src_suffix && e.dst_suffix == b.dst_suffix)
            {
                existing.support = existing.support.max(b.support);
            } else {
                self.cross_lingual_suffix_bridges.push(b);
            }
        }
    }

    pub fn cross_lingual_suffix_bridges(&self) -> &[CrossLingualSuffixBridge] {
        &self.cross_lingual_suffix_bridges
    }

    /// Induces new cross-lingual derivational suffix bridges from already-unified bilingual
    /// concept pairs (`>= 2` distinct stem pairs sharing `(src_suffix, dst_suffix)`).
    /// Runs in `O(|lexicon|)` via single-pass grouping by canonical `ConceptId` (`M137`).
    fn induce_cross_lingual_suffix_bridges_in_sleep(&mut self) {
        let mut by_cid: HashMap<ConceptId, HashMap<&str, Vec<String>>> = HashMap::new();
        for ((lang, surf), hits) in &self.lexicon {
            let ascii = strip_pt_accents(&surf.trim().to_lowercase());
            if ascii.len() < 5 {
                continue;
            }
            for &(h, _) in hits {
                let cid = self.canonical_id(h);
                by_cid
                    .entry(cid)
                    .or_default()
                    .entry(lang.as_str())
                    .or_default()
                    .push(ascii.clone());
            }
        }
        let mut counts: HashMap<(String, String), u32> = HashMap::new();
        for langs in by_cid.values() {
            if langs.len() < 2 {
                continue;
            }
            let mut lang_keys: Vec<&str> = langs.keys().copied().collect();
            lang_keys.sort_unstable();
            for i in 0..lang_keys.len() {
                for j in (i + 1)..lang_keys.len() {
                    for sa in &langs[lang_keys[i]] {
                        for sb in &langs[lang_keys[j]] {
                            if sa == sb {
                                continue;
                            }
                            let prefix_len = sa
                                .chars()
                                .zip(sb.chars())
                                .take_while(|(a, b)| a == b)
                                .count();
                            if prefix_len < 3 {
                                continue;
                            }
                            let suf_a: String = sa.chars().skip(prefix_len).collect();
                            let suf_b: String = sb.chars().skip(prefix_len).collect();
                            if (1..=6).contains(&suf_a.len()) && (1..=6).contains(&suf_b.len()) {
                                *counts.entry((suf_a, suf_b)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        for ((src_s, dst_s), cnt) in counts {
            if cnt < 2 {
                continue;
            }
            if let Some(existing) = self
                .cross_lingual_suffix_bridges
                .iter_mut()
                .find(|b| b.src_suffix == src_s && b.dst_suffix == dst_s)
            {
                existing.support = existing.support.max(cnt);
            } else {
                self.cross_lingual_suffix_bridges
                    .push(CrossLingualSuffixBridge {
                        src_suffix: src_s,
                        dst_suffix: dst_s,
                        support: cnt,
                    });
            }
        }
    }

    /// Language-agnostic sleep alignment connecting ungrounded concepts across any languages
    /// via (1) declarative/sleep-induced derivational suffix bridges and (2) 2nd-order typed-
    /// relation / grounded-Hebbian pivot neighborhood overlap (`>= 2` shared pivots, Jaccard `>= 0.50`,
    /// strict homograph/loanword exclusion). Zero hardcoded bilingual word dictionaries (`M137`).
    fn align_cross_lingual_abstract_concepts_in_sleep(&mut self, epoch: u64) {
        self.induce_cross_lingual_suffix_bridges_in_sleep();

        let is_closed = |pos: PartOfSpeech| {
            matches!(
                pos,
                PartOfSpeech::Verb
                    | PartOfSpeech::MotionVerb
                    | PartOfSpeech::Determiner
                    | PartOfSpeech::Pronoun
                    | PartOfSpeech::Conjunction
                    | PartOfSpeech::Preposition
                    | PartOfSpeech::SpatialPreposition
            )
        };

        let mut grounded_cids: Vec<ConceptId> = Vec::new();
        let mut grounded_sigs: HashMap<ConceptId, HashSet<(u8, ConceptId)>> = HashMap::new();
        let mut grounded_labels: HashMap<ConceptId, HashSet<String>> = HashMap::new();
        for (&cid, node) in &self.concepts {
            if !self.is_grounded_lexicon_concept(cid) || is_closed(node.canonical_pos) {
                continue;
            }
            if node.category != SemanticCategory::Abstract
                && !matches!(node.canonical_pos, PartOfSpeech::Noun)
            {
                continue;
            }
            grounded_cids.push(cid);
            let mut sig: HashSet<(u8, ConceptId)> = HashSet::new();
            for rel in self.all_relations_for(cid) {
                if rel.is_confirmed() && rel.source != RelationSource::ThoughtHypothesis {
                    let tgt = self.canonical_id(rel.target);
                    if tgt != cid && self.is_grounded_lexicon_concept(tgt) {
                        sig.insert((rel.relation as u8, tgt));
                    }
                }
            }
            if let Some(&row) = self.concept_to_row.get(&cid) {
                if let Some(adj) = self.synapses.get(row) {
                    for &(nbr, w) in adj {
                        let cn = self.canonical_id(nbr);
                        if w >= 0.45 && cn != cid && self.is_grounded_lexicon_concept(cn) {
                            sig.insert((255, cn));
                        }
                    }
                }
            }
            if !sig.is_empty() {
                grounded_sigs.insert(cid, sig);
            }
        }
        grounded_cids.sort_unstable();

        // Inverted index for O(degree) Path-B neighborhood matching (`M137`).
        let mut pivot_to_dsts: HashMap<(u8, ConceptId), Vec<ConceptId>> = HashMap::new();
        for (&cid, sig) in &grounded_sigs {
            for &edge in sig {
                pivot_to_dsts.entry(edge).or_default().push(cid);
            }
        }
        for dsts in pivot_to_dsts.values_mut() {
            dsts.sort_unstable();
        }

        // Pre-index grounded concepts by ASCII surface for O(1) Path-A lookup (`M137`).
        let mut grounded_by_ascii: HashMap<String, Vec<(LanguageTag, ConceptId)>> = HashMap::new();
        for ((dst_lang, surf), hits) in &self.lexicon {
            let ascii = strip_pt_accents(&surf.trim().to_lowercase());
            for &(raw, _) in hits {
                let c = self.canonical_id(raw);
                if grounded_sigs.contains_key(&c) || self.is_grounded_lexicon_concept(c) {
                    grounded_labels.entry(c).or_default().insert(ascii.clone());
                    grounded_by_ascii
                        .entry(ascii.clone())
                        .or_default()
                        .push((dst_lang.clone(), c));
                }
            }
        }

        let mut seen_src: HashSet<ConceptId> = HashSet::new();
        let mut pairs: Vec<(ConceptId, ConceptId)> = Vec::new();
        let bridges = self.cross_lingual_suffix_bridges.clone();

        for ((src_lang, src_surface), hits) in &self.lexicon {
            let src_ascii = strip_pt_accents(&src_surface.trim().to_lowercase());
            let candidates = bilingual_abstract_candidates_with_bridges(src_surface, &bridges);

            for &(raw_src_cid, _) in hits {
                let src_cid = self.canonical_id(raw_src_cid);
                if seen_src.contains(&src_cid) || self.is_grounded_lexicon_concept(src_cid) {
                    continue;
                }
                let Some(src_node) = self.concepts.get(&src_cid) else {
                    continue;
                };
                if is_closed(src_node.canonical_pos) || src_node.nameless {
                    continue;
                }

                let mut matched_dst: Option<ConceptId> = None;

                // Path A: Derivational cognate suffix bridge (O(1) lookup via `grounded_by_ascii`).
                if !candidates.is_empty() {
                    'cand: for cand_surf in &candidates {
                        if *cand_surf == src_ascii {
                            continue;
                        }
                        let Some(dst_entries) = grounded_by_ascii.get(cand_surf) else {
                            continue;
                        };
                        for (dst_lang, dst_cid_ref) in dst_entries {
                            if dst_lang == src_lang {
                                continue;
                            }
                            let dst_cid = *dst_cid_ref;
                            if dst_cid == src_cid {
                                continue;
                            }
                            let Some(dst_node) = self.concepts.get(&dst_cid) else {
                                continue;
                            };
                            if is_closed(dst_node.canonical_pos) {
                                continue;
                            }
                            let valid_cat = dst_node.category == SemanticCategory::Abstract
                                || (matches!(dst_node.canonical_pos, PartOfSpeech::Noun)
                                    && src_node.category == SemanticCategory::Abstract);
                            if valid_cat {
                                matched_dst = Some(dst_cid);
                                break 'cand;
                            }
                        }
                    }
                }

                // Path B: Language-agnostic 2nd-order typed-relation / grounded-pivot neighborhood
                // via inverted index (`O(degree)`, zero `O(|V|^2)` scan).
                if matched_dst.is_none() {
                    let mut src_sig: HashSet<(u8, ConceptId)> = HashSet::new();
                    for rel in self.all_relations_for(src_cid) {
                        if rel.is_confirmed() && rel.source != RelationSource::ThoughtHypothesis {
                            let tgt = self.canonical_id(rel.target);
                            if tgt != src_cid && self.is_grounded_lexicon_concept(tgt) {
                                src_sig.insert((rel.relation as u8, tgt));
                            }
                        }
                    }
                    if let Some(&row) = self.concept_to_row.get(&src_cid) {
                        if let Some(adj) = self.synapses.get(row) {
                            for &(nbr, w) in adj {
                                let cn = self.canonical_id(nbr);
                                if w >= 0.45 && cn != src_cid && self.is_grounded_lexicon_concept(cn)
                                {
                                    src_sig.insert((255, cn));
                                }
                            }
                        }
                    }
                    if src_sig.len() >= 2 {
                        let mut inter_counts: HashMap<ConceptId, usize> = HashMap::new();
                        for edge in &src_sig {
                            if let Some(dsts) = pivot_to_dsts.get(edge) {
                                if dsts.len() > 512 {
                                    continue;
                                }
                                for &dst_cid in dsts {
                                    if dst_cid != src_cid {
                                        *inter_counts.entry(dst_cid).or_insert(0) += 1;
                                    }
                                }
                            }
                        }
                        let mut best: Option<(ConceptId, f32, usize)> = None;
                        let mut runner_up = 0.0f32;
                        let mut cand_list: Vec<(ConceptId, usize)> =
                            inter_counts.into_iter().filter(|&(_, c)| c >= 2).collect();
                        cand_list.sort_unstable_by_key(|&(cid, _)| cid.0);
                        for (dst_cid, inter) in cand_list {
                            if grounded_labels
                                .get(&dst_cid)
                                .is_some_and(|ls| ls.contains(&src_ascii))
                            {
                                continue;
                            }
                            let Some(dst_sig) = grounded_sigs.get(&dst_cid) else {
                                continue;
                            };
                            let union = (src_sig.len() + dst_sig.len() - inter).max(1);
                            let jaccard = inter as f32 / union as f32;
                            if jaccard >= 0.50 {
                                match best {
                                    Some((_, bs, _)) if jaccard > bs => {
                                        runner_up = bs;
                                        best = Some((dst_cid, jaccard, inter));
                                    }
                                    None => {
                                        best = Some((dst_cid, jaccard, inter));
                                    }
                                    _ if jaccard > runner_up => {
                                        runner_up = jaccard;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if let Some((dst_cid, bs, _)) = best {
                            if bs - runner_up >= 0.15 {
                                matched_dst = Some(dst_cid);
                            }
                        }
                    }
                }

                if let Some(dst_cid) = matched_dst {
                    let already_in_src = self.lexicon.iter().any(|((l, _), hs)| {
                        l == src_lang
                            && hs.iter().any(|&(c, _)| self.canonical_id(c) == dst_cid)
                    });
                    if !already_in_src {
                        seen_src.insert(src_cid);
                        pairs.push((dst_cid, src_cid));
                    }
                }
            }
        }

        for (dst_cid, src_cid) in pairs {
            self.record_explicit_identity(dst_cid, src_cid, epoch);
        }
    }

    fn has_disjoint_perceptual_modalities(&self, a: ConceptId, b: ConceptId) -> bool {
        let mut mods_a: Vec<ModalityId> = self
            .modality_prototypes
            .keys()
            .filter(|(c, _)| *c == a)
            .map(|(_, m)| m.clone())
            .collect();
        if self.visual_prototypes.contains_key(&a) && !mods_a.contains(&ModalityId::vision()) {
            mods_a.push(ModalityId::vision());
        }
        let mut mods_b: Vec<ModalityId> = self
            .modality_prototypes
            .keys()
            .filter(|(c, _)| *c == b)
            .map(|(_, m)| m.clone())
            .collect();
        if self.visual_prototypes.contains_key(&b) && !mods_b.contains(&ModalityId::vision()) {
            mods_b.push(ModalityId::vision());
        }
        (!mods_a.is_empty() || !mods_b.is_empty())
            && !mods_a.iter().any(|ma| mods_b.contains(ma))
    }

    /// True iff one concept is a nameless invented abstraction and the other is a named
    /// non-abstraction lexical concept that is ungrounded or already `SemanticCategory::Abstract`.
    /// Enables Wake->Sleep lexical naming of invented `L1..Lk` concepts without merging into
    /// grounded concrete nouns (`M137`).
    fn is_abstraction_lexical_naming_pair(&self, ca: ConceptId, cb: ConceptId) -> bool {
        let check = |abs_id: ConceptId, lex_id: ConceptId| -> bool {
            if !self.is_nameless(abs_id) || !self.is_invented_abstraction(abs_id) {
                return false;
            }
            if self.is_nameless(lex_id) || self.is_invented_abstraction(lex_id) {
                return false;
            }
            let Some(lex_node) = self.concepts.get(&lex_id) else {
                return false;
            };
            !self.is_grounded_lexicon_concept(lex_id)
                || lex_node.category == SemanticCategory::Abstract
        };
        check(ca, cb) || check(cb, ca)
    }

    /// Records cross-modal co-activation evidence between `a` and `b` during wakefulness,
    /// guarded so only complementary modalities OR invented-abstraction lexical naming pairs
    /// with at least one nameless concept accumulate merge evidence (`M137`).
    pub fn record_cross_modal_coactivation(
        &mut self,
        a: ConceptId,
        b: ConceptId,
        strength: f32,
        epoch: u64,
    ) -> bool {
        let ca = self.canonical_id(a);
        let cb = self.canonical_id(b);
        if ca == cb {
            return false;
        }
        let (Some(na), Some(nb)) = (self.concepts.get(&ca), self.concepts.get(&cb)) else {
            return false;
        };
        let is_closed = |pos: PartOfSpeech| {
            matches!(
                pos,
                PartOfSpeech::Determiner
                    | PartOfSpeech::Pronoun
                    | PartOfSpeech::Conjunction
                    | PartOfSpeech::SpatialPreposition
                    | PartOfSpeech::Adverb
            )
        };
        if is_closed(na.canonical_pos) || is_closed(nb.canonical_pos) {
            return false;
        }
        if !self.is_nameless(ca) && !self.is_nameless(cb) {
            return false;
        }
        if !self.has_disjoint_perceptual_modalities(ca, cb)
            && !self.is_abstraction_lexical_naming_pair(ca, cb)
        {
            return false;
        }
        let key = if ca <= cb { (ca, cb) } else { (cb, ca) };
        let entry = self.identity_evidence.entry(key).or_default();
        entry.co_occurrences = entry.co_occurrences.saturating_add(1);
        entry.strength += strength.clamp(0.05, 1.0);
        entry.last_epoch = epoch;
        true
    }

    /// Explicitly marks `a` and `b` as the same real-world referent so the next sleep unifies them.
    pub fn record_explicit_identity(&mut self, a: ConceptId, b: ConceptId, epoch: u64) -> bool {
        let ca = self.canonical_id(a);
        let cb = self.canonical_id(b);
        if ca == cb || !self.concepts.contains_key(&ca) || !self.concepts.contains_key(&cb) {
            return false;
        }
        let key = if ca <= cb { (ca, cb) } else { (cb, ca) };
        let entry = self.identity_evidence.entry(key).or_default();
        entry.explicit_links = entry.explicit_links.saturating_add(1);
        entry.strength += 1.25;
        entry.last_epoch = epoch;
        true
    }

    fn zero_embedding_row(&mut self, cid: ConceptId) {
        if self.dim == 0 {
            return;
        }
        let Some(&row) = self.concept_to_row.get(&cid) else {
            return;
        };
        let Some(start) = row.checked_mul(self.dim) else {
            return;
        };
        let Some(end) = start.checked_add(self.dim) else {
            return;
        };
        let mut cleared = false;
        if self.quantized_storage {
            let mut guard = self.quantized_slab.write();
            if let Some(dst) = guard.rows_i8.get_mut(start..end) {
                dst.fill(0);
                if let Some(s) = guard.scales.get_mut(row) {
                    *s = 0.0;
                }
                cleared = true;
            }
        } else if let Some(dst) = self.embedding_data.get_mut(start..end) {
            dst.fill(0.0);
            cleared = true;
        }
        if cleared && !self.dirty_embedding_rows.contains(&row) {
            self.dirty_embedding_rows.push(row);
        }
    }

    /// Unifies duplicate modality-specific concepts (`C_word` + `C_vis` / `C_audio`) into one
    /// canonical multimodal concept once cross-modal evidence or explicit teaching exceeds threshold.
    pub fn unify_concepts_in_sleep(
        &mut self,
        cfg: &SleepConfig,
    ) -> Vec<(ConceptId, ConceptId, String, Vec<ModalityId>, f32)> {
        let mut candidates: Vec<((ConceptId, ConceptId), IdentityEvidence)> = self
            .identity_evidence
            .iter()
            .filter(|(_, ev)| {
                ev.explicit_links >= 1
                    || (ev.co_occurrences >= cfg.min_unify_cooccurrences
                        && ev.strength >= cfg.min_unify_strength)
            })
            .map(|(&pair, ev)| (pair, ev.clone()))
            .collect();
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_by(|a, b| {
            b.1.explicit_links
                .cmp(&a.1.explicit_links)
                .then_with(|| b.1.strength.total_cmp(&a.1.strength))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut unified = Vec::new();

        for ((raw_a, raw_b), ev) in candidates {
            let ca = self.canonical_id(raw_a);
            let cb = self.canonical_id(raw_b);
            if ca == cb || !self.concepts.contains_key(&ca) || !self.concepts.contains_key(&cb) {
                continue;
            }
            if ev.explicit_links == 0
                && ((!self.is_nameless(ca) && !self.is_nameless(cb))
                    || (!self.has_disjoint_perceptual_modalities(ca, cb)
                        && !self.is_abstraction_lexical_naming_pair(ca, cb)))
            {
                continue;
            }

            let a_named = !self.is_nameless(ca);
            let b_named = !self.is_nameless(cb);
            let a_grounded = self.is_grounded_lexicon_concept(ca);
            let b_grounded = self.is_grounded_lexicon_concept(cb);
            let (keep, absorbed) = if a_named && !b_named {
                (ca, cb)
            } else if b_named && !a_named {
                (cb, ca)
            } else if a_grounded && !b_grounded {
                (ca, cb)
            } else if b_grounded && !a_grounded {
                (cb, ca)
            } else if ca <= cb {
                (ca, cb)
            } else {
                (cb, ca)
            };

            // 1. Migrate perceptual prototypes & clear absorbed prototype slots.
            let abs_mods: Vec<(ModalityId, Vec<f32>)> = self
                .modality_prototypes
                .keys()
                .filter(|(c, _)| *c == absorbed)
                .filter_map(|(c, m)| {
                    self.modality_prototypes
                        .get(&(*c, m.clone()))
                        .map(|v| (m.clone(), v.clone()))
                })
                .collect();
            for (m, _) in &abs_mods {
                self.modality_prototypes.remove(&(absorbed, m.clone()));
                self.change_tracker
                    .dirty_modality_prototypes
                    .insert((absorbed, m.clone()));
                if *m != ModalityId::text() {
                    self.dirty_vram_modality_removals.insert(m.clone());
                }
            }
            if let Some(vis) = self.visual_prototypes.remove(&absorbed) {
                self.change_tracker
                    .dirty_modality_prototypes
                    .insert((absorbed, ModalityId::vision()));
                self.dirty_vram_modality_removals.insert(ModalityId::vision());
                if !abs_mods.iter().any(|(m, _)| *m == ModalityId::vision()) {
                    let existing = self.visual_prototypes.get(&keep).cloned();
                    let next_vis = match existing {
                        Some(kv) => blend_unit_vecs(&[(&kv, 0.70), (&vis, 0.30)], self.dim),
                        None => vis,
                    };
                    self.visual_prototypes.insert(keep, next_vis.clone());
                    self.modality_prototypes
                        .insert((keep, ModalityId::vision()), next_vis);
                    self.change_tracker
                        .dirty_modality_prototypes
                        .insert((keep, ModalityId::vision()));
                    self.dirty_vram_modality_removals.insert(ModalityId::vision());
                }
            }
            for (m, proto) in abs_mods {
                let existing = self.modality_prototypes.get(&(keep, m.clone())).cloned();
                let next_p = match existing {
                    Some(kp) => blend_unit_vecs(&[(&kp, 0.70), (&proto, 0.30)], self.dim),
                    None => proto,
                };
                if m == ModalityId::vision() {
                    self.visual_prototypes.insert(keep, next_p.clone());
                }
                if m != ModalityId::text() {
                    self.dirty_vram_modality_removals.insert(m.clone());
                }
                self.modality_prototypes.insert((keep, m.clone()), next_p);
                self.change_tracker
                    .dirty_modality_prototypes
                    .insert((keep, m));
            }

            // 2. Migrate lexemes & reverse_lexicon entries cleanly (skipping scan when absorbed is nameless).
            let abs_langs: Vec<(LanguageTag, Vec<(String, f32)>)> = if self.is_nameless(absorbed) {
                Vec::new()
            } else {
                self.reverse_lexicon
                    .keys()
                    .filter(|(c, _)| *c == absorbed)
                    .filter_map(|(c, l)| {
                        self.reverse_lexicon
                            .get(&(*c, l.clone()))
                            .map(|entries| (l.clone(), entries.clone()))
                    })
                    .collect()
            };
            let migrated_lex = !abs_langs.is_empty();
            for (lang, entries) in abs_langs {
                self.reverse_lexicon.remove(&(absorbed, lang.clone()));
                for (surf, conf) in entries {
                    self.change_tracker
                        .dirty_lexemes
                        .insert((lang.clone(), surf.clone()));
                    if let Some(lex_hits) = self.lexicon.get_mut(&(lang.clone(), surf.clone())) {
                        for item in lex_hits.iter_mut() {
                            if item.0 == absorbed {
                                item.0 = keep;
                            }
                        }
                        let mut dedup: Vec<(ConceptId, f32)> = Vec::new();
                        for &(cid, c_w) in lex_hits.iter() {
                            if let Some(ex) = dedup.iter_mut().find(|(id, _)| *id == cid) {
                                ex.1 = ex.1.max(c_w);
                            } else {
                                dedup.push((cid, c_w));
                            }
                        }
                        dedup.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        *lex_hits = dedup;
                    }
                    let rev = self.reverse_lexicon.entry((keep, lang.clone())).or_default();
                    if let Some(ex) = rev.iter_mut().find(|(w, _)| *w == surf) {
                        ex.1 = ex.1.max(conf);
                    } else {
                        rev.push((surf, conf));
                    }
                    rev.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            }

            let abs_canon: Vec<(LanguageTag, String)> = self
                .canonical_labels
                .keys()
                .filter(|(c, _)| *c == absorbed)
                .filter_map(|(c, l)| {
                    self.canonical_labels
                        .get(&(*c, l.clone()))
                        .map(|lbl| (l.clone(), lbl.clone()))
                })
                .collect();
            for (lang, lbl) in abs_canon {
                self.canonical_labels.remove(&(absorbed, lang.clone()));
                self.canonical_labels.entry((keep, lang.clone())).or_insert(lbl);
                self.change_tracker
                    .dirty_canonical_labels
                    .insert((absorbed, lang.clone()));
                self.change_tracker.dirty_canonical_labels.insert((keep, lang));
            }

            // 3. Blend keep embedding only for ungrounded concepts (grounded WordNet synsets
            //    keep their semantic geometry intact while absorbing modality prototypes above),
            //    and always zero the absorbed embedding row in place for VRAM consistency.
            if !self.is_grounded_lexicon_concept(keep) {
                if let (Some(k_emb), Some(a_emb)) = (
                    self.concept_embedding(keep).map(ToOwned::to_owned),
                    self.concept_embedding(absorbed).map(ToOwned::to_owned),
                ) {
                    let blended = blend_unit_vecs(&[(&k_emb, 0.70), (&a_emb, 0.30)], self.dim);
                    self.set_concept_embedding(keep, blended);
                }
            }
            if let Some(abs_lbl) = self.any_label_index.remove(&absorbed) {
                self.any_label_index.entry(keep).or_insert(abs_lbl);
            }
            self.zero_embedding_row(absorbed);

            // 4. Update ConceptNode metadata.
            let abs_node = self.concepts.remove(&absorbed);
            let now_has_vis = self.visual_prototypes.contains_key(&keep);
            if let Some(keep_node) = self.concepts.get_mut(&keep) {
                keep_node.has_visual_prototype = now_has_vis;
                if let Some(ref an) = abs_node {
                    if keep_node.definition.is_none() {
                        keep_node.definition = an.definition.clone();
                    }
                    if an.category == SemanticCategory::Abstract
                        && keep_node.category == SemanticCategory::Unknown
                    {
                        keep_node.category = SemanticCategory::Abstract;
                    }
                    if an.is_ontology_root {
                        keep_node.is_ontology_root = true;
                    }
                }
                if migrated_lex {
                    keep_node.nameless = false;
                }
            }

            // 5. Remap symmetric Hebbian synapses cleanly in O(deg(absorbed)).
            if let Some(&abs_row) = self.concept_to_row.get(&absorbed) {
                let abs_edges = self.synapses.get(abs_row).cloned().unwrap_or_default();
                for &(nbr, w) in &abs_edges {
                    let target = if nbr == absorbed || nbr == keep {
                        keep
                    } else {
                        nbr
                    };
                    if target != keep {
                        let prev = self.synapse_weight(keep, target);
                        self.add_synapse(keep, target, prev.max(w));
                    }
                    if let Some(&nbr_row) = self.concept_to_row.get(&nbr) {
                        if let Some(nbr_adj) = self.synapses.get_mut(nbr_row) {
                            nbr_adj.retain(|(c, _)| *c != absorbed);
                        }
                        self.mark_synapse_row_dirty(nbr_row);
                    }
                }
                if let Some(&keep_row) = self.concept_to_row.get(&keep) {
                    if let Some(keep_adj) = self.synapses.get_mut(keep_row) {
                        keep_adj.retain(|(c, _)| *c != absorbed);
                    }
                    self.mark_synapse_row_dirty(keep_row);
                }
                if let Some(adj) = self.synapses.get_mut(abs_row) {
                    adj.clear();
                }
                self.mark_synapse_row_dirty(abs_row);
            }

            // 6. Remap relations, emergent categories, episodes, and saved frames.
            for rel in &mut self.relations {
                if rel.subject == absorbed {
                    rel.subject = keep;
                }
                if rel.target == absorbed {
                    rel.target = keep;
                }
            }
            for ec in &mut self.emergent_categories {
                if ec.anchor_concept == absorbed {
                    ec.anchor_concept = keep;
                }
                for m in &mut ec.members {
                    if *m == absorbed {
                        *m = keep;
                    }
                }
                ec.members.sort_unstable();
                ec.members.dedup();
            }
            for ep in &mut self.episodes {
                for (c, _) in &mut ep.active_concepts {
                    if *c == absorbed {
                        *c = keep;
                    }
                }
            }
            for sf in &mut self.saved_frames {
                if sf.concept_id == absorbed {
                    sf.concept_id = keep;
                }
            }

            // 7. Record canonical merge alias, graduate from quarantine & remap identity_evidence
            //    plus ConceptProgram, ProceduralSkill, and RelationalAbstraction references (`M137`).
            self.concept_programs.remap_concept_id(absorbed, keep);
            self.procedural_skills.remap_concept_id(absorbed, keep);
            for ra in &mut self.relational_abstractions {
                ra.remap_concept_id(absorbed, keep);
            }
            self.speaker_memory.remap_concept_id(absorbed, keep);
            self.epistemic_state.remap_agent_id(absorbed, keep);
            self.change_tracker.epistemic_dirty = true;
            self.merged_into.insert(absorbed, keep);
            self.quarantine.remove(&absorbed);
            self.quarantine.remove(&keep);
            self.change_tracker.dirty_merged.insert(absorbed);
            self.change_tracker.dirty_concepts.insert(keep);
            self.change_tracker.relations_override_needed = true;
            self.change_tracker.emergent_dirty = true;
            let old_ev = std::mem::take(&mut self.identity_evidence);
            for ((x, y), e) in old_ev {
                let cx = self.canonical_id(x);
                let cy = self.canonical_id(y);
                if cx == cy || cx == keep && cy == absorbed || cy == keep && cx == absorbed {
                    continue;
                }
                let k = if cx <= cy { (cx, cy) } else { (cy, cx) };
                let slot = self.identity_evidence.entry(k).or_default();
                slot.co_occurrences = slot.co_occurrences.saturating_add(e.co_occurrences);
                slot.strength += e.strength;
                slot.explicit_links = slot.explicit_links.saturating_add(e.explicit_links);
                slot.last_epoch = slot.last_epoch.max(e.last_epoch);
            }

            let keep_label = self.label_for(keep, &LanguageTag::en());
            let modalities_merged = self.concept_modalities(keep);
            unified.push((keep, absorbed, keep_label, modalities_merged, ev.strength));
        }

        if !unified.is_empty() {
            self.rebuild_relations_index();
        }
        unified
    }

    /// Absorbs newly linked hyponyms into existing emergent categories and materializes
    /// any new emergent category whose `Hypernym` anchor reaches critical mass and cohesion.
    pub fn discover_emergent_categories(
        &mut self,
        cfg: &SleepConfig,
        sleep_cycle: u64,
    ) -> Vec<(CategoryId, String, ConceptId, usize)> {
        if self.dim == 0 {
            return Vec::new();
        }

        // 1. Absorb newly defined Hypernym subjects targeting existing emergent category anchors.
        for ec_idx in 0..self.emergent_categories.len() {
            let ec_id = self.emergent_categories[ec_idx].id;
            let anchor_cid = self.emergent_categories[ec_idx].anchor_concept;
            let mut newly_added: Vec<ConceptId> = Vec::new();
            for rel in &self.relations {
                if rel.relation == SemanticRelationKind::Hypernym
                    && !matches!(
                        rel.source,
                        RelationSource::Dictionary | RelationSource::ThoughtHypothesis
                    )
                    && rel.is_confirmed()
                    && rel.target == anchor_cid
                    && !self.emergent_categories[ec_idx]
                        .members
                        .contains(&rel.subject)
                    && !newly_added.contains(&rel.subject)
                {
                    newly_added.push(rel.subject);
                }
            }
            if newly_added.is_empty() {
                continue;
            }
            for &mid in &newly_added {
                if let Some(node) = self.concepts.get_mut(&mid) {
                    node.emergent_category = Some(ec_id);
                    node.provisional = false;
                }
                self.quarantine.remove(&mid);
                self.change_tracker.dirty_concepts.insert(mid);
                self.change_tracker.emergent_dirty = true;
                self.emergent_categories[ec_idx].members.push(mid);
            }
            let members_snapshot = self.emergent_categories[ec_idx].members.clone();
            let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(members_snapshot.len() + 1);
            if let Some(a_emb) = self.concept_embedding(anchor_cid) {
                vecs.push(a_emb.to_vec());
            }
            for &mid in &members_snapshot {
                if let Some(m_emb) = self.concept_embedding(mid) {
                    vecs.push(m_emb.to_vec());
                }
            }
            let parts: Vec<(&[f32], f32)> = vecs.iter().map(|v| (v.as_slice(), 1.0)).collect();
            let proto = blend_unit_vecs(&parts, self.dim);
            if l2_norm(&proto) > 1e-4 {
                for mid in newly_added {
                    if let Some(m_emb) = self.concept_embedding(mid).map(ToOwned::to_owned) {
                        let alpha = if self.is_grounded_lexicon_concept(mid) {
                            0.05
                        } else {
                            0.20
                        };
                        let aligned =
                            blend_unit_vecs(&[(&m_emb, 1.0 - alpha), (&proto, alpha)], self.dim);
                        self.set_concept_embedding(mid, aligned);
                    }
                }
                self.emergent_categories[ec_idx].prototype = proto;
            }
        }

        // 2. Group non-Dictionary confirmed Hypernym relations by target anchor deterministically.
        let mut by_anchor: std::collections::BTreeMap<ConceptId, Vec<ConceptId>> =
            std::collections::BTreeMap::new();
        for rel in &self.relations {
            if rel.relation != SemanticRelationKind::Hypernym
                || matches!(
                    rel.source,
                    RelationSource::Dictionary | RelationSource::ThoughtHypothesis
                )
                || !rel.is_confirmed()
            {
                continue;
            }
            let entry = by_anchor.entry(rel.target).or_default();
            if !entry.contains(&rel.subject) {
                entry.push(rel.subject);
            }
        }

        let min_members = cfg.min_emergent_cluster_members.max(2);
        let mut materialized = Vec::new();

        for (anchor_cid, members) in by_anchor {
            if members.len() < min_members {
                continue;
            }
            if self
                .emergent_categories
                .iter()
                .any(|ec| ec.anchor_concept == anchor_cid)
            {
                continue;
            }
            if self.is_generic_ontology_root(anchor_cid) {
                continue;
            }
            let anchor_en = self.label_for(anchor_cid, &LanguageTag::en());
            let Some(anchor_emb) = self.concept_embedding(anchor_cid).map(ToOwned::to_owned) else {
                continue;
            };
            let mut member_vecs: Vec<(ConceptId, Vec<f32>)> = Vec::with_capacity(members.len());
            for &mid in &members {
                if let Some(m_emb) = self.concept_embedding(mid) {
                    member_vecs.push((mid, m_emb.to_vec()));
                }
            }
            if member_vecs.len() < min_members {
                continue;
            }

            let mut parts: Vec<(&[f32], f32)> = Vec::with_capacity(member_vecs.len() + 1);
            parts.push((&anchor_emb, 1.0));
            for (_, v) in &member_vecs {
                parts.push((v.as_slice(), 1.0));
            }
            let proto = blend_unit_vecs(&parts, self.dim);
            if l2_norm(&proto) <= 1e-4 {
                continue;
            }

            let cohesion = member_vecs
                .iter()
                .map(|(_, v)| cosine_similarity(v, &proto))
                .sum::<f32>()
                / (member_vecs.len() as f32);
            if !cohesion.is_finite() || cohesion < cfg.min_emergent_cohesion {
                continue;
            }

            let too_close_to_existing = self
                .emergent_categories
                .iter()
                .any(|ec| cosine_similarity(&ec.prototype, &proto) >= 0.92);
            if too_close_to_existing {
                continue;
            }

            let cat_id = CategoryId(self.next_category_id);
            self.next_category_id = self.next_category_id.saturating_add(1);

            for (mid, m_emb) in &member_vecs {
                let alpha = if self.is_grounded_lexicon_concept(*mid) {
                    0.05
                } else {
                    0.20
                };
                let aligned = blend_unit_vecs(
                    &[(m_emb.as_slice(), 1.0 - alpha), (&proto, alpha)],
                    self.dim,
                );
                self.set_concept_embedding(*mid, aligned);
                if let Some(node) = self.concepts.get_mut(mid) {
                    node.emergent_category = Some(cat_id);
                    node.provisional = false;
                }
                self.quarantine.remove(mid);
                self.change_tracker.dirty_concepts.insert(*mid);
            }
            self.change_tracker.emergent_dirty = true;

            let member_ids: Vec<ConceptId> = member_vecs.iter().map(|(mid, _)| *mid).collect();
            let member_count = member_ids.len();
            self.emergent_categories.push(EmergentCategory {
                id: cat_id,
                name: anchor_en.clone(),
                anchor_concept: anchor_cid,
                prototype: proto,
                members: member_ids,
                origin_sleep_cycle: sleep_cycle,
            });
            materialized.push((cat_id, anchor_en, anchor_cid, member_count));
        }

        materialized
    }

    /// Finds visually grounded concepts matching `visual_embedding` above `min_similarity`.
    pub fn match_visual_prototype(
        &self,
        visual_embedding: &[f32],
        min_similarity: f32,
    ) -> Vec<(ConceptId, f32)> {
        if visual_embedding.len() != self.dim {
            return Vec::new();
        }
        let mut matches: Vec<(ConceptId, f32)> = self
            .visual_prototypes
            .iter()
            .filter_map(|(&cid, proto)| {
                let sim = cosine_similarity(visual_embedding, proto);
                (sim >= min_similarity).then_some((cid, sim))
            })
            .collect();
        matches.sort_by(|a, b| b.1.total_cmp(&a.1));
        matches
    }

    /// Induces a new concept dynamically (e.g. a novel location inferred from syntax without labeled samples).
    #[allow(clippy::too_many_arguments)]
    fn blend_neighbor_embeddings(&self, active_neighbors: &[(ConceptId, f32)]) -> Option<Vec<f32>> {
        if active_neighbors.is_empty() || self.dim == 0 {
            return None;
        }
        let mut n_parts: Vec<(&[f32], f32)> = Vec::new();
        for &(nid, act) in active_neighbors {
            if act > 0.0 {
                if let Some(emb) = self.concept_embedding(nid) {
                    n_parts.push((emb, act));
                }
            }
        }
        if n_parts.is_empty() {
            return None;
        }
        let v = blend_unit_vecs(&n_parts, self.dim);
        (l2_norm(&v) > 1e-4).then_some(v)
    }

    #[inline]
    fn initial_induction_synapse_weight(act: f32) -> f32 {
        // Keep initial single-sighting co-occurrence links below ConsolidatedFloor (0.22)
        // so transient corpus noise decays unless corroborated across repeated encounters.
        (0.12 * act).clamp(0.08, 0.13)
    }

    /// Induces a new concept from syntactic context, anchoring its representation in its
    /// category prototype, surface hash, co-occurring neighbors, and optional workspace context.
    #[allow(clippy::too_many_arguments)]
    pub fn induce_concept(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        pos: PartOfSpeech,
        category: SemanticCategory,
        context_hint: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        let normalized = normalize_token(surface);
        if let Some(existing) = self.lexicon.get(&(lang.clone(), normalized.clone())) {
            if let Some(&(cid, _)) = existing.first() {
                return Ok(cid);
            }
        }

        let surface_basis =
            deterministic_unit_vec(stable_hash(normalized.as_bytes()), self.dim);
        let cat_anchor = self.category_prototype(category);
        let neighbor_vec = self.blend_neighbor_embeddings(active_neighbors);
        let norm_ctx = (context_hint.len() == self.dim && neuroaxis_core::l2_norm(context_hint) > 1e-4)
            .then(|| l2_normalize(context_hint));

        let mut parts: Vec<(&[f32], f32)> = vec![(&cat_anchor, 0.45), (&surface_basis, 0.30)];
        if let Some(ref nv) = neighbor_vec {
            parts.push((nv.as_slice(), 0.25));
        }
        if let Some(ref nc) = norm_ctx {
            parts.push((nc.as_slice(), 0.15));
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            category,
            pos,
            Some(format!("Induced {:?} concept for '{}'", category, normalized)),
            emb,
            None,
            epoch,
        )?;
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.85);

        // Link newly induced concept to active context concepts (and canonical category anchor).
        for &(neighbor, act) in active_neighbors {
            self.add_synapse(id, neighbor, Self::initial_induction_synapse_weight(act));
        }
        let anchor_words: &[(&str, f32)] = match category {
            SemanticCategory::Location => &[("place", 0.70)],
            SemanticCategory::PhysicalObject => &[("object", 0.65), ("thing", 0.65)],
            SemanticCategory::Action => &[("action", 0.65)],
            SemanticCategory::Property => &[("property", 0.65)],
            SemanticCategory::Abstract => &[("concept", 0.65), ("idea", 0.65)],
            _ => &[],
        };
        for &(anchor_word, w) in anchor_words {
            if let Some(hits) = self.lookup_lexeme(&LanguageTag::en(), anchor_word) {
                if let Some(&(anchor_id, _)) = hits.first() {
                    self.add_synapse(id, anchor_id, w);
                    break;
                }
            }
        }

        Ok(id)
    }

    /// All emergent semantic categories materialized during sleep consolidation.
    pub fn emergent_categories(&self) -> &[EmergentCategory] {
        &self.emergent_categories
    }

    /// Looks up an emergent semantic category by its [`CategoryId`].
    pub fn emergent_category(&self, id: CategoryId) -> Option<&EmergentCategory> {
        self.emergent_categories.iter().find(|ec| ec.id == id)
    }

    /// Returns a human-readable category label for `cid` (`Emergent(<name>)`, `Provisional(Unknown)`,
    /// or the canonical [`SemanticCategory`] debug name).
    pub fn category_display_name(&self, cid: ConceptId) -> String {
        let Some(node) = self.concepts.get(&cid) else {
            return "Unknown".to_string();
        };
        if let Some(ec_id) = node.emergent_category {
            if let Some(ec) = self.emergent_category(ec_id) {
                return format!("Emergent({})", ec.name);
            }
            return format!("Emergent({ec_id})");
        }
        if node.provisional {
            return "Provisional(Unknown)".to_string();
        }
        format!("{:?}", node.category)
    }

    fn rebuild_relations_index(&mut self) {
        self.relations_by_subject.clear();
        for (idx, rel) in self.relations.iter().enumerate() {
            let subj = self.canonical_id(rel.subject);
            self.relations_by_subject.entry(subj).or_default().push(idx);
        }
    }

    fn index_pushed_relation(&mut self, idx: usize) {
        if let Some(rel) = self.relations.get(idx) {
            let subj = self.canonical_id(rel.subject);
            self.relations_by_subject.entry(subj).or_default().push(idx);
        }
    }

    /// Seeds confirmed dictionary typed semantic relations (e.g. WordNet `Hypernym`/`PartOf`)
    /// in bulk, deduplicating against existing canonical triples and rebuilding the $O(1)$ index.
    pub fn seed_dictionary_relations_bulk(
        &mut self,
        edges: &[(ConceptId, SemanticRelationKind, ConceptId, f32)],
    ) -> usize {
        if edges.is_empty() {
            return 0;
        }
        let mut seen: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = self
            .relations
            .iter()
            .filter(|r| r.source != RelationSource::ThoughtHypothesis)
            .map(|r| {
                (
                    self.canonical_id(r.subject),
                    r.relation,
                    self.canonical_id(r.target),
                )
            })
            .collect();
        let mut inserted = 0usize;
        for &(raw_s, rel, raw_t, weight) in edges {
            let subj = self.canonical_id(raw_s);
            let tgt = self.canonical_id(raw_t);
            if subj == tgt
                || !self.concepts.contains_key(&subj)
                || !self.concepts.contains_key(&tgt)
            {
                continue;
            }
            if seen.insert((subj, rel, tgt)) {
                self.relations.push(ConceptRelation {
                    subject: subj,
                    relation: rel,
                    target: tgt,
                    weight: weight.clamp(0.5, 1.0),
                    origin_epoch: 0,
                    source: RelationSource::Dictionary,
                    evidence_count: 1,
                    contradictions: 0,
                    last_seen_epoch: 0,
                    stability: 2.0,
                    premises: Vec::new(),
                });
                inserted += 1;
            }
        }
        if inserted > 0 {
            // A dictionary edge supersedes the same claim held as a thought.
            self.relations.retain(|r| {
                r.source != RelationSource::ThoughtHypothesis
                    || !seen.contains(&(r.subject, r.relation, r.target))
            });
            self.rebuild_relations_index();
            self.change_tracker.relations_override_needed = true;
        }
        inserted
    }

    /// All typed semantic relationships recorded in memory (including staged candidates).
    pub fn relations(&self) -> &[ConceptRelation] {
        &self.relations
    }

    /// All outgoing typed semantic relationships, including staged corpus candidates but not
    /// unverified thoughts, which only [`Self::thought_hypotheses`] exposes.
    pub fn all_relations_for(&self, cid: ConceptId) -> Vec<&ConceptRelation> {
        let canon = self.canonical_id(cid);
        let Some(indices) = self.relations_by_subject.get(&canon) else {
            return Vec::new();
        };
        indices
            .iter()
            .filter_map(|&idx| self.relations.get(idx))
            .filter(|r| !r.is_unverified_thought())
            .collect()
    }

    /// Confirmed outgoing typed semantic relationships originating at `cid` (canonicalized).
    pub fn relations_for(&self, cid: ConceptId) -> Vec<(SemanticRelationKind, ConceptId, f32)> {
        let canon = self.canonical_id(cid);
        let Some(indices) = self.relations_by_subject.get(&canon) else {
            return Vec::new();
        };
        indices
            .iter()
            .filter_map(|&idx| self.relations.get(idx))
            .filter(|r| r.is_confirmed())
            .map(|r| (r.relation, self.canonical_id(r.target), r.weight))
            .collect()
    }

    /// Stores a syntactic frame observation around `concept_id` for offline category replay.
    pub fn record_frame_context(
        &mut self,
        concept_id: ConceptId,
        lang: LanguageTag,
        features: Vec<(String, f32)>,
        epoch: u64,
    ) {
        if features.is_empty() || !self.concepts.contains_key(&concept_id) {
            return;
        }
        while self.saved_frames.len() >= MAX_SAVED_FRAMES {
            self.saved_frames.pop_front();
        }
        self.saved_frames.push_back(SavedFrameContext {
            concept_id,
            lang: lang.clone(),
            features: features.clone(),
            origin_epoch: epoch,
        });
        if self.change_tracker.saved_frames_written.len() >= MAX_SAVED_FRAMES {
            self.change_tracker.saved_frames_written.remove(0);
        }
        self.change_tracker
            .saved_frames_written
            .push(SavedFrameContext {
                concept_id,
                lang,
                features,
                origin_epoch: epoch,
            });
    }

    /// Retrieves captured frame contexts matching any concept in `members`.
    pub fn saved_frames_for_concepts(&self, members: &[ConceptId]) -> Vec<FrameSample> {
        self.saved_frames
            .iter()
            .filter(|f| members.contains(&f.concept_id))
            .map(|f| (f.lang.clone(), f.features.clone()))
            .collect()
    }

    /// Retrieves up to `limit` recent non-provisional frame contexts belonging to core categories
    /// outside `excluded_members` so new emergent classes can contrastively isolate their slots.
    pub fn saved_frames_excluding(
        &self,
        excluded_members: &[ConceptId],
        limit: usize,
    ) -> Vec<ContrastFrameSample> {
        let mut out = Vec::with_capacity(limit.min(self.saved_frames.len()));
        for f in self.saved_frames.iter().rev() {
            if excluded_members.contains(&f.concept_id) {
                continue;
            }
            let Some(node) = self.concepts.get(&f.concept_id) else {
                continue;
            };
            if node.provisional || node.emergent_category.is_some() {
                continue;
            }
            if matches!(
                node.category,
                SemanticCategory::Location
                    | SemanticCategory::PhysicalObject
                    | SemanticCategory::Action
                    | SemanticCategory::Property
            ) {
                out.push((f.lang.clone(), node.category, f.features.clone()));
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    /// Drains matrix row indices whose embeddings changed since the last VRAM sync.
    pub fn take_dirty_embedding_rows(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.dirty_embedding_rows)
    }

    /// Returns the normalized embedding vector at dense matrix `row`.
    pub fn embedding_row(&self, row: usize) -> Option<&[f32]> {
        let start = row.checked_mul(self.dim)?;
        let end = start.checked_add(self.dim)?;
        self.embedding_data.get(start..end)
    }

    /// Updates a concept's normalized embedding in place and marks its row dirty for VRAM sync.
    pub fn set_concept_embedding(&mut self, cid: ConceptId, new_emb: Vec<f32>) -> bool {
        if self.dim == 0 || new_emb.len() != self.dim || l2_norm(&new_emb) <= 1e-4 {
            return false;
        }
        let Some(&row) = self.concept_to_row.get(&cid) else {
            return false;
        };
        let Some(start) = row.checked_mul(self.dim) else {
            return false;
        };
        let Some(end) = start.checked_add(self.dim) else {
            return false;
        };
        let norm = l2_normalize(&new_emb);
        let updated = if self.quantized_storage {
            let mut guard = self.quantized_slab.write();
            if let Some(dst) = guard.rows_i8.get_mut(start..end) {
                let scale = quantize_row_i8(&norm, dst);
                if let Some(s) = guard.scales.get_mut(row) {
                    *s = scale;
                }
                true
            } else {
                false
            }
        } else if let Some(dst) = self.embedding_data.get_mut(start..end) {
            dst.copy_from_slice(&norm);
            let mut guard = self.quantized_slab.write();
            if !guard.rows_i8.is_empty() {
                if let Some(qdst) = guard.rows_i8.get_mut(start..end) {
                    let scale = quantize_row_i8(&norm, qdst);
                    if let Some(s) = guard.scales.get_mut(row) {
                        *s = scale;
                    }
                }
            }
            true
        } else {
            false
        };
        if updated {
            if !self.dirty_embedding_rows.contains(&row) {
                self.dirty_embedding_rows.push(row);
            }
            self.change_tracker.dirty_concepts.insert(cid);
            true
        } else {
            false
        }
    }

    /// Induces a provisional, uncertain concept when syntax alone is ambiguous, linking it
    /// to its active utterance neighbors so it never appears as an isolated node.
    pub fn induce_provisional_concept(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        context_hint: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        self.last_observed_epoch = self.last_observed_epoch.max(epoch);
        let normalized = normalize_token(surface);
        if let Some(existing) = self.lexicon.get(&(lang.clone(), normalized.clone())) {
            if let Some(&(cid, _)) = existing.first() {
                self.touch_concept_sighting(cid, epoch);
                return Ok(cid);
            }
        }

        let surface_basis =
            deterministic_unit_vec(stable_hash(normalized.as_bytes()), self.dim);
        let norm_ctx = (context_hint.len() == self.dim && l2_norm(context_hint) > 1e-4)
            .then(|| l2_normalize(context_hint));
        let neighbor_vec = self.blend_neighbor_embeddings(active_neighbors);

        let mut parts: Vec<(&[f32], f32)> = vec![(&surface_basis, 0.40)];
        if let Some(ref nc) = norm_ctx {
            parts.push((nc.as_slice(), 0.30));
        }
        if let Some(ref nv) = neighbor_vec {
            parts.push((nv.as_slice(), 0.30));
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            SemanticCategory::Unknown,
            PartOfSpeech::Unknown,
            Some(format!("Provisional concept for '{normalized}'")),
            emb,
            None,
            epoch,
        )?;
        if let Some(node) = self.concepts.get_mut(&id) {
            node.provisional = true;
        }
        let noise_like = is_noise_like_surface(&normalized);
        self.quarantine.insert(
            id,
            QuarantineEntry {
                created_epoch: epoch,
                last_seen_epoch: epoch,
                sightings: 1,
                sleep_cycles_survived: 0,
                stability_score: if noise_like { 0.25 } else { 1.0 },
                is_noise_like: noise_like,
                corpus_origin: false,
                distinct_documents: 1,
                last_document_seq: self.document_seq,
            },
        );
        self.change_tracker.dirty_concepts.insert(id);
        self.change_tracker.dirty_quarantine.insert(id);
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.78);

        for &(neighbor, act) in active_neighbors {
            self.add_synapse(id, neighbor, Self::initial_induction_synapse_weight(act));
        }

        Ok(id)
    }

    /// Induces a distinct provisional sense (`ConceptId`) for an already-known `surface` when it
    /// appears in an orthogonal `512d` latent context, anchoring the embedding strictly in
    /// `context_vec`, `active_neighbors`, and (when non-Unknown) `category` — never mixing in
    /// `hash(surface)`, which would pull distinct senses of the same spelling artificially close.
    #[allow(clippy::too_many_arguments)]
    pub fn induce_polysemous_sense(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        pos: PartOfSpeech,
        category: SemanticCategory,
        context_vec: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        self.last_observed_epoch = self.last_observed_epoch.max(epoch);
        let normalized = normalize_token(surface);
        let neighbor_vec = self.blend_neighbor_embeddings(active_neighbors);
        let norm_ctx = (context_vec.len() == self.dim && l2_norm(context_vec) > 1e-4)
            .then(|| l2_normalize(context_vec));

        let mut parts: Vec<(&[f32], f32)> = Vec::new();
        if let Some(ref nc) = norm_ctx {
            parts.push((nc.as_slice(), 0.55));
        }
        if let Some(ref nv) = neighbor_vec {
            parts.push((nv.as_slice(), 0.35));
        }
        let cat_proto_storage;
        if category != SemanticCategory::Unknown {
            cat_proto_storage = self.category_prototype(category);
            parts.push((cat_proto_storage.as_slice(), 0.10));
        }
        if parts.is_empty() {
            if let Some(&(first_cid, _)) = self
                .lexicon
                .get(&(lang.clone(), normalized.clone()))
                .and_then(|h| h.first())
            {
                return Ok(self.canonical_id(first_cid));
            }
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            category,
            pos,
            Some(format!("Provisional sense for '{normalized}'")),
            emb,
            None,
            epoch,
        )?;
        if let Some(node) = self.concepts.get_mut(&id) {
            node.provisional = true;
        }
        self.quarantine.insert(
            id,
            QuarantineEntry {
                created_epoch: epoch,
                last_seen_epoch: epoch,
                sightings: 1,
                sleep_cycles_survived: 0,
                stability_score: 1.0,
                is_noise_like: false,
                corpus_origin: false,
                distinct_documents: 1,
                last_document_seq: self.document_seq,
            },
        );
        self.change_tracker.dirty_concepts.insert(id);
        self.change_tracker.dirty_quarantine.insert(id);
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.76);

        for &(neighbor, act) in active_neighbors {
            if act > 0.0 {
                self.add_synapse(id, neighbor, Self::initial_induction_synapse_weight(act));
            }
        }

        Ok(id)
    }

    /// Evaluates whether an already-known `surface` in `context_vec` with `active_neighbors`
    /// occupies an orthogonal latent region far from all existing lexical senses (`512d` distance),
    /// accumulating recurring context clusters before fissioning (or splitting immediately on clear
    /// `Verb`/`Noun` POS clash when `allow_immediate_pos_clash` is true).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_sense_fission(
        &mut self,
        surface: &str,
        lang: &LanguageTag,
        pos_hint: Option<PartOfSpeech>,
        cat_hint: SemanticCategory,
        context_vec: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
        allow_immediate_pos_clash: bool,
    ) -> Result<Option<ConceptId>, MemoryError> {
        self.evaluate_sense_fission_with_min_sightings(
            surface,
            lang,
            pos_hint,
            cat_hint,
            context_vec,
            active_neighbors,
            epoch,
            allow_immediate_pos_clash,
            2,
        )
    }

    /// Same as [`Self::evaluate_sense_fission`] with configurable minimum cluster sighting count
    /// (`>= 2`) so unattended corpus streams require stronger corroboration before splitting senses.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_sense_fission_with_min_sightings(
        &mut self,
        surface: &str,
        lang: &LanguageTag,
        pos_hint: Option<PartOfSpeech>,
        cat_hint: SemanticCategory,
        context_vec: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
        allow_immediate_pos_clash: bool,
        min_cluster_sightings: u32,
    ) -> Result<Option<ConceptId>, MemoryError> {
        let norm = normalize_token(surface);
        if norm.is_empty()
            || is_noise_like_surface(&norm)
            || is_non_inducible_function_word(&norm)
            || self.dim == 0
            || context_vec.len() != self.dim
            || l2_norm(context_vec) <= 1e-4
            || active_neighbors.len() < 2
        {
            return Ok(None);
        }
        let existing_count = self
            .lexicon
            .get(&(lang.clone(), norm.clone()))
            .map(|h| h.len())
            .unwrap_or(0);
        if existing_count == 0 || existing_count >= MAX_SENSES_PER_SURFACE {
            return Ok(None);
        }

        let norm_ctx = l2_normalize(context_vec);
        // Trusted interactive input keeps the original separation thresholds; unattended corpus
        // streams (min_cluster_sightings > 2) demand stricter latent separation & cluster cohesion.
        let strict = min_cluster_sightings > 2;
        let latent_ceiling = if strict { 0.10 } else { 0.14 };
        let cluster_match_cos = if strict { 0.42 } else { 0.25 };
        let candidates = self.resolve_lexeme_in_context(
            lang,
            &norm,
            pos_hint,
            &norm_ctx,
            active_neighbors,
        );
        let best_latent_sim = candidates
            .iter()
            .map(|&(_, _, lsim)| lsim)
            .fold(f32::NEG_INFINITY, f32::max);
        let any_direct_synapse = candidates.iter().any(|&(cid, _, _)| {
            active_neighbors
                .iter()
                .any(|&(nid, _)| self.canonical_id(nid) != cid && self.synapse_weight(cid, nid) >= 0.20)
        });

        let pos_clash = allow_immediate_pos_clash
            && pos_hint.is_some_and(|h| {
                matches!(h, PartOfSpeech::Verb | PartOfSpeech::Noun)
                    && candidates
                        .iter()
                        .all(|&(cid, _, _)| self.pos_match_bonus(cid, h) <= 0.0)
            });

        if pos_clash && best_latent_sim < 0.25 {
            let new_cid = self.induce_polysemous_sense(
                &norm,
                lang.clone(),
                pos_hint.unwrap_or(PartOfSpeech::Unknown),
                cat_hint,
                &norm_ctx,
                active_neighbors,
                epoch,
            )?;
            return Ok(Some(new_cid));
        }

        if best_latent_sim >= latent_ceiling || any_direct_synapse {
            return Ok(None);
        }

        let key = (lang.clone(), norm.clone());
        let mut split_vec: Option<(Vec<f32>, PartOfSpeech)> = None;
        let required_sightings = min_cluster_sightings.max(2);
        if let Some(clusters) = self.pending_sense_clusters.get_mut(&key) {
            if let Some(pos_idx) = clusters
                .iter()
                .position(|(c_vec, _, _, _)| cosine_similarity(c_vec, &norm_ctx) >= cluster_match_cos)
            {
                let (ref mut c_vec, c_pos, ref mut count, ref mut last_ep) = clusters[pos_idx];
                let merged = blend_unit_vecs(
                    &[(c_vec.as_slice(), 0.5), (norm_ctx.as_slice(), 0.5)],
                    self.dim,
                );
                *c_vec = merged.clone();
                *count = count.saturating_add(1);
                *last_ep = epoch;
                let eff_pos = pos_hint.unwrap_or(c_pos);
                if *count >= required_sightings {
                    clusters.remove(pos_idx);
                    split_vec = Some((merged, eff_pos));
                }
            } else if clusters.len() < 4 {
                clusters.push((
                    norm_ctx,
                    pos_hint.unwrap_or(PartOfSpeech::Unknown),
                    1,
                    epoch,
                ));
            }
        } else {
            if self.pending_sense_clusters.len() >= 512 {
                if let Some(oldest_key) = self
                    .pending_sense_clusters
                    .iter()
                    .min_by_key(|(_, cs)| cs.iter().map(|c| c.3).max().unwrap_or(0))
                    .map(|(k, _)| k.clone())
                {
                    self.pending_sense_clusters.remove(&oldest_key);
                }
            }
            self.pending_sense_clusters.insert(
                key.clone(),
                vec![(
                    norm_ctx,
                    pos_hint.unwrap_or(PartOfSpeech::Unknown),
                    1,
                    epoch,
                )],
            );
        }
        if self
            .pending_sense_clusters
            .get(&key)
            .is_some_and(Vec::is_empty)
        {
            self.pending_sense_clusters.remove(&key);
        }

        if let Some((merged_vec, split_pos)) = split_vec {
            let new_cid = self.induce_polysemous_sense(
                &norm,
                lang.clone(),
                split_pos,
                cat_hint,
                &merged_vec,
                active_neighbors,
                epoch,
            )?;
            return Ok(Some(new_cid));
        }
        Ok(None)
    }

    /// Induces a new concept already assigned to an emergent category materialized during sleep.
    #[allow(clippy::too_many_arguments)]
    pub fn induce_emergent_concept(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        category_id: CategoryId,
        context_hint: &[f32],
        active_neighbors: &[(ConceptId, f32)],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        let normalized = normalize_token(surface);
        if let Some(existing) = self.lexicon.get(&(lang.clone(), normalized.clone())) {
            if let Some(&(cid, _)) = existing.first() {
                return Ok(cid);
            }
        }
        let Some((ec_name, ec_anchor, ec_proto)) = self
            .emergent_category(category_id)
            .map(|ec| (ec.name.clone(), ec.anchor_concept, ec.prototype.clone()))
        else {
            return self.induce_provisional_concept(
                surface,
                lang,
                context_hint,
                active_neighbors,
                epoch,
            );
        };

        let surface_basis =
            deterministic_unit_vec(stable_hash(normalized.as_bytes()), self.dim);
        let norm_ctx = (context_hint.len() == self.dim && l2_norm(context_hint) > 1e-4)
            .then(|| l2_normalize(context_hint));
        let mut parts: Vec<(&[f32], f32)> = vec![(&ec_proto, 0.55), (&surface_basis, 0.30)];
        if let Some(ref nc) = norm_ctx {
            parts.push((nc.as_slice(), 0.20));
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            SemanticCategory::Unknown,
            PartOfSpeech::Unknown,
            Some(format!("Induced Emergent({ec_name}) concept for '{normalized}'")),
            emb,
            None,
            epoch,
        )?;
        if let Some(node) = self.concepts.get_mut(&id) {
            node.provisional = false;
            node.emergent_category = Some(category_id);
        }
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.85);

        for &(neighbor, act) in active_neighbors {
            self.add_synapse(id, neighbor, Self::initial_induction_synapse_weight(act));
        }
        self.add_synapse(id, ec_anchor, self.synapse_weight(id, ec_anchor).max(0.72));
        self.relations.push(ConceptRelation {
            subject: id,
            relation: SemanticRelationKind::Hypernym,
            target: ec_anchor,
            weight: 0.85,
            origin_epoch: epoch,
            source: RelationSource::HumanDirect,
            evidence_count: 1,
            contradictions: 0,
            last_seen_epoch: epoch,
            stability: 1.0,
            premises: Vec::new(),
        });
        let pushed_idx = self.relations.len().saturating_sub(1);
        self.index_pushed_relation(pushed_idx);
        if let Some(ec) = self.emergent_categories.iter_mut().find(|c| c.id == category_id) {
            if !ec.members.contains(&id) {
                ec.members.push(id);
            }
        }

        Ok(id)
    }

    /// Creates a nominal anchor concept (e.g. `"direction"`) when introduced as the target of a
    /// natural-language definition before any lexical entry existed for it.
    pub fn induce_anchor_noun(
        &mut self,
        surface: &str,
        lang: LanguageTag,
        context_hint: &[f32],
        epoch: u64,
    ) -> Result<ConceptId, MemoryError> {
        let normalized = normalize_token(surface);
        if let Some(existing) = self.lexicon.get(&(lang.clone(), normalized.clone())) {
            if let Some(&(cid, _)) = existing.first() {
                return Ok(cid);
            }
        }
        let surface_basis =
            deterministic_unit_vec(stable_hash(normalized.as_bytes()), self.dim);
        let norm_ctx = (context_hint.len() == self.dim && l2_norm(context_hint) > 1e-4)
            .then(|| l2_normalize(context_hint));
        let mut parts: Vec<(&[f32], f32)> = vec![(&surface_basis, 0.65)];
        if let Some(ref nc) = norm_ctx {
            parts.push((nc.as_slice(), 0.35));
        }
        let emb = blend_unit_vecs(&parts, self.dim);

        let id = self.insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            Some(format!("Nominal anchor concept for '{normalized}'")),
            emb,
            None,
            epoch,
        )?;
        self.bind_lexeme_hebbian(&normalized, lang, id, 0.90);
        Ok(id)
    }

    pub fn is_grounded_lexicon_concept(&self, cid: ConceptId) -> bool {
        self.concepts
            .get(&cid)
            .is_some_and(|n| !n.provisional && !n.nameless && n.synset_key.is_some())
    }

    /// Returns `true` when `target` is a vague generic noun that should not be attached to a
    /// grounded concept via unattended corpus `Hypernym` / `HasProperty` extraction.
    pub fn is_generic_corpus_target(
        &self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
    ) -> bool {
        let subj = self.canonical_id(subject);
        let tgt = self.canonical_id(target);
        if !matches!(
            relation,
            SemanticRelationKind::Hypernym | SemanticRelationKind::HasProperty
        ) || !self.is_grounded_lexicon_concept(subj)
        {
            return false;
        }
        let en_lbl = normalize_token(&self.label_for(tgt, &LanguageTag::en()));
        let pt_lbl = normalize_token(&self.label_for(tgt, &LanguageTag::pt()));
        GENERIC_CORPUS_RELATION_TARGETS
            .iter()
            .any(|&g| en_lbl == g || pt_lbl == g)
    }

    /// Returns `true` if `word` (trimmed, lowercased) is a vague generic noun blocked from
    /// unattended corpus `Hypernym` / `HasProperty` extraction onto grounded concepts.
    pub fn is_generic_corpus_surface(&self, subject: ConceptId, relation: SemanticRelationKind, word: &str) -> bool {
        let subj = self.canonical_id(subject);
        if !matches!(
            relation,
            SemanticRelationKind::Hypernym | SemanticRelationKind::HasProperty
        ) || !self.is_grounded_lexicon_concept(subj)
        {
            return false;
        }
        let norm = normalize_token(word);
        GENERIC_CORPUS_RELATION_TARGETS.contains(&norm.as_str())
    }

    /// Learns a typed relation with explicit provenance (`Dictionary`, `HumanDirect`, or `Corpus`),
    /// staging uncorroborated `Corpus` extractions until corroborated by multiple sightings.
    pub fn learn_relation_with_source_status(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        pull_alpha: f32,
        epoch: u64,
        source: RelationSource,
    ) -> RelationLearnStatus {
        if matches!(
            source,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
        ) {
            return RelationLearnStatus::Rejected;
        }
        let subject = self.canonical_id(subject);
        let target = self.canonical_id(target);
        if subject == target
            || !self.concepts.contains_key(&subject)
            || !self.concepts.contains_key(&target)
        {
            return RelationLearnStatus::Rejected;
        }
        if source == RelationSource::Corpus && self.is_generic_corpus_target(subject, relation, target)
        {
            return RelationLearnStatus::Rejected;
        }

        let existing_pos = self.relations.iter().position(|r| {
            self.canonical_id(r.subject) == subject
                && r.relation == relation
                && self.canonical_id(r.target) == target
        });
        let confirmed = if let Some(existing) = existing_pos.and_then(|idx| self.relations.get_mut(idx)) {
            if existing.source == RelationSource::ThoughtHypothesis {
                if existing.contradictions > 0 && source == RelationSource::Corpus {
                    // Noisy corpus text must not erase an explicit refutation tombstone.
                    return RelationLearnStatus::Rejected;
                }
                if existing.is_confirmed() && source == RelationSource::Corpus {
                    // Keep TMS premise provenance intact until a second real sighting or stronger source.
                    existing.last_seen_epoch = existing.last_seen_epoch.max(epoch);
                    self.change_tracker.relations_override_needed = true;
                    return RelationLearnStatus::Staged;
                }
                // Live pending thought (or HumanDirect/Dictionary overriding a tombstone/deduction):
                // reset so a single Corpus sighting becomes a 1-sighting staged candidate.
                existing.evidence_count = 0;
                existing.contradictions = 0;
                existing.weight = 0.0;
                existing.premises.clear();
            }
            let prev_seen = existing.last_seen_epoch.max(existing.origin_epoch);
            if epoch >= prev_seen.saturating_add(2) {
                let gap = (epoch - prev_seen) as f32;
                let cur_stab = existing.stability.max(1.0);
                let delta = 0.45 * (1.0 + (gap / 4.0).ln_1p()) / (1.0 + 0.15 * cur_stab);
                existing.stability = (cur_stab + delta).min(25.0);
            }
            existing.evidence_count = existing.evidence_count.saturating_add(1);
            existing.last_seen_epoch = existing.last_seen_epoch.max(epoch);
            existing.origin_epoch = epoch;
            if source.trust_rank() > existing.source.trust_rank() {
                existing.source = source;
            }
            existing.weight = match existing.source {
                RelationSource::Dictionary | RelationSource::HumanDirect => {
                    existing.weight.max(0.85)
                }
                RelationSource::Corpus => {
                    if existing.evidence_count >= 3 {
                        existing.weight.max(0.82)
                    } else if existing.evidence_count >= 2 {
                        existing.weight.max(0.68)
                    } else {
                        existing.weight.max(0.42)
                    }
                }
                RelationSource::InnerVoice | RelationSource::ThoughtHypothesis => 0.0,
            };
            let ok = existing.is_confirmed();
            self.change_tracker.relations_override_needed = true;
            ok
        } else {
            let init_weight = if source == RelationSource::Corpus {
                0.42
            } else {
                0.85
            };
            let rel = ConceptRelation {
                subject,
                relation,
                target,
                weight: init_weight,
                origin_epoch: epoch,
                source,
                evidence_count: 1,
                contradictions: 0,
                last_seen_epoch: epoch,
                stability: 1.0,
                premises: Vec::new(),
            };
            let ok = rel.is_confirmed();
            self.relations.push(rel);
            let pushed_idx = self.relations.len().saturating_sub(1);
            self.index_pushed_relation(pushed_idx);
            ok
        };

        if !confirmed {
            return RelationLearnStatus::Staged;
        }

        self.quarantine.remove(&subject);
        self.change_tracker.dirty_concepts.insert(subject);

        let syn_w = self.synapse_weight(subject, target).max(0.72);
        self.add_synapse(subject, target, syn_w);

        let is_grounded = self.is_grounded_lexicon_concept(subject);
        let eff_alpha = if is_grounded {
            if relation == SemanticRelationKind::Hypernym {
                Some((pull_alpha * 0.08).clamp(0.01, 0.04))
            } else {
                None
            }
        } else {
            Some(pull_alpha.clamp(0.15, 0.75))
        };
        if let Some(alpha) = eff_alpha {
            if let (Some(subj_emb), Some(tgt_emb)) = (
                self.concept_embedding(subject).map(ToOwned::to_owned),
                self.concept_embedding(target).map(ToOwned::to_owned),
            ) {
                if l2_norm(&tgt_emb) > 1e-4 {
                    let blended =
                        blend_unit_vecs(&[(&subj_emb, 1.0 - alpha), (&tgt_emb, alpha)], self.dim);
                    self.set_concept_embedding(subject, blended);
                }
            }
        }

        let owning_ec = if relation == SemanticRelationKind::Hypernym {
            self.emergent_categories
                .iter()
                .position(|ec| ec.anchor_concept == target)
        } else {
            None
        };
        let target_label = self.label_for(target, &LanguageTag::en());
        let target_cat_pos = self
            .concepts
            .get(&target)
            .map(|c| (c.category, c.canonical_pos));

        // AGM belief revision (`R-049`): when trusted HumanDirect teaching defines `subject is a target`,
        // gently weaken competing low-entrenchment Corpus hypernyms on `subject`.
        if relation == SemanticRelationKind::Hypernym && source == RelationSource::HumanDirect {
            let merged_into = &self.merged_into;
            let resolve_canon = |mut id: ConceptId| -> ConceptId {
                for _ in 0..8 {
                    match merged_into.get(&id) {
                        Some(&next) if next != id => id = next,
                        _ => break,
                    }
                }
                id
            };
            let mut weakened = false;
            for r in &mut self.relations {
                if resolve_canon(r.subject) == subject
                    && r.relation == SemanticRelationKind::Hypernym
                    && resolve_canon(r.target) != target
                    && r.source == RelationSource::Corpus
                    && r.evidence_count <= 2
                {
                    r.weight *= 0.55;
                    weakened = true;
                }
            }
            if weakened {
                self.retract_unsupported_thoughts();
                self.change_tracker.relations_override_needed = true;
            }
        }

        let mut revised_provisional = false;
        if let Some(node) = self.concepts.get_mut(&subject) {
            let is_induced_def = node
                .definition
                .as_deref()
                .map(|d| d.starts_with("Induced "))
                .unwrap_or(false);
            revised_provisional = node.provisional || is_induced_def;

            // Reconsolidate non-foundational runtime-induced concept's category/POS on trusted
            // Hypernym teaching (`"eduardo is a person"` revises `Action/Verb -> LivingBeing/Noun`).
            if relation == SemanticRelationKind::Hypernym
                && !is_grounded
                && matches!(
                    source,
                    RelationSource::HumanDirect | RelationSource::Dictionary
                )
            {
                if let Some((t_cat, t_pos)) = target_cat_pos {
                    if t_cat != SemanticCategory::Unknown && node.category != t_cat {
                        node.category = t_cat;
                        node.canonical_pos = if matches!(
                            t_pos,
                            PartOfSpeech::Noun
                                | PartOfSpeech::ProperNoun
                                | PartOfSpeech::Verb
                                | PartOfSpeech::MotionVerb
                                | PartOfSpeech::Adjective
                        ) {
                            t_pos
                        } else {
                            PartOfSpeech::Noun
                        };
                        node.provisional = false;
                        node.stability = node.stability.max(1.2);
                        node.last_exercised_epoch = epoch;
                        revised_provisional = true;
                    }
                }
            }

            let is_placeholder = node.provisional
                || node
                    .definition
                    .as_deref()
                    .map(|d| {
                        d.starts_with("Provisional ")
                            || d.starts_with("Induced ")
                            || d.starts_with("English ")
                    })
                    .unwrap_or(true);
            let rel_clause = format!("{} {}", relation.label_en(), target_label);
            if !is_grounded || is_placeholder {
                if is_placeholder
                    && (relation == SemanticRelationKind::Hypernym
                        || node
                            .definition
                            .as_deref()
                            .is_none_or(|d| d.starts_with("Induced ")))
                {
                    node.definition = Some(rel_clause);
                } else if let Some(ref mut def) = node.definition {
                    if !def.contains(&rel_clause) {
                        def.push_str("; ");
                        def.push_str(&rel_clause);
                    }
                } else {
                    node.definition = Some(rel_clause);
                }
            }

            if let Some(ec_pos) = owning_ec {
                let ec_id = self.emergent_categories[ec_pos].id;
                node.emergent_category = Some(ec_id);
                node.provisional = false;
                if !self.emergent_categories[ec_pos].members.contains(&subject) {
                    self.emergent_categories[ec_pos].members.push(subject);
                    self.change_tracker.emergent_dirty = true;
                }
            }
        }

        RelationLearnStatus::Confirmed {
            revised_provisional,
        }
    }

    /// Learns a typed relation with explicit provenance, returning `true` when confirmed and
    /// revising a provisional or generically induced concept.
    pub fn learn_relation_with_source(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        pull_alpha: f32,
        epoch: u64,
        source: RelationSource,
    ) -> bool {
        matches!(
            self.learn_relation_with_source_status(
                subject, relation, target, pull_alpha, epoch, source
            ),
            RelationLearnStatus::Confirmed {
                revised_provisional: true
            }
        )
    }

    /// Learns a typed definitional relation (`subject --relation--> target`), strengthens
    /// their Hebbian synapse, pulls `subject`'s conceptual vector toward `target`, and
    /// clears provisional status immediately if `target` already anchors an emergent category.
    /// Returns `true` when a provisional or generically induced concept was revised.
    pub fn learn_definitional_relation(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        pull_alpha: f32,
        epoch: u64,
    ) -> bool {
        self.learn_relation_with_source(
            subject,
            relation,
            target,
            pull_alpha,
            epoch,
            RelationSource::HumanDirect,
        )
    }

    /// Contradicts and demotes or removes matching relation(s) `(subject, relation?, target)`,
    /// gently weakening the corresponding synapse and cleaning any appended definition clause.
    /// Defaults to [`RelationSource::HumanDirect`]; returns `true` when at least one relation was updated or removed.
    pub fn contradict_relation(
        &mut self,
        subject: ConceptId,
        relation: Option<SemanticRelationKind>,
        target: ConceptId,
        epoch: u64,
    ) -> bool {
        self.contradict_relation_with_source(
            subject,
            relation,
            target,
            epoch,
            RelationSource::HumanDirect,
        )
    }

    /// Entrenchment-aware AGM contraction (`R-049`): low-entrenchment beliefs (fake news / weak
    /// corpus claims) contract cleanly on trusted contradiction, while foundational `Dictionary`
    /// or heavily exercised beliefs resist single noisy `Corpus` contradictions.
    pub fn contradict_relation_with_source(
        &mut self,
        subject: ConceptId,
        relation: Option<SemanticRelationKind>,
        target: ConceptId,
        epoch: u64,
        source: RelationSource,
    ) -> bool {
        if matches!(
            source,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
        ) {
            return false;
        }
        let subj = self.canonical_id(subject);
        let tgt = self.canonical_id(target);
        if subj == tgt {
            return false;
        }
        let merged_into = &self.merged_into;
        let resolve_canon = |mut id: ConceptId| -> ConceptId {
            for _ in 0..8 {
                match merged_into.get(&id) {
                    Some(&next) if next != id => id = next,
                    _ => break,
                }
            }
            id
        };
        let mut matched_kinds: Vec<SemanticRelationKind> = Vec::new();
        let mut any_substantive_retraction = false;
        for r in &mut self.relations {
            if resolve_canon(r.subject) == subj
                && resolve_canon(r.target) == tgt
                && relation.is_none_or(|k| r.relation == k)
            {
                let lower_trust_corpus_attack = source == RelationSource::Corpus
                    && matches!(
                        r.source,
                        RelationSource::Dictionary | RelationSource::HumanDirect
                    );
                let entrenched =
                    r.source == RelationSource::Dictionary || r.epistemic_entrenchment() >= 4.0;
                if lower_trust_corpus_attack {
                    // Protect trusted Dictionary/HumanDirect facts from repeated noisy Corpus
                    // contradictions: do NOT increment `contradictions` (which would otherwise
                    // flip `Dictionary::is_confirmed()` or drop `HumanDirect`) and floor weight.
                    let floor = if r.source == RelationSource::Dictionary {
                        0.78
                    } else {
                        0.68
                    };
                    r.weight = (r.weight * 0.96).max(floor);
                } else {
                    r.contradictions = r.contradictions.saturating_add(1);
                    if r.source == RelationSource::ThoughtHypothesis {
                        // Tombstone: keeps later thinking from deriving the refuted claim again.
                        r.weight = 0.0;
                        any_substantive_retraction = true;
                    } else if source == RelationSource::Corpus && entrenched {
                        // Protect well-exercised Corpus knowledge from single-shot noisy contradiction.
                        r.weight = (r.weight * 0.85).max(0.58);
                    } else {
                        r.weight *= 0.25;
                        any_substantive_retraction = true;
                    }
                    r.last_seen_epoch = epoch;
                }
                if !matched_kinds.contains(&r.relation) {
                    matched_kinds.push(r.relation);
                }
            }
        }
        if matched_kinds.is_empty() {
            return false;
        }

        let mut i = self.relations.len();
        let mut removed = false;
        while i > 0 {
            i -= 1;
            let drop_it = self.relations.get(i).is_some_and(|r| {
                let lower_trust_corpus_attack = source == RelationSource::Corpus
                    && matches!(
                        r.source,
                        RelationSource::Dictionary | RelationSource::HumanDirect
                    );
                let entrenched =
                    r.source == RelationSource::Dictionary || r.epistemic_entrenchment() >= 4.0;
                self.canonical_id(r.subject) == subj
                    && self.canonical_id(r.target) == tgt
                    && relation.is_none_or(|k| r.relation == k)
                    && !matches!(
                        r.source,
                        RelationSource::Dictionary | RelationSource::ThoughtHypothesis
                    )
                    && !lower_trust_corpus_attack
                    && !(source == RelationSource::Corpus && entrenched)
                    && (r.weight < 0.20 || r.contradictions >= r.evidence_count)
            });
            if drop_it {
                self.relations.remove(i);
                removed = true;
            }
        }
        if removed {
            self.rebuild_relations_index();
        }
        let tombstone_count = self
            .relations
            .iter()
            .filter(|r| r.is_refuted_thought())
            .count();
        if tombstone_count > MAX_THOUGHT_TOMBSTONES {
            let mut to_evict = tombstone_count - MAX_THOUGHT_TOMBSTONES;
            let mut tombstones: Vec<(u64, usize)> = self
                .relations
                .iter()
                .enumerate()
                .filter(|(_, r)| r.is_refuted_thought())
                .map(|(i, r)| (r.last_seen_epoch, i))
                .collect();
            tombstones.sort_unstable();
            let mut drop_indices: Vec<usize> = tombstones
                .into_iter()
                .take(to_evict)
                .map(|(_, i)| i)
                .collect();
            drop_indices.sort_unstable_by(|a, b| b.cmp(a));
            for idx in drop_indices {
                self.relations.remove(idx);
                to_evict = to_evict.saturating_sub(1);
            }
            let _ = to_evict;
            self.rebuild_relations_index();
        }
        let _ = self.retract_unsupported_thoughts();
        if any_substantive_retraction || removed {
            self.change_tracker.relations_override_needed = true;
            self.change_tracker.dirty_concepts.insert(subj);

            let cur_syn = self.synapse_weight(subj, tgt);
            if cur_syn > 0.0 {
                let reduced = cur_syn * 0.35;
                if reduced < 0.08 {
                    self.remove_synapse_pair(subj, tgt);
                } else {
                    self.add_synapse(subj, tgt, reduced);
                }
            }

            let target_label = self.label_for(tgt, &LanguageTag::en());
            if let Some(node) = self.concepts.get_mut(&subj) {
                if let Some(ref def) = node.definition {
                    let kept: Vec<String> = def
                        .split(';')
                        .map(str::trim)
                        .filter(|seg| {
                            !seg.is_empty()
                                && !matched_kinds.iter().any(|kind| {
                                    let pat = format!("{} {}", kind.label_en(), target_label);
                                    seg.eq_ignore_ascii_case(&pat)
                                })
                        })
                        .map(ToOwned::to_owned)
                        .collect();
                    if kept.is_empty() && !def.is_empty() {
                        node.definition = None;
                    } else {
                        node.definition = Some(kept.join("; "));
                    }
                }
            }
        }

        true
    }

    /// Live pending thoughts awaiting verification (`M114`), hidden from every other reader.
    /// Excludes refuted tombstones so dead claims never consume the `MAX_THOUGHT_HYPOTHESES` cap.
    pub fn thought_hypotheses(&self) -> impl Iterator<Item = &ConceptRelation> {
        self.relations.iter().filter(|r| r.is_pending_thought())
    }

    fn relation_position(&self, (s, relation, t): RelationTriple) -> Option<usize> {
        let (s, t) = (self.canonical_id(s), self.canonical_id(t));
        self.relations_by_subject
            .get(&s)?
            .iter()
            .copied()
            .find(|&i| {
                self.relations
                    .get(i)
                    .is_some_and(|r| r.relation == relation && self.canonical_id(r.target) == t)
            })
    }

    /// `true` when `triple` is confirmed by real evidence, i.e. may serve as a thought's premise.
    fn is_witnessed(&self, triple: RelationTriple) -> bool {
        self.relation_position(triple)
            .and_then(|i| self.relations.get(i))
            .is_some_and(|r| r.is_confirmed() && r.source != RelationSource::ThoughtHypothesis)
    }

    /// Stages a relation derived in silent thought (`M114`), returning `true` when it is new.
    ///
    /// Every premise must rest on real evidence, so thoughts never build on thoughts (`R-075`).
    /// An existing edge, including a refuted thought, is left untouched: rethinking is not evidence.
    pub fn stage_thought_hypothesis(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        premises: &[RelationTriple],
        epoch: u64,
    ) -> bool {
        let (subject, target) = (self.canonical_id(subject), self.canonical_id(target));
        if subject == target
            || premises.is_empty()
            || !premises.iter().all(|&p| self.is_witnessed(p))
            || self.relation_position((subject, relation, target)).is_some()
            || self.thought_hypotheses().count() >= MAX_THOUGHT_HYPOTHESES
        {
            return false;
        }
        self.relations.push(ConceptRelation {
            subject,
            relation,
            target,
            weight: 0.15,
            origin_epoch: epoch,
            source: RelationSource::ThoughtHypothesis,
            evidence_count: 1,
            contradictions: 0,
            last_seen_epoch: epoch,
            stability: 1.0,
            premises: premises.to_vec(),
        });
        self.index_pushed_relation(self.relations.len() - 1);
        true
    }

    /// Graduates a staged thought after `oracle` verified it (`M114`). It keeps its thought
    /// provenance and moves no embedding or synapse, so retracting it later leaves no trace.
    pub fn confirm_thought_hypothesis(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        oracle: ThoughtOracle,
        epoch: u64,
    ) -> bool {
        let Some(idx) = self.relation_position((subject, relation, target)) else {
            return false;
        };
        let already_saved = idx < self.change_tracker.relations_cursor;
        let Some(r) = self.relations.get_mut(idx) else {
            return false;
        };
        if r.source != RelationSource::ThoughtHypothesis || r.contradictions > 0 {
            return false;
        }
        r.evidence_count = 2;
        r.weight = 0.68;
        r.last_seen_epoch = epoch;
        if oracle == ThoughtOracle::External {
            r.premises.clear();
        }
        self.change_tracker.relations_override_needed |= already_saved;
        true
    }

    /// Drops every thought (including refuted tombstones) with a premise that real evidence no
    /// longer supports, iterating to a fixed point (`<= 8` passes) for multi-hop TMS cascades.
    fn retract_unsupported_thoughts(&mut self) -> usize {
        let mut total_retracted = 0usize;
        for _ in 0..8 {
            let supported = |r: &ConceptRelation| {
                r.source != RelationSource::ThoughtHypothesis
                    || r.premises.is_empty()
                    || r.premises.iter().all(|&p| self.is_witnessed(p))
            };
            let keep: Vec<bool> = self.relations.iter().map(supported).collect();
            let dropped = keep.iter().filter(|&&k| !k).count();
            if dropped == 0 {
                break;
            }
            let mut keep = keep.into_iter();
            self.relations.retain(|_| keep.next().unwrap_or(true));
            self.rebuild_relations_index();
            self.change_tracker.relations_override_needed = true;
            total_retracted = total_retracted.saturating_add(dropped);
        }
        total_retracted
    }

    /// Atomically supersedes competing confirmed relations `(subject, relation, old_target)`
    /// regardless of prior `evidence_count`, enforces source-trust protection, cascades Doyle TMS
    /// retraction of dependent `ThoughtHypothesis` deductions, and learns the replacement (`M132`).
    /// Atomically retracts ALL entries matching `(subject, relation, rejected_target)` regardless
    /// of sighting/evidence count (fixing multi-sighting survival on explicit human correction),
    /// unless protected by higher trust or `RelationSource::Dictionary`, then cascades Doyle TMS
    /// retraction across unsupported `ThoughtHypothesis` edges.
    pub fn retract_relation_target_with_source(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        rejected_target: ConceptId,
        _epoch: u64,
        source: RelationSource,
    ) -> bool {
        if matches!(
            source,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
        ) {
            return false;
        }
        let subj = self.canonical_id(subject);
        let rej_tgt = self.canonical_id(rejected_target);
        if subj == rej_tgt {
            return false;
        }
        let merged_into = &self.merged_into;
        let resolve_canon = |mut id: ConceptId| -> ConceptId {
            for _ in 0..8 {
                match merged_into.get(&id) {
                    Some(&next) if next != id => id = next,
                    _ => break,
                }
            }
            id
        };

        let mut drop_indices: Vec<usize> = Vec::new();
        for (idx, r) in self.relations.iter().enumerate() {
            if resolve_canon(r.subject) != subj
                || r.relation != relation
                || resolve_canon(r.target) != rej_tgt
                || r.source == RelationSource::ThoughtHypothesis
            {
                continue;
            }
            let is_protected = (r.source == RelationSource::Dictionary
                && source != RelationSource::Dictionary)
                || source.trust_rank() < r.source.trust_rank();
            if !is_protected {
                drop_indices.push(idx);
            }
        }
        if drop_indices.is_empty() {
            return false;
        }
        drop_indices.sort_unstable_by(|a, b| b.cmp(a));
        for idx in drop_indices {
            self.relations.remove(idx);
        }
        self.rebuild_relations_index();
        self.change_tracker.relations_override_needed = true;
        self.change_tracker.dirty_concepts.insert(subj);

        let cur_syn = self.synapse_weight(subj, rej_tgt);
        if cur_syn > 0.0 {
            let reduced = cur_syn * 0.20;
            if reduced < 0.12 {
                self.remove_synapse_pair(subj, rej_tgt);
            } else {
                self.add_synapse(subj, rej_tgt, reduced);
            }
        }
        let old_label = self.label_for(rej_tgt, &LanguageTag::en());
        if let Some(node) = self.concepts.get_mut(&subj) {
            if let Some(ref def) = node.definition {
                let pat = format!("{} {}", relation.label_en(), old_label);
                let kept: Vec<String> = def
                    .split(';')
                    .map(str::trim)
                    .filter(|seg| !seg.is_empty() && !seg.eq_ignore_ascii_case(&pat))
                    .map(ToOwned::to_owned)
                    .collect();
                node.definition = if kept.is_empty() && !def.is_empty() {
                    None
                } else {
                    Some(kept.join("; "))
                };
            }
        }
        let _ = self.retract_unsupported_thoughts();
        true
    }

    pub fn supersede_relation_with_source(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        new_target: ConceptId,
        pull_alpha: f32,
        epoch: u64,
        source: RelationSource,
    ) -> SupersedeRelationReport {
        if matches!(
            source,
            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
        ) {
            return SupersedeRelationReport {
                learned_status: RelationLearnStatus::Rejected,
                retracted_targets: Vec::new(),
                cascaded_thought_retractions: 0,
                protected_targets: Vec::new(),
            };
        }
        let subj = self.canonical_id(subject);
        let new_tgt = self.canonical_id(new_target);
        if subj == new_tgt
            || !self.concepts.contains_key(&subj)
            || !self.concepts.contains_key(&new_tgt)
        {
            return SupersedeRelationReport {
                learned_status: RelationLearnStatus::Rejected,
                retracted_targets: Vec::new(),
                cascaded_thought_retractions: 0,
                protected_targets: Vec::new(),
            };
        }

        let merged_into = &self.merged_into;
        let resolve_canon = |mut id: ConceptId| -> ConceptId {
            for _ in 0..8 {
                match merged_into.get(&id) {
                    Some(&next) if next != id => id = next,
                    _ => break,
                }
            }
            id
        };

        let mut retracted_targets: Vec<ConceptId> = Vec::new();
        let mut protected_targets: Vec<ConceptId> = Vec::new();
        let mut drop_indices: Vec<usize> = Vec::new();

        for (idx, r) in self.relations.iter().enumerate() {
            if resolve_canon(r.subject) != subj || r.relation != relation {
                continue;
            }
            let old_tgt = resolve_canon(r.target);
            if old_tgt == new_tgt || !r.is_confirmed() || r.source == RelationSource::ThoughtHypothesis {
                continue;
            }
            let is_protected = (r.source == RelationSource::Dictionary
                && source != RelationSource::Dictionary)
                || source.trust_rank() < r.source.trust_rank();
            if is_protected {
                if !protected_targets.contains(&old_tgt) {
                    protected_targets.push(old_tgt);
                }
            } else {
                drop_indices.push(idx);
                if !retracted_targets.contains(&old_tgt) {
                    retracted_targets.push(old_tgt);
                }
            }
        }

        if source == RelationSource::Corpus && !protected_targets.is_empty() {
            return SupersedeRelationReport {
                learned_status: RelationLearnStatus::Rejected,
                retracted_targets: Vec::new(),
                cascaded_thought_retractions: 0,
                protected_targets,
            };
        }

        if !drop_indices.is_empty() {
            drop_indices.sort_unstable_by(|a, b| b.cmp(a));
            for idx in drop_indices {
                self.relations.remove(idx);
            }
            self.rebuild_relations_index();
            self.change_tracker.relations_override_needed = true;
            self.change_tracker.dirty_concepts.insert(subj);

            for &old_tgt in &retracted_targets {
                let cur_syn = self.synapse_weight(subj, old_tgt);
                if cur_syn > 0.0 {
                    let reduced = cur_syn * 0.20;
                    if reduced < 0.12 {
                        self.remove_synapse_pair(subj, old_tgt);
                    } else {
                        self.add_synapse(subj, old_tgt, reduced);
                    }
                }
                let old_label = self.label_for(old_tgt, &LanguageTag::en());
                if let Some(node) = self.concepts.get_mut(&subj) {
                    if let Some(ref def) = node.definition {
                        let pat = format!("{} {}", relation.label_en(), old_label);
                        let kept: Vec<String> = def
                            .split(';')
                            .map(str::trim)
                            .filter(|seg| !seg.is_empty() && !seg.eq_ignore_ascii_case(&pat))
                            .map(ToOwned::to_owned)
                            .collect();
                        node.definition = if kept.is_empty() && !def.is_empty() {
                            None
                        } else {
                            Some(kept.join("; "))
                        };
                    }
                }
            }
        }

        let cascaded_thought_retractions = self.retract_unsupported_thoughts();
        let learned_status = self.learn_relation_with_source_status(
            subj,
            relation,
            new_tgt,
            pull_alpha,
            epoch,
            source,
        );

        SupersedeRelationReport {
            learned_status,
            retracted_targets,
            cascaded_thought_retractions,
            protected_targets,
        }
    }

    /// Derives 2-hop and 3-hop transitive `ThoughtHypothesis` deductions (`Deduction` oracle)
    /// anchored to witnessed base triples so Doyle TMS automatically retracts them if any
    /// underlying premise is superseded or contradicted (`M132`, `R-281`, `R-309`).
    pub fn derive_transitive_hypotheses_for(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        epoch: u64,
    ) -> usize {
        if !matches!(
            relation,
            SemanticRelationKind::Hypernym
                | SemanticRelationKind::LocatedIn
                | SemanticRelationKind::PartOf
                | SemanticRelationKind::Causes
        ) {
            return 0;
        }
        let subj = self.canonical_id(subject);
        let witnessed_targets = |mem: &Self, s: ConceptId| -> Vec<ConceptId> {
            let mut out = Vec::new();
            let Some(indices) = mem.relations_by_subject.get(&s) else {
                return out;
            };
            for &idx in indices {
                if let Some(r) = mem.relations.get(idx) {
                    if r.relation == relation
                        && r.is_confirmed()
                        && r.source != RelationSource::ThoughtHypothesis
                    {
                        let t = mem.canonical_id(r.target);
                        if t != s && !out.contains(&t) {
                            out.push(t);
                        }
                    }
                }
            }
            out
        };

        let mut pending: Vec<(ConceptId, Vec<RelationTriple>)> = Vec::new();
        let hop1 = witnessed_targets(self, subj);
        for mid in hop1 {
            let p1 = (subj, relation, mid);
            let hop2 = witnessed_targets(self, mid);
            for end2 in hop2 {
                if end2 == subj {
                    continue;
                }
                let p2 = (mid, relation, end2);
                pending.push((end2, vec![p1, p2]));
                let hop3 = witnessed_targets(self, end2);
                for end3 in hop3 {
                    if end3 == subj || end3 == mid {
                        continue;
                    }
                    let p3 = (end2, relation, end3);
                    pending.push((end3, vec![p1, p2, p3]));
                }
            }
        }

        let mut derived = 0usize;
        for (target, premises) in pending {
            if self.stage_thought_hypothesis(subj, relation, target, &premises, epoch)
                && self.confirm_thought_hypothesis(
                    subj,
                    relation,
                    target,
                    ThoughtOracle::Deduction,
                    epoch,
                )
            {
                derived += 1;
            }
        }
        derived
    }

    /// Unsupervised `HippoRAG`-style Personalized-PageRank associative spreading across Hebbian
    /// synapses and confirmed typed relations (`M132`, `R-311`). Strictly skips quarantined or
    /// provisional concepts.
    pub fn spread_associative_concepts(
        &self,
        seed_concepts: &[(ConceptId, f32)],
        hops: usize,
        damping: f32,
        max_results: usize,
    ) -> Vec<(ConceptId, f32)> {
        if seed_concepts.is_empty() || hops == 0 || max_results == 0 {
            return Vec::new();
        }
        let d = damping.clamp(0.05, 0.95);
        let mut frontier: HashMap<ConceptId, f32> = HashMap::new();
        let mut scores: HashMap<ConceptId, f32> = HashMap::new();

        for &(raw_cid, raw_w) in seed_concepts {
            if !raw_w.is_finite() || raw_w <= 0.0 {
                continue;
            }
            let cid = self.canonical_id(raw_cid);
            if self.is_quarantined_or_provisional(cid) {
                continue;
            }
            *frontier.entry(cid).or_insert(0.0) += raw_w;
            *scores.entry(cid).or_insert(0.0) += raw_w;
        }

        for hop in 0..hops {
            let decay = d.powi((hop + 1) as i32);
            let mut next_frontier: HashMap<ConceptId, f32> = HashMap::new();
            for (&cid, &mass) in &frontier {
                if mass <= 1e-4 {
                    continue;
                }
                let mut nbrs: Vec<(ConceptId, f32)> = Vec::new();
                if let Some(&row) = self.concept_to_row.get(&cid) {
                    if let Some(adj) = self.synapses.get(row) {
                        for &(raw_n, w) in adj {
                            let n = self.canonical_id(raw_n);
                            if n != cid && w > 0.0 && !self.is_quarantined_or_provisional(n) {
                                nbrs.push((n, w));
                            }
                        }
                    }
                }
                for (_, raw_t, w) in self.relations_for(cid) {
                    let t = self.canonical_id(raw_t);
                    if t != cid && w > 0.0 && !self.is_quarantined_or_provisional(t) {
                        nbrs.push((t, w));
                    }
                }
                let w_sum: f32 = nbrs.iter().map(|&(_, w)| w).sum();
                if w_sum <= 1e-6 {
                    continue;
                }
                for (n, w) in nbrs {
                    let contrib = mass * (w / w_sum) * decay;
                    *next_frontier.entry(n).or_insert(0.0) += contrib;
                    *scores.entry(n).or_insert(0.0) += contrib;
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        let mut ranked: Vec<(ConceptId, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_results);
        ranked
    }

    fn remove_synapse_pair(&mut self, a: ConceptId, b: ConceptId) {
        if let Some(&row_a) = self.concept_to_row.get(&a) {
            if let Some(adj) = self.synapses.get_mut(row_a) {
                adj.retain(|&(cid, _)| cid != b);
            }
            self.mark_synapse_row_dirty(row_a);
        }
        if let Some(&row_b) = self.concept_to_row.get(&b) {
            if let Some(adj) = self.synapses.get_mut(row_b) {
                adj.retain(|&(cid, _)| cid != a);
            }
            self.mark_synapse_row_dirty(row_b);
        }
    }

    /// Decays and prunes uncorroborated corpus candidate relations, contradicted relations,
    /// and low-evidence outlier hypernyms during sleep consolidation.
    pub fn prune_relations_in_sleep(&mut self, effective_epoch: u64) -> usize {
        if self.relations.is_empty() {
            return 0;
        }
        let mut strong_hypernym_subjects: HashSet<ConceptId> = HashSet::new();
        for r in &self.relations {
            if r.relation == SemanticRelationKind::Hypernym
                && r.is_confirmed()
                && (r.source == RelationSource::Dictionary || r.evidence_count >= 3)
            {
                strong_hypernym_subjects.insert(self.canonical_id(r.subject));
            }
        }

        let before = self.relations.len();
        let mut modified = false;
        let mut retained = Vec::with_capacity(before);
        let merged_into = &self.merged_into;
        let resolve_canon = |mut id: ConceptId| -> ConceptId {
            for _ in 0..8 {
                match merged_into.get(&id) {
                    Some(&next) if next != id => id = next,
                    _ => break,
                }
            }
            id
        };
        for mut r in std::mem::take(&mut self.relations) {
            if r.source == RelationSource::ThoughtHypothesis {
                // Refuted thoughts stay as tombstones; untested ones are forgotten.
                let untested = r.contradictions == 0 && !r.is_confirmed();
                if untested
                    && effective_epoch.saturating_sub(r.origin_epoch) >= THOUGHT_HYPOTHESIS_TTL_EPOCHS
                {
                    modified = true;
                } else {
                    retained.push(r);
                }
                continue;
            }
            if r.source != RelationSource::Dictionary
                && r.contradictions > 0
                && r.contradictions >= r.evidence_count
            {
                modified = true;
                continue;
            }
            let age = effective_epoch.saturating_sub(r.last_seen_epoch.max(r.origin_epoch));
            let stab = r.stability.max(1.0);
            let eff_age_threshold = (48.0 * stab) as u64;
            let stab_decay = (0.85 + 0.10 * (1.0 - 1.0 / stab)).min(0.96);
            if r.source == RelationSource::Corpus && !r.is_confirmed() {
                if age >= eff_age_threshold {
                    r.weight *= stab_decay;
                    modified = true;
                }
                if r.weight < 0.20 {
                    modified = true;
                    continue;
                }
            } else if r.relation == SemanticRelationKind::Hypernym
                && r.source == RelationSource::Corpus
                && r.evidence_count == 1
                && age >= (24.0 * stab) as u64
                && strong_hypernym_subjects.contains(&resolve_canon(r.subject))
            {
                r.weight *= 0.70;
                modified = true;
                if r.weight < 0.20 {
                    continue;
                }
            }
            retained.push(r);
        }
        let pruned = before.saturating_sub(retained.len());
        self.relations = retained;
        if modified || pruned > 0 {
            self.rebuild_relations_index();
            self.change_tracker.relations_override_needed = true;
        }
        self.retract_unsupported_thoughts();
        pruned
    }

    /// Returns confirmed incoming semantic relations pointing to `id` (e.g. hyponyms targeting `id`).
    pub fn incoming_relations_for(&self, id: ConceptId) -> Vec<&ConceptRelation> {
        let canon = self.canonical_id(id);
        self.relations
            .iter()
            .filter(|r| r.is_confirmed() && self.canonical_id(r.target) == canon)
            .collect()
    }

    /// Walks up to `max_hops` outgoing `Hypernym` (and fallback relational) edges starting from `id`,
    /// avoiding cycles and returning canonical `(target_id, relation_kind)` pairs in hop order.
    pub fn hypernym_chain(&self, id: ConceptId, max_hops: usize) -> Vec<(ConceptId, SemanticRelationKind)> {
        if max_hops == 0 {
            return Vec::new();
        }
        let mut chain = Vec::new();
        let mut visited = vec![self.canonical_id(id)];
        let mut cursor = visited[0];
        for _ in 0..max_hops {
            let Some(indices) = self.relations_by_subject.get(&cursor) else {
                break;
            };
            let outgoing: Vec<(ConceptId, SemanticRelationKind, f32)> = indices
                .iter()
                .filter_map(|&idx| self.relations.get(idx))
                .filter(|r| r.is_confirmed())
                .filter_map(|r| {
                    let tgt = self.canonical_id(r.target);
                    (!visited.contains(&tgt)).then_some((tgt, r.relation, r.weight))
                })
                .collect();
            let next = outgoing
                .iter()
                .filter(|(_, rel, _)| *rel == SemanticRelationKind::Hypernym)
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .copied()
                .or_else(|| outgoing.iter().max_by(|a, b| a.2.total_cmp(&b.2)).copied());
            let Some((tgt, rel, _)) = next else {
                break;
            };
            visited.push(tgt);
            chain.push((tgt, rel));
            cursor = tgt;
        }
        chain
    }

    /// Returns all outgoing typed relations from `id` sorted by weight descending.
    pub fn typed_relations_for(&self, id: ConceptId) -> Vec<(SemanticRelationKind, ConceptId, f32)> {
        let mut out = self.relations_for(id);
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    /// Returns confirmed incoming typed relations pointing to `id` filtered by `kinds`, sorted by weight descending.
    pub fn incoming_typed_relations_for(
        &self,
        id: ConceptId,
        kinds: &[SemanticRelationKind],
    ) -> Vec<(ConceptId, SemanticRelationKind, f32)> {
        let canon = self.canonical_id(id);
        let mut out: Vec<(ConceptId, SemanticRelationKind, f32)> = self
            .relations
            .iter()
            .filter(|r| {
                r.is_confirmed()
                    && self.canonical_id(r.target) == canon
                    && kinds.contains(&r.relation)
            })
            .map(|r| (self.canonical_id(r.subject), r.relation, r.weight))
            .filter(|(s, _, _)| *s != canon)
            .collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }

    /// Walks up to `max_hops` confirmed outgoing relations matching any of `kinds` starting from `id`,
    /// avoiding cycles and returning canonical `(target_id, relation_kind)` pairs in hop order.
    pub fn relation_chain(
        &self,
        id: ConceptId,
        kinds: &[SemanticRelationKind],
        max_hops: usize,
    ) -> Vec<(ConceptId, SemanticRelationKind)> {
        if max_hops == 0 || kinds.is_empty() {
            return Vec::new();
        }
        let mut chain = Vec::new();
        let mut visited = vec![self.canonical_id(id)];
        let mut cursor = visited[0];
        for _ in 0..max_hops {
            let Some(indices) = self.relations_by_subject.get(&cursor) else {
                break;
            };
            let next = indices
                .iter()
                .filter_map(|&idx| self.relations.get(idx))
                .filter(|r| r.is_confirmed() && kinds.contains(&r.relation))
                .filter_map(|r| {
                    let tgt = self.canonical_id(r.target);
                    (!visited.contains(&tgt)).then_some((tgt, r.relation, r.weight))
                })
                .max_by(|a, b| a.2.total_cmp(&b.2));
            let Some((tgt, rel, _)) = next else {
                break;
            };
            visited.push(tgt);
            chain.push((tgt, rel));
            cursor = tgt;
        }
        chain
    }

    /// Returns up to `limit` strongest Hebbian neighbors of `id`, labeled in `lang`.
    pub fn top_neighbors(
        &self,
        id: ConceptId,
        lang: &LanguageTag,
        limit: usize,
    ) -> Vec<(ConceptId, String, f32)> {
        if limit == 0 {
            return Vec::new();
        }
        let Some(&row) = self.concept_to_row.get(&id) else {
            return Vec::new();
        };
        let Some(adj) = self.synapses.get(row) else {
            return Vec::new();
        };
        let mut sorted: Vec<(ConceptId, f32)> = adj.clone();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        sorted.truncate(limit);
        sorted
            .into_iter()
            .map(|(cid, w)| (cid, self.label_for(cid, lang), w))
            .collect()
    }

    /// Binds `target_word` in `target_lang` online onto the existing concept resolved by
    /// `source_word` in `source_lang` without minting duplicate concepts.
    pub fn bind_translation_online(
        &mut self,
        source_lang: &LanguageTag,
        source_word: &str,
        target_lang: &LanguageTag,
        target_word: &str,
        pos_hint: Option<PartOfSpeech>,
    ) -> Option<ConceptId> {
        let hits = self.resolve_lexeme_with_hint(source_lang, source_word, pos_hint);
        let &(cid, _) = hits.first()?;
        let conf = self.bind_lexeme_hebbian(target_word, target_lang.clone(), cid, 0.95);
        if conf > 0.0 {
            self.promote_from_quarantine(cid);
        }
        (conf > 0.0).then_some(cid)
    }

    /// Returns sorted `(ConceptId, label)` pairs for all concepts holding a visual prototype.
    pub fn visual_concept_labels(&self, lang: &LanguageTag) -> Vec<(ConceptId, String)> {
        let mut out: Vec<(ConceptId, String)> = self
            .visual_prototypes
            .keys()
            .map(|&cid| (cid, self.label_for(cid, lang)))
            .collect();
        out.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Serializes the entire [`AssociativeMemory`] graph, lexicon, visual prototypes, and
    /// episodic buffer into a compact CBOR snapshot at `path`.
    pub fn save_cbor(&self, path: &Path) -> Result<(), MemoryError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| MemoryError::Io {
                    path: parent.display().to_string(),
                    message: e.to_string(),
                })?;
            }
        }

        let concepts: Vec<ConceptNode> = self
            .concept_order
            .iter()
            .filter_map(|cid| self.concepts.get(cid).cloned())
            .collect();
        let mut visual_prototypes: Vec<(ConceptId, Vec<f32>)> = self
            .visual_prototypes
            .iter()
            .map(|(&cid, v)| (cid, v.clone()))
            .collect();
        visual_prototypes.sort_by_key(|a| a.0);

        let mut lexicon: Vec<SerializedLexiconEntry> = self
            .lexicon
            .iter()
            .map(|((lang, surf), hits)| (lang.clone(), surf.clone(), hits.clone()))
            .collect();
        lexicon.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut exceptions: Vec<(LanguageTag, String, String)> = self
            .exceptions
            .iter()
            .map(|((lang, inf), base)| (lang.clone(), inf.clone(), base.clone()))
            .collect();
        exceptions.sort();

        let mut modality_prototypes: Vec<(ConceptId, ModalityId, Vec<f32>)> = self
            .modality_prototypes
            .iter()
            .map(|((cid, mod_id), v)| (*cid, mod_id.clone(), v.clone()))
            .collect();
        modality_prototypes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut merged_into: Vec<(ConceptId, ConceptId)> =
            self.merged_into.iter().map(|(&k, &v)| (k, v)).collect();
        merged_into.sort();

        let mut identity_evidence: Vec<(ConceptId, ConceptId, IdentityEvidence)> = self
            .identity_evidence
            .iter()
            .map(|(&(a, b), ev)| (a, b, ev.clone()))
            .collect();
        identity_evidence.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut canonical_labels: Vec<(ConceptId, LanguageTag, String)> = self
            .canonical_labels
            .iter()
            .map(|((cid, lang), lbl)| (*cid, lang.clone(), lbl.clone()))
            .collect();
        canonical_labels.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut quarantine: Vec<(ConceptId, QuarantineEntry)> = self
            .quarantine
            .iter()
            .map(|(&cid, e)| (cid, e.clone()))
            .collect();
        quarantine.sort_by_key(|a| a.0);

        let embedding_bytes = if self.quantized_storage {
            let n = self.concept_order.len();
            let mut dense = vec![0.0f32; n.saturating_mul(self.dim)];
            for row in 0..n {
                let s = row * self.dim;
                let e = s + self.dim;
                self.embedding_row_into(row, &mut dense[s..e]);
            }
            dense
        } else {
            self.embedding_data.clone()
        };

        let snap = AssociativeMemorySnapshot {
            format_version: MEMORY_SNAPSHOT_VERSION,
            dim: self.dim,
            next_id: self.next_id,
            concepts,
            embedding_data: Vec::new(),
            embedding_bytes,
            concept_order: self.concept_order.clone(),
            visual_prototypes,
            lexicon,
            exceptions,
            synapses: self.synapses.clone(),
            episodes: self.episodes.iter().cloned().collect(),
            max_episodes: self.max_episodes,
            location_anchor: self.location_anchor.clone(),
            relations: self.relations.clone(),
            emergent_categories: self.emergent_categories.clone(),
            next_category_id: self.next_category_id,
            saved_frames: self.saved_frames.iter().cloned().collect(),
            modality_prototypes,
            merged_into,
            identity_evidence,
            canonical_labels,
            quarantine,
            last_observed_unix_secs: self.last_observed_unix_secs,
            episodic_chapters: self.episodic_chapters.clone(),
            evicted_staging: self.evicted_staging.clone(),
            next_chapter_id: self.next_chapter_id,
            total_evicted_episodes: self.total_evicted_episodes,
            epistemic_snapshot: if self.epistemic_state.is_empty() {
                None
            } else {
                Some(self.epistemic_state.to_snapshot())
            },
            procedural_skills: if self.procedural_skills.is_empty() {
                None
            } else {
                Some(self.procedural_skills.clone())
            },
            learned_morphology_suffixes: if self.learned_morphology_suffixes.is_empty() {
                None
            } else {
                Some(self.learned_morphology_suffixes.clone())
            },
            speaker_memory: if self.speaker_memory.is_empty() {
                None
            } else {
                Some(self.speaker_memory.clone())
            },
            relational_abstractions: self.relational_abstractions.clone(),
            concept_programs: if self.concept_programs.programs.is_empty()
                && self.concept_programs.wake_traces.is_empty()
                && self.concept_programs.refuted_tombstones.is_empty()
            {
                None
            } else {
                Some(self.concept_programs.clone())
            },
            cross_lingual_suffix_bridges: self.cross_lingual_suffix_bridges.clone(),
            hopfield_step_bank: if self.hopfield_step_bank.is_empty() {
                None
            } else {
                Some(self.hopfield_step_bank.clone())
            },
        };

        let tmp_path = path.with_extension("cbor.part");
        {
            let file = fs::File::create(&tmp_path).map_err(|e| MemoryError::Io {
                path: tmp_path.display().to_string(),
                message: e.to_string(),
            })?;
            let mut writer = BufWriter::new(file);
            ciborium::into_writer(&snap, &mut writer)
                .map_err(|e| MemoryError::Serialization(e.to_string()))?;
            let file = writer.into_inner().map_err(|e| MemoryError::Io {
                path: tmp_path.display().to_string(),
                message: e.error().to_string(),
            })?;
            file.sync_data().map_err(|e| MemoryError::Io {
                path: tmp_path.display().to_string(),
                message: e.to_string(),
            })?;
        }
        fs::rename(&tmp_path, path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(())
    }

    /// Deserializes a CBOR [`AssociativeMemory`] snapshot saved via [`Self::save_cbor`].
    pub fn load_cbor(path: &Path) -> Result<Self, MemoryError> {
        let file = fs::File::open(path).map_err(|e| MemoryError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        let reader = BufReader::new(file);
        let snap: AssociativeMemorySnapshot = ciborium::from_reader(reader)
            .map_err(|e| MemoryError::Serialization(e.to_string()))?;

        if snap.format_version == 0 || snap.format_version > MEMORY_SNAPSHOT_VERSION {
            return Err(MemoryError::Serialization(format!(
                "unsupported snapshot format_version {} (supported 1..={MEMORY_SNAPSHOT_VERSION})",
                snap.format_version
            )));
        }
        let embedding_data = if !snap.embedding_bytes.is_empty() {
            snap.embedding_bytes
        } else {
            snap.embedding_data
        };
        let expected_emb_len = snap
            .concept_order
            .len()
            .checked_mul(snap.dim)
            .ok_or_else(|| MemoryError::Serialization("embedding size overflow".to_string()))?;
        if embedding_data.len() != expected_emb_len {
            return Err(MemoryError::Serialization(format!(
                "corrupt embedding_data len {} (expected {expected_emb_len})",
                embedding_data.len()
            )));
        }
        if snap.synapses.len() != snap.concept_order.len() {
            return Err(MemoryError::Serialization(format!(
                "corrupt synapses len {} (expected {})",
                snap.synapses.len(),
                snap.concept_order.len()
            )));
        }
        if snap.location_anchor.len() != snap.dim {
            return Err(MemoryError::Serialization(format!(
                "corrupt location_anchor dim {} (expected {})",
                snap.location_anchor.len(),
                snap.dim
            )));
        }

        let mut concepts = HashMap::with_capacity(snap.concepts.len());
        for node in snap.concepts {
            concepts.insert(node.id, node);
        }
        let merged_into: HashMap<ConceptId, ConceptId> = snap.merged_into.into_iter().collect();
        let mut concept_order = snap.concept_order;
        let mut concept_to_row = HashMap::with_capacity(concept_order.len());
        let mut free_rows = Vec::new();
        for (row, cid) in concept_order.iter_mut().enumerate() {
            if concepts.contains_key(cid) || merged_into.contains_key(cid) {
                concept_to_row.insert(*cid, row);
            } else {
                *cid = ConceptId(0);
                free_rows.push(row);
            }
        }
        let visual_prototypes: HashMap<ConceptId, Vec<f32>> =
            snap.visual_prototypes.into_iter().collect();
        let mut modality_prototypes: HashMap<(ConceptId, ModalityId), Vec<f32>> = snap
            .modality_prototypes
            .into_iter()
            .map(|(cid, mod_id, v)| ((cid, mod_id), v))
            .collect();
        for (&cid, vis) in &visual_prototypes {
            modality_prototypes
                .entry((cid, ModalityId::vision()))
                .or_insert_with(|| vis.clone());
        }
        let identity_evidence: HashMap<(ConceptId, ConceptId), IdentityEvidence> = snap
            .identity_evidence
            .into_iter()
            .map(|(a, b, ev)| ((a, b), ev))
            .collect();

        let mut lexicon: HashMap<(LanguageTag, String), Vec<(ConceptId, f32)>> = HashMap::new();
        let mut reverse_lexicon: HashMap<(ConceptId, LanguageTag), Vec<(String, f32)>> =
            HashMap::new();
        for (lang, surf, mut hits) in snap.lexicon {
            hits.retain(|(cid, _)| concepts.contains_key(cid));
            if hits.is_empty() {
                continue;
            }
            hits.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(cid, conf) in &hits {
                reverse_lexicon
                    .entry((cid, lang.clone()))
                    .or_default()
                    .push((surf.clone(), conf));
            }
            lexicon.insert((lang, surf), hits);
        }
        for entries in reverse_lexicon.values_mut() {
            entries.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        let exceptions: HashMap<(LanguageTag, String), String> = snap
            .exceptions
            .into_iter()
            .map(|(lang, inf, base)| ((lang, inf), base))
            .collect();

        let max_cat_id = snap
            .emergent_categories
            .iter()
            .map(|c| c.id.0)
            .max()
            .unwrap_or(0);
        let next_category_id = snap.next_category_id.max(max_cat_id.saturating_add(1)).max(1);
        let mut canonical_labels: HashMap<(ConceptId, LanguageTag), String> = HashMap::new();
        for (cid, lang, lbl) in snap.canonical_labels {
            if concepts.contains_key(&cid) && !lbl.is_empty() {
                canonical_labels.insert((cid, lang), lbl);
            }
        }
        let quarantine: HashMap<ConceptId, QuarantineEntry> = snap
            .quarantine
            .into_iter()
            .filter(|(cid, _)| concepts.contains_key(cid))
            .collect();
        let relations_len = snap.relations.len();
        let max_ep_ts = snap
            .episodes
            .iter()
            .map(|e| e.timestamp_unix_secs)
            .max()
            .unwrap_or(0);
        let last_observed_unix_secs = snap.last_observed_unix_secs.max(max_ep_ts);

        let max_ch_id = snap
            .episodic_chapters
            .iter()
            .map(|c| c.chapter_id)
            .max()
            .unwrap_or(0);
        let next_chapter_id = snap
            .next_chapter_id
            .max(max_ch_id.saturating_add(1))
            .max(1);
        let chapters_len = snap.episodic_chapters.len();

        let mut mem = Self {
            dim: snap.dim,
            next_id: snap.next_id.max(1),
            concepts,
            embedding_data,
            quantized_slab: SharedQuantizedSlab::default(),
            quantized_storage: false,
            concept_order,
            concept_to_row,
            visual_prototypes,
            modality_prototypes,
            merged_into,
            identity_evidence,
            lexicon,
            reverse_lexicon,
            canonical_labels,
            lexical_priming: HashMap::new(),
            any_label_index: HashMap::new(),
            exceptions,
            synapses: snap.synapses,
            episodes: snap.episodes.into_iter().collect(),
            max_episodes: snap.max_episodes.max(1),
            location_anchor: snap.location_anchor,
            relations: snap.relations,
            relations_by_subject: HashMap::new(),
            emergent_categories: snap.emergent_categories,
            next_category_id,
            saved_frames: snap.saved_frames.into_iter().collect(),
            dirty_embedding_rows: Vec::new(),
            quarantine,
            free_rows,
            pending_sense_clusters: HashMap::new(),
            last_observed_epoch: 0,
            last_observed_unix_secs,
            change_tracker: MemoryChangeTracker::default(),
            dirty_vram_modality_prototypes: HashSet::new(),
            dirty_vram_modality_removals: HashSet::new(),
            document_seq: 0,
            category_counter_evidence: HashMap::new(),
            episodic_chapters: snap.episodic_chapters,
            evicted_staging: snap.evicted_staging,
            next_chapter_id,
            total_evicted_episodes: snap.total_evicted_episodes,
            episodic_compression_cfg: EpisodicCompressionConfig::default(),
            cold_archive_path: None,
            epistemic_state: snap
                .epistemic_snapshot
                .map(EpistemicWorldState::from_snapshot)
                .unwrap_or_default(),
            procedural_skills: snap.procedural_skills.unwrap_or_default(),
            learned_morphology_suffixes: snap.learned_morphology_suffixes.unwrap_or_default(),
            speaker_memory: snap.speaker_memory.unwrap_or_default(),
            relational_abstractions: snap.relational_abstractions,
            concept_programs: snap.concept_programs.unwrap_or_default(),
            cross_lingual_suffix_bridges: snap.cross_lingual_suffix_bridges,
            hopfield_step_bank: snap.hopfield_step_bank.unwrap_or(HopfieldStepBank {
                dim: snap.dim,
                ..HopfieldStepBank::default()
            }),
        };
        mem.rebuild_relations_index();
        mem.rebuild_any_label_index();
        mem.change_tracker.relations_cursor = relations_len;
        mem.change_tracker.chapters_cursor = chapters_len;
        Ok(mem)
    }

    /// Returns `(degree, max_weight)` of canonical `cid`'s current Hebbian adjacency row.
    fn synapse_degree_and_max(&self, cid: ConceptId) -> (usize, f32) {
        self.concept_to_row
            .get(&cid)
            .and_then(|&row| self.synapses.get(row))
            .map(|adj| {
                (
                    adj.len(),
                    adj.iter().map(|&(_, w)| w).fold(0.0f32, f32::max),
                )
            })
            .unwrap_or((0, 0.0))
    }

    /// `true` when canonical `cid` has a consolidated (`>= min_w`) Hebbian edge to a concept
    /// grounded in a non-text modality (nameless percept, vision prototype, or non-text
    /// modality prototype), i.e. it was corroborated across modalities.
    fn has_consolidated_cross_modal_edge(&self, cid: ConceptId, min_w: f32) -> bool {
        let Some(adj) = self
            .concept_to_row
            .get(&cid)
            .and_then(|&row| self.synapses.get(row))
        else {
            return false;
        };
        adj.iter().any(|&(nid, w)| {
            if w < min_w {
                return false;
            }
            let n = self.canonical_id(nid);
            n != cid
                && (self.concepts.get(&n).is_some_and(|node| {
                    node.nameless
                        || node
                            .origin_modality
                            .as_ref()
                            .is_some_and(|m| *m != ModalityId::text())
                }) || self.visual_prototypes.contains_key(&n)
                    || self
                        .modality_prototypes
                        .keys()
                        .any(|(c, m)| *c == n && *m != ModalityId::text()))
        })
    }

    /// Collects promoted runtime-induced (non-WordNet, non-perceptual) concepts older than
    /// `grace_epochs` whose Hebbian edges, typed relations, and modality prototypes are all gone.
    fn collect_orphaned_induced_concepts(&self, current_epoch: u64, grace_epochs: u64) -> Vec<ConceptId> {
        let mut relation_endpoints: HashSet<ConceptId> = HashSet::new();
        for r in self.relations.iter().filter(|r| !r.is_unverified_thought()) {
            relation_endpoints.insert(self.canonical_id(r.subject));
            relation_endpoints.insert(self.canonical_id(r.target));
        }
        let mut modal: HashSet<ConceptId> = self.visual_prototypes.keys().copied().collect();
        for (c, _) in self.modality_prototypes.keys() {
            modal.insert(*c);
        }
        let mut out: Vec<ConceptId> = self
            .concepts
            .iter()
            .filter_map(|(&cid, node)| {
                let runtime_induced = node.synset_key.is_none()
                    && !node.nameless
                    && node.emergent_category.is_none()
                    && node.definition.as_deref().is_some_and(|d| {
                        d.starts_with("Induced ") || d.starts_with("Provisional ")
                    });
                let eligible = runtime_induced
                    && !self.quarantine.contains_key(&cid)
                    && self.canonical_id(cid) == cid
                    && current_epoch.saturating_sub(node.origin_epoch) >= grace_epochs
                    && !relation_endpoints.contains(&cid)
                    && !modal.contains(&cid)
                    && self.synapse_degree_and_max(cid).0 == 0;
                eligible.then_some(cid)
            })
            .collect();
        out.sort();
        out
    }

    fn expire_quarantined_concept(&mut self, cid: ConceptId) {
        self.quarantine.remove(&cid);
        self.concepts.remove(&cid);

        let rev_keys: Vec<LanguageTag> = self
            .reverse_lexicon
            .keys()
            .filter(|(c, _)| *c == cid)
            .map(|(_, l)| l.clone())
            .collect();
        for lang in rev_keys {
            if let Some(entries) = self.reverse_lexicon.remove(&(cid, lang.clone())) {
                for (surf, _) in entries {
                    self.change_tracker
                        .dirty_lexemes
                        .insert((lang.clone(), surf.clone()));
                    if let Some(hits) = self.lexicon.get_mut(&(lang.clone(), surf.clone())) {
                        hits.retain(|(c, _)| *c != cid);
                        if hits.is_empty() {
                            self.lexicon.remove(&(lang.clone(), surf));
                        }
                    }
                }
            }
        }

        let canon_keys: Vec<LanguageTag> = self
            .canonical_labels
            .keys()
            .filter(|(c, _)| *c == cid)
            .map(|(_, l)| l.clone())
            .collect();
        for lang in canon_keys {
            self.canonical_labels.remove(&(cid, lang.clone()));
            self.change_tracker
                .dirty_canonical_labels
                .insert((cid, lang));
        }
        self.any_label_index.remove(&cid);

        if self.visual_prototypes.remove(&cid).is_some() {
            self.change_tracker
                .dirty_modality_prototypes
                .insert((cid, ModalityId::vision()));
            self.dirty_vram_modality_removals.insert(ModalityId::vision());
        }
        let mod_keys: Vec<ModalityId> = self
            .modality_prototypes
            .keys()
            .filter(|(c, _)| *c == cid)
            .map(|(_, m)| m.clone())
            .collect();
        for m in mod_keys {
            self.modality_prototypes.remove(&(cid, m.clone()));
            if m != ModalityId::text() {
                self.dirty_vram_modality_removals.insert(m.clone());
            }
            self.change_tracker.dirty_modality_prototypes.insert((cid, m));
        }

        self.identity_evidence.retain(|&(a, b), _| a != cid && b != cid);
        let rel_before = self.relations.len();
        self.relations.retain(|r| r.subject != cid && r.target != cid);
        if self.relations.len() != rel_before {
            self.rebuild_relations_index();
            self.change_tracker.relations_override_needed = true;
            self.retract_unsupported_thoughts();
        }
        self.saved_frames.retain(|sf| sf.concept_id != cid);

        self.zero_embedding_row(cid);
        if let Some(row) = self.concept_to_row.remove(&cid) {
            if let Some(edges) = self.synapses.get(row).cloned() {
                for (nbr, _) in edges {
                    if let Some(&nbr_row) = self.concept_to_row.get(&nbr) {
                        if let Some(nbr_adj) = self.synapses.get_mut(nbr_row) {
                            nbr_adj.retain(|(c, _)| *c != cid);
                        }
                        self.mark_synapse_row_dirty(nbr_row);
                    }
                }
            }
            if let Some(adj) = self.synapses.get_mut(row) {
                adj.clear();
            }
            if let Some(slot) = self.concept_order.get_mut(row) {
                *slot = ConceptId(0);
            }
            if !self.free_rows.contains(&row) {
                self.free_rows.push(row);
            }
        }
        self.change_tracker.dirty_concepts.remove(&cid);
        self.change_tracker.dirty_quarantine.remove(&cid);
        self.change_tracker.expired_concepts.push(cid);
    }

    /// Sweeps transient `provisional` and `nameless` concepts during sleep: graduates
    /// well-grounded/recurring concepts and expires one-off noise tokens, returning their
    /// physical VRAM rows to `free_rows` for reuse.
    pub fn sweep_quarantine_in_sleep(
        &mut self,
        cfg: &QuarantineConfig,
        current_epoch: u64,
    ) -> QuarantineSweepReport {
        if !cfg.enabled {
            return QuarantineSweepReport {
                expired_ids: Vec::new(),
                promoted_ids: Vec::new(),
                remaining_quarantined: self.quarantine.len(),
            };
        }

        // Prune very stale non-explicit identity evidence buffers cleanly.
        self.identity_evidence.retain(|_, ev| {
            ev.explicit_links > 0 || current_epoch.saturating_sub(ev.last_epoch) <= 10_000
        });

        let mut promoted_ids = Vec::new();
        let mut expired_ids = Vec::new();
        let mut candidates: Vec<(ConceptId, QuarantineEntry)> =
            self.quarantine.iter().map(|(&c, e)| (c, e.clone())).collect();
        candidates.sort_by_key(|(c, _)| *c);

        for (cid, mut entry) in candidates {
            let canon = self.canonical_id(cid);
            if canon != cid || !self.concepts.contains_key(&cid) {
                self.quarantine.remove(&cid);
                continue;
            }
            let (is_provisional, is_nameless) = self
                .concepts
                .get(&cid)
                .map(|n| (n.provisional, n.nameless))
                .unwrap_or((false, false));

            if !is_provisional && !is_nameless && !entry.corpus_origin {
                self.quarantine.remove(&cid);
                promoted_ids.push(cid);
                continue;
            }

            if entry.corpus_origin {
                let has_identity_backing = self.identity_evidence.iter().any(|(&(a, b), ev)| {
                    (a == cid || b == cid) && ev.explicit_links >= 1
                });
                let (degree, _) = self.synapse_degree_and_max(cid);
                // Cross-modal corroboration (e.g. seen in text, then co-activated with a sound or
                // image) is consolidated Hebbian evidence even within a single document.
                let cross_modal =
                    self.has_consolidated_cross_modal_edge(cid, cfg.promote_min_synapse_weight);
                if has_identity_backing
                    || (!entry.is_noise_like
                        && (entry.distinct_documents >= cfg.corpus_promote_min_documents.max(2)
                            || cross_modal))
                {
                    if let Some(node) = self.concepts.get_mut(&cid) {
                        node.provisional = false;
                    }
                    self.change_tracker.dirty_concepts.insert(cid);
                    self.quarantine.remove(&cid);
                    promoted_ids.push(cid);
                    continue;
                }
                entry.sleep_cycles_survived = entry.sleep_cycles_survived.saturating_add(1);
                // Survival is Hebbian-driven: the concept lives while it keeps live edges (every
                // re-sighting refreshes them; unrefreshed sub-floor edges decay and prune during
                // homeostasis). A long hard ceiling bounds pathological cases.
                let should_expire = if entry.is_noise_like {
                    entry.sleep_cycles_survived >= cfg.max_noise_sleep_cycles.max(1)
                } else {
                    (degree == 0
                        && entry.sleep_cycles_survived >= cfg.max_unpromoted_sleep_cycles.max(1))
                        || entry.sleep_cycles_survived
                            >= cfg.max_corpus_unpromoted_sleep_cycles.max(1)
                };
                if should_expire {
                    expired_ids.push(cid);
                } else {
                    self.quarantine.insert(cid, entry);
                    self.change_tracker.dirty_quarantine.insert(cid);
                }
                continue;
            }

            let has_identity_backing = self.identity_evidence.iter().any(|(&(a, b), ev)| {
                (a == cid || b == cid) && (ev.explicit_links >= 1 || ev.co_occurrences >= 2)
            });
            let max_synapse_w = self
                .concept_to_row
                .get(&cid)
                .and_then(|&row| self.synapses.get(row))
                .map(|adj| adj.iter().map(|&(_, w)| w).fold(0.0f32, f32::max))
                .unwrap_or(0.0);

            if has_identity_backing
                || (!entry.is_noise_like
                    && entry.sightings >= cfg.promote_min_sightings.max(1)
                    && max_synapse_w >= 0.35)
            {
                if let Some(node) = self.concepts.get_mut(&cid) {
                    node.provisional = false;
                }
                self.change_tracker.dirty_concepts.insert(cid);
                self.quarantine.remove(&cid);
                promoted_ids.push(cid);
                continue;
            }

            entry.sleep_cycles_survived = entry.sleep_cycles_survived.saturating_add(1);
            let should_expire = if entry.is_noise_like {
                entry.sleep_cycles_survived >= cfg.max_noise_sleep_cycles.max(1)
            } else {
                // Hebbian-driven: a provisional concept with no surviving edges expires after the
                // short grace window; one still holding edges lives until the hard ceiling.
                let (degree, _) = self.synapse_degree_and_max(cid);
                (entry.sightings < cfg.promote_min_sightings.max(1) || degree == 0)
                    && ((degree == 0
                        && entry.sleep_cycles_survived >= cfg.max_unpromoted_sleep_cycles.max(1))
                        || entry.sleep_cycles_survived
                            >= cfg.max_corpus_unpromoted_sleep_cycles.max(1))
            };
            if should_expire {
                expired_ids.push(cid);
            } else {
                self.quarantine.insert(cid, entry);
                self.change_tracker.dirty_quarantine.insert(cid);
            }
        }

        for &cid in &expired_ids {
            self.expire_quarantined_concept(cid);
        }

        // Hebbian-driven pruning of promoted runtime-induced concepts that became fully orphaned:
        // no surviving synapses (all sub-floor edges decayed), no typed relations, no modality
        // prototypes. Consolidated edges (>= floor) never decay, so corroborated concepts survive.
        if cfg.prune_orphaned_induced {
            let orphans = self.collect_orphaned_induced_concepts(current_epoch, cfg.orphan_prune_grace_epochs);
            for cid in orphans {
                self.expire_quarantined_concept(cid);
                expired_ids.push(cid);
            }
        }

        if cfg.max_quarantined_concepts > 0 && self.quarantine.len() > cfg.max_quarantined_concepts {
            let overflow = self.quarantine.len() - cfg.max_quarantined_concepts;
            let mut ranked: Vec<(ConceptId, f32, u64)> = self
                .quarantine
                .iter()
                .map(|(&cid, e)| (cid, e.stability_score, e.last_seen_epoch))
                .collect();
            ranked.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (cid, _, _) in ranked.into_iter().take(overflow) {
                self.expire_quarantined_concept(cid);
                expired_ids.push(cid);
            }
        }

        QuarantineSweepReport {
            expired_ids,
            promoted_ids,
            remaining_quarantined: self.quarantine.len(),
        }
    }

    /// Resets incremental WAL change tracking markers right after a full checkpoint or delta flush.
    pub fn reset_change_tracker(&mut self) {
        self.change_tracker = MemoryChangeTracker {
            relations_cursor: self.relations.len(),
            chapters_cursor: self.episodic_chapters.len(),
            ..Default::default()
        };
    }

    /// Extracts all state mutations accrued since the previous checkpoint into a portable WAL frame.
    pub fn extract_delta_since_checkpoint(&mut self, seq: u64, epoch: u64) -> MemoryDeltaFrame {
        let mut dirty_concepts: Vec<ConceptId> =
            self.change_tracker.dirty_concepts.iter().copied().collect();
        dirty_concepts.sort();
        let mut upserted_concepts = Vec::new();
        for cid in dirty_concepts {
            if let (Some(node), Some(emb)) =
                (self.concepts.get(&cid), self.concept_embedding(cid))
            {
                upserted_concepts.push((node.clone(), emb.to_vec()));
            }
        }

        let mut new_merged_into: Vec<(ConceptId, ConceptId)> = self
            .change_tracker
            .dirty_merged
            .iter()
            .filter_map(|abs| self.merged_into.get(abs).map(|&keep| (*abs, keep)))
            .collect();
        new_merged_into.sort();

        let mut upserted_lexemes = Vec::new();
        for (lang, surf) in &self.change_tracker.dirty_lexemes {
            let hits = self
                .lexicon
                .get(&(lang.clone(), surf.clone()))
                .cloned()
                .unwrap_or_default();
            upserted_lexemes.push((lang.clone(), surf.clone(), hits));
        }
        upserted_lexemes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut upserted_canonical_labels = Vec::new();
        for (cid, lang) in &self.change_tracker.dirty_canonical_labels {
            let lbl = self.canonical_labels.get(&(*cid, lang.clone())).cloned();
            upserted_canonical_labels.push((*cid, lang.clone(), lbl));
        }
        upserted_canonical_labels.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut upserted_modality_prototypes = Vec::new();
        for (cid, m) in &self.change_tracker.dirty_modality_prototypes {
            let proto = self.modality_prototypes.get(&(*cid, m.clone())).cloned();
            upserted_modality_prototypes.push((*cid, m.clone(), proto));
        }
        upserted_modality_prototypes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut updated_synapse_rows = Vec::new();
        let mut rows: Vec<usize> = self
            .change_tracker
            .dirty_synapse_rows
            .iter()
            .copied()
            .collect();
        rows.sort_unstable();
        for row in rows {
            if let (Some(&cid), Some(adj)) =
                (self.concept_order.get(row), self.synapses.get(row))
            {
                if cid.0 != 0 && self.concepts.contains_key(&cid) {
                    updated_synapse_rows.push((cid, adj.clone()));
                }
            }
        }

        let (relations_override, appended_relations) = if self.change_tracker.relations_override_needed {
            (Some(self.relations.clone()), Vec::new())
        } else {
            let start = self.change_tracker.relations_cursor.min(self.relations.len());
            (None, self.relations[start..].to_vec())
        };

        let mut episode_updates: Vec<(u64, u32, bool)> = self
            .change_tracker
            .episode_updates
            .iter()
            .map(|(&ep_epoch, &(rc, cons))| (ep_epoch, rc, cons))
            .collect();
        episode_updates.sort_by_key(|a| a.0);

        let emergent_categories_override = self
            .change_tracker
            .emergent_dirty
            .then(|| self.emergent_categories.clone());

        let mut upserted_quarantine = Vec::new();
        for &cid in &self.change_tracker.dirty_quarantine {
            if let Some(entry) = self.quarantine.get(&cid) {
                upserted_quarantine.push((cid, entry.clone()));
            }
        }
        upserted_quarantine.sort_by_key(|a| a.0);

        let exceptions_override = if self.change_tracker.exceptions_dirty {
            let mut ex: Vec<(LanguageTag, String, String)> = self
                .exceptions
                .iter()
                .map(|((l, inf), base)| (l.clone(), inf.clone(), base.clone()))
                .collect();
            ex.sort();
            Some(ex)
        } else {
            None
        };

        let (chapters_override, appended_chapters) = if self.change_tracker.chapters_override_needed {
            (Some(self.episodic_chapters.clone()), Vec::new())
        } else {
            let start = self
                .change_tracker
                .chapters_cursor
                .min(self.episodic_chapters.len());
            (None, self.episodic_chapters[start..].to_vec())
        };

        let procedural_skills_override = self
            .change_tracker
            .procedural_skills_dirty
            .then(|| self.procedural_skills.clone());
        let relational_abstractions_override = self
            .change_tracker
            .relational_abstractions_dirty
            .then(|| self.relational_abstractions.clone());
        let concept_programs_override = self
            .change_tracker
            .concept_programs_dirty
            .then(|| self.concept_programs.clone());
        let epistemic_snapshot_override = self
            .change_tracker
            .epistemic_dirty
            .then(|| self.epistemic_state.to_snapshot());

        MemoryDeltaFrame {
            seq,
            epoch,
            last_observed_unix_secs: self.last_observed_unix_secs,
            next_id: self.next_id,
            next_category_id: self.next_category_id,
            global_synapse_decay_factor: self.change_tracker.global_synapse_decay_factor,
            global_synapse_decay_floor: self.change_tracker.global_synapse_decay_floor,
            upserted_concepts,
            expired_concept_ids: self.change_tracker.expired_concepts.clone(),
            new_merged_into,
            upserted_lexemes,
            upserted_canonical_labels,
            upserted_modality_prototypes,
            updated_synapse_rows,
            appended_relations,
            relations_override,
            appended_episodes: self.change_tracker.episodes_written.clone(),
            episode_updates,
            emergent_categories_override,
            upserted_quarantine,
            appended_saved_frames: self.change_tracker.saved_frames_written.clone(),
            exceptions_override,
            appended_chapters,
            chapters_override,
            total_evicted_episodes: self.total_evicted_episodes,
            procedural_skills_override,
            relational_abstractions_override,
            concept_programs_override,
            epistemic_snapshot_override,
        }
    }

    /// Replays a persisted [`MemoryDeltaFrame`] onto `self`, restoring exact concept, graph,
    /// quarantine, and episodic state.
    pub fn apply_delta_frame(&mut self, frame: &MemoryDeltaFrame) -> Result<(), MemoryError> {
        self.next_id = self.next_id.max(frame.next_id);
        self.next_category_id = self.next_category_id.max(frame.next_category_id);

        if (frame.global_synapse_decay_factor - 1.0).abs() > 1e-6 {
            let df = frame.global_synapse_decay_factor.clamp(0.0, 1.0);
            for adj in &mut self.synapses {
                for (_, w) in adj.iter_mut() {
                    apply_synapse_decay(w, df, frame.global_synapse_decay_floor);
                }
            }
        }

        for &(abs, keep) in &frame.new_merged_into {
            self.merged_into.insert(abs, keep);
            self.quarantine.remove(&abs);
            self.quarantine.remove(&keep);
            self.zero_embedding_row(abs);
            self.concepts.remove(&abs);
            let rev_langs: Vec<LanguageTag> = self
                .reverse_lexicon
                .keys()
                .filter(|(c, _)| *c == abs)
                .map(|(_, l)| l.clone())
                .collect();
            for lang in rev_langs {
                self.reverse_lexicon.remove(&(abs, lang));
            }
            if let Some(&abs_row) = self.concept_to_row.get(&abs) {
                if let Some(adj) = self.synapses.get_mut(abs_row) {
                    adj.clear();
                }
            }
        }

        for &exp_id in &frame.expired_concept_ids {
            self.expire_quarantined_concept(exp_id);
        }

        for (node, emb) in &frame.upserted_concepts {
            if emb.len() != self.dim {
                return Err(MemoryError::DimensionMismatch {
                    expected: self.dim,
                    actual: emb.len(),
                });
            }
            let cid = node.id;
            let norm = l2_normalize(emb);
            self.concepts.insert(cid, node.clone());
            if let Some(&_row) = self.concept_to_row.get(&cid) {
                self.set_concept_embedding(cid, norm);
            } else if let Some(reused_row) = self.free_rows.pop() {
                if let Some(slot) = self.concept_order.get_mut(reused_row) {
                    *slot = cid;
                }
                self.concept_to_row.insert(cid, reused_row);
                self.write_row_embedding(reused_row, &norm);
                if let Some(adj) = self.synapses.get_mut(reused_row) {
                    adj.clear();
                }
            } else {
                let row = self.concept_order.len();
                self.concept_to_row.insert(cid, row);
                self.concept_order.push(cid);
                self.append_row_embedding(&norm);
                self.synapses.push(Vec::new());
            }
        }

        for (lang, surf, hits) in &frame.upserted_lexemes {
            if let Some(old_hits) = self.lexicon.remove(&(lang.clone(), surf.clone())) {
                for (cid, _) in old_hits {
                    if let Some(rev) = self.reverse_lexicon.get_mut(&(cid, lang.clone())) {
                        rev.retain(|(s, _)| s != surf);
                    }
                }
            }
            if !hits.is_empty() {
                for &(cid, conf) in hits {
                    let rev = self.reverse_lexicon.entry((cid, lang.clone())).or_default();
                    if let Some(ex) = rev.iter_mut().find(|(w, _)| w == surf) {
                        ex.1 = conf;
                    } else {
                        rev.push((surf.clone(), conf));
                    }
                    rev.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
                self.lexicon.insert((lang.clone(), surf.clone()), hits.clone());
            }
        }

        for (cid, lang, lbl_opt) in &frame.upserted_canonical_labels {
            match lbl_opt {
                Some(lbl) => {
                    self.canonical_labels.insert((*cid, lang.clone()), lbl.clone());
                }
                None => {
                    self.canonical_labels.remove(&(*cid, lang.clone()));
                }
            }
        }
        if !frame.new_merged_into.is_empty()
            || !frame.upserted_lexemes.is_empty()
            || !frame.upserted_canonical_labels.is_empty()
        {
            self.rebuild_any_label_index();
        }

        for (cid, mod_id, proto_opt) in &frame.upserted_modality_prototypes {
            match proto_opt {
                Some(p) => {
                    if *mod_id == ModalityId::vision() {
                        self.visual_prototypes.insert(*cid, p.clone());
                    }
                    self.modality_prototypes.insert((*cid, mod_id.clone()), p.clone());
                    if *mod_id != ModalityId::text() {
                        self.dirty_vram_modality_prototypes
                            .insert((*cid, mod_id.clone()));
                    }
                }
                None => {
                    if *mod_id == ModalityId::vision() {
                        self.visual_prototypes.remove(cid);
                    }
                    self.modality_prototypes.remove(&(*cid, mod_id.clone()));
                    if *mod_id != ModalityId::text() {
                        self.dirty_vram_modality_removals.insert(mod_id.clone());
                    }
                }
            }
        }

        for (cid, edges) in &frame.updated_synapse_rows {
            if let Some(&row) = self.concept_to_row.get(cid) {
                if let Some(slot) = self.synapses.get_mut(row) {
                    *slot = edges.clone();
                }
            }
        }

        if let Some(ref all_rels) = frame.relations_override {
            self.relations = all_rels.clone();
        } else {
            self.relations.extend(frame.appended_relations.iter().cloned());
        }

        for ep in &frame.appended_episodes {
            while self.episodes.len() >= self.max_episodes {
                self.episodes.pop_front();
            }
            self.last_observed_unix_secs = self.last_observed_unix_secs.max(ep.timestamp_unix_secs);
            self.episodes.push_back(ep.clone());
        }
        for &(ep_epoch, rc, cons) in &frame.episode_updates {
            for ep in &mut self.episodes {
                if ep.origin_epoch == ep_epoch {
                    ep.replay_count = ep.replay_count.max(rc);
                    ep.consolidated |= cons;
                }
            }
        }

        if let Some(ref cats) = frame.emergent_categories_override {
            self.emergent_categories = cats.clone();
        }

        for (cid, entry) in &frame.upserted_quarantine {
            if self.concepts.contains_key(cid) {
                self.quarantine.insert(*cid, entry.clone());
            }
        }

        for sf in &frame.appended_saved_frames {
            while self.saved_frames.len() >= MAX_SAVED_FRAMES {
                self.saved_frames.pop_front();
            }
            self.saved_frames.push_back(sf.clone());
        }

        if let Some(ref all_ex) = frame.exceptions_override {
            self.exceptions = all_ex
                .iter()
                .map(|(l, i, b)| ((l.clone(), i.clone()), b.clone()))
                .collect();
        }

        if let Some(ref all_ch) = frame.chapters_override {
            self.episodic_chapters = all_ch.clone();
        } else if !frame.appended_chapters.is_empty() {
            self.episodic_chapters
                .extend(frame.appended_chapters.iter().cloned());
        }
        if let Some(max_cid) = self.episodic_chapters.iter().map(|c| c.chapter_id).max() {
            self.next_chapter_id = self.next_chapter_id.max(max_cid.saturating_add(1));
        }
        self.total_evicted_episodes = self
            .total_evicted_episodes
            .max(frame.total_evicted_episodes);

        if let Some(ref skills) = frame.procedural_skills_override {
            self.procedural_skills = skills.clone();
        }
        if let Some(ref rel_abs) = frame.relational_abstractions_override {
            self.relational_abstractions = rel_abs.clone();
        }
        if let Some(ref progs) = frame.concept_programs_override {
            self.concept_programs = progs.clone();
        }
        if let Some(ref ep_snap) = frame.epistemic_snapshot_override {
            self.epistemic_state = EpistemicWorldState::from_snapshot(ep_snap.clone());
        }

        if frame.relations_override.is_some()
            || !frame.appended_relations.is_empty()
            || !frame.new_merged_into.is_empty()
            || !frame.expired_concept_ids.is_empty()
        {
            self.rebuild_relations_index();
        }
        self.last_observed_epoch = self.last_observed_epoch.max(frame.epoch);
        self.last_observed_unix_secs = self.last_observed_unix_secs.max(frame.last_observed_unix_secs);
        Ok(())
    }
}

/// Seeds a compact English dictionary with parts of speech, definitions, semantic clusters,
/// Hebbian associations, and grounded visual prototypes.
pub fn seed_english_lexicon(dim: usize) -> AssociativeMemory {
    let mut mem = AssociativeMemory::new(dim);

    let coastal_cluster = deterministic_unit_vec(stable_hash(b"cluster:coastal"), dim);
    let forest_cluster = deterministic_unit_vec(stable_hash(b"cluster:forest"), dim);
    let indoor_cluster = deterministic_unit_vec(stable_hash(b"cluster:indoor"), dim);
    let motion_cluster = deterministic_unit_vec(stable_hash(b"cluster:motion"), dim);
    let loc_anchor = mem.location_prototype().to_vec();
    let phys_anchor = mem.category_prototype(SemanticCategory::PhysicalObject);
    let action_anchor = mem.category_prototype(SemanticCategory::Action);
    let prop_anchor = mem.category_prototype(SemanticCategory::Property);

    struct SeedEntry {
        word: &'static str,
        pos: PartOfSpeech,
        cat: SemanticCategory,
        def: &'static str,
        cluster: Option<&'static str>,
        has_visual: bool,
        visual_cat_aligned: bool,
    }

    let entries = [
        // Determiners & Pronouns
        SeedEntry { word: "the", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "definite article", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "a", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "indefinite article", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "an", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "indefinite article before vowel", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "she", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person singular feminine pronoun", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "he", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person singular masculine pronoun", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "they", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::LivingBeing, def: "third-person plural pronoun", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Conjunctions & Spatial Prepositions
        SeedEntry { word: "and", pos: PartOfSpeech::Conjunction, cat: SemanticCategory::Abstract, def: "logical connective joining phrases", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "with", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "accompanied by or using", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "to", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing motion in the direction of a location", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "toward", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "in the direction of a destination", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "towards", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "in the direction of a destination", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "into", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing movement inside an enclosed place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "in", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "situated within a space or location", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "near", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "at a short distance from", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "at", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "expressing location or arrival point", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "from", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "indicating point of origin", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        // Motion & General Verbs (Milestone 0-3 anchors preserved identically)
        SeedEntry { word: "walked", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved on foot at a regular pace", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "walk", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "move on foot", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "traveled", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "made a journey from one place to another", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "went", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved or traveled to another place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "arrived", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "reached a destination", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "entered", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "came or went into a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "saw", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "perceived with the eyes", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "opened", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "moved to allow access inside", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "is", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "copula expressing identity or state", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Agents
        SeedEntry { word: "traveler", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "a person who journeys across places", cluster: Some("motion"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "person", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "a human individual", cluster: None, has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "maria", pos: PartOfSpeech::ProperNoun, cat: SemanticCategory::LivingBeing, def: "a named person", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Coastal Cluster
        SeedEntry { word: "beach", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "pebbly or sandy shore beside the ocean", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "ocean", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "vast body of salt water covering the earth", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "sand", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "loose granular material on beaches", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "water", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "clear liquid essential to life", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "sun", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "star providing light and warmth to earth", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "wave", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "moving ridge on the surface of water", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "warm", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "having comfortable heat", cluster: Some("coastal"), has_visual: false, visual_cat_aligned: false },
        // Forest Cluster
        SeedEntry { word: "forest", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large area covered chiefly with trees", cluster: Some("forest"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "tree", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "woody perennial plant with trunk and branches", cluster: Some("forest"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "river", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large natural stream of water", cluster: Some("forest"), has_visual: true, visual_cat_aligned: false },
        // Indoor / Urban Locations
        SeedEntry { word: "kitchen", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "room equipped for preparing and cooking food", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "fridge", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "refrigerated cabinet for preserving food", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "hospital", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "institution providing medical treatment", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "city", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large densely populated urban settlement", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "place", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "a particular position or region in space", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Milestone 4: Closed-class determiners, copulas/auxiliaries, adverbs, prepositions, verbs, adjectives & concrete nouns
        SeedEntry { word: "this", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "proximal demonstrative determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "that", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "distal demonstrative determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "my", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "first-person possessive determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "her", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "third-person feminine possessive determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "his", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "third-person masculine possessive determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "their", pos: PartOfSpeech::Determiner, cat: SemanticCategory::Abstract, def: "third-person plural possessive determiner", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "it", pos: PartOfSpeech::Pronoun, cat: SemanticCategory::Abstract, def: "third-person neuter pronoun", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "was", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "past singular copula", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "were", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "past plural copula", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "are", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "present plural copula", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "seems", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "appears to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "seemed", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "appeared to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "seem", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "give the impression of being", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "looks", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "appears visually to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "looked", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "appeared visually to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "look", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "direct gaze or appear", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "feels", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "gives a tactile or emotional impression", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "felt", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "gave a tactile or emotional impression", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "feel", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "perceive by touch or emotion", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "became", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "came to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "become", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "come to be", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "remained", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "continued to be in the same state", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "remain", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "continue to exist or stay", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "can", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "modal auxiliary of ability", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "could", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "past modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "will", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "future modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "would", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "conditional modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "should", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "deontic modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "must", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "necessity modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "did", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "past auxiliary verb", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "might", pos: PartOfSpeech::Verb, cat: SemanticCategory::Abstract, def: "possibility modal auxiliary", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "very", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "to a high degree", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "quite", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "to a certain extent", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "extremely", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "to a very great degree", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "so", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "to such a great extent", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "too", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "excessively", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "rather", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "moderately", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "really", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "truly or genuinely", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "remarkably", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Property, def: "notably or unusually", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "quickly", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "at high speed", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "slowly", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "at low speed", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "carefully", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "with deliberate attention", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "loudly", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "with high sound volume", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "quietly", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "without making loud noise", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "suddenly", pos: PartOfSpeech::Adverb, cat: SemanticCategory::Action, def: "unexpectedly and abruptly", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "across", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "from one side to the other", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "through", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "moving in one side and out another", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "inside", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "situated in the interior of", cluster: Some("indoor"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "outside", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "on the outer side of", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "beyond", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "at or to the further side of", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "beside", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "at the side of", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "around", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "encircling or in the vicinity of", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "over", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "above or across", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "under", pos: PartOfSpeech::SpatialPreposition, cat: SemanticCategory::SpatialRelation, def: "directly beneath", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "without", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "in the absence of", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "using", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "employing as an instrument", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "on", pos: PartOfSpeech::Preposition, cat: SemanticCategory::SpatialRelation, def: "physically in contact with and supported by", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "by", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "identifying agent or means", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "for", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "indicating purpose or recipient", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "of", pos: PartOfSpeech::Preposition, cat: SemanticCategory::Abstract, def: "expressing association or possession", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "or", pos: PartOfSpeech::Conjunction, cat: SemanticCategory::Abstract, def: "disjunctive connective", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "but", pos: PartOfSpeech::Conjunction, cat: SemanticCategory::Abstract, def: "contrastive connective", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Additional transitive & motion verbs (base + past forms)
        SeedEntry { word: "carried", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "supported and moved from one place to another", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "carry", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "support and move", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "held", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "grasped and kept in the hands", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "hold", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "grasp and support", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "found", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "discovered by chance or search", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "find", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "discover", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "grabbed", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "seized suddenly", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "grab", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "seize suddenly", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "dropped", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "let fall downward", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "drop", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "let fall", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "lifted", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "raised to a higher level", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "lift", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "raise upward", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "built", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "constructed from parts", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "build", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "construct from parts", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "fixed", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "mended or fastened", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "fix", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "mend or fasten", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "repaired", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "restored to working condition", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "repair", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "restore to working condition", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "bought", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "obtained by payment", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "buy", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "obtain by payment", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "touched", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "made physical contact with", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "used", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "employed for a task", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "broke", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "separated into pieces", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "break", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "separate into pieces", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "placed", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "put in a position", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "painted", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "coated with pigment", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "forged", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "shaped heated metal", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "examined", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "inspected closely", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "cut", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "divided with a sharp edge", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "tried", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "attempted", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "try", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "attempt", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "wanted", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "desired", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "blew", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "moved air forcefully", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "rested", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "ceased work or movement", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "lay", pos: PartOfSpeech::Verb, cat: SemanticCategory::Action, def: "was in a flat horizontal position", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "sailed", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "traveled across water by boat", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "sail", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "travel across water by boat", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "flew", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved through the air", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "fly", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "move through the air", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "climbed", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "ascended using hands and feet", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "climb", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "ascend", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "crossed", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "went from one side to another", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "cross", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "traverse from side to side", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "stayed", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "remained at a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "stay", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "remain at a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "reached", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "arrived at a destination", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "reach", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "arrive at a destination", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "visited", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "went to see a place or person", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "visit", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "go to see a place or person", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "ran", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "moved swiftly on foot", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "run", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "move swiftly on foot", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "left", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "departed from a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "leave", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "depart from a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "explored", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "traveled through an unfamiliar area", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "explore", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "travel through an unfamiliar area", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "enter", pos: PartOfSpeech::MotionVerb, cat: SemanticCategory::Action, def: "go into a place", cluster: Some("motion"), has_visual: false, visual_cat_aligned: false },
        // Common Adjectives
        SeedEntry { word: "cold", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "of low temperature", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "heavy", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "of great weight", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "bright", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "giving out much light", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "dark", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "with little or no light", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "ancient", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "belonging to the distant past", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "quiet", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "making little noise", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "sharp", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "having a keen edge", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "wooden", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "made of wood", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "rusty", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "corroded with rust", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "small", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "of limited size", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "large", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "of considerable size", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "smooth", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "even and regular surface", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "rough", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "uneven surface", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "broken", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "damaged and not in one piece", cluster: None, has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "misty", pos: PartOfSpeech::Adjective, cat: SemanticCategory::Property, def: "filled with mist", cluster: None, has_visual: false, visual_cat_aligned: false },
        // Additional concrete physical objects (visual category aligned) & locations + canonical anchors
        SeedEntry { word: "rope", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "cord of twisted strands", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "box", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "container with flat sides", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "door", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "hinged barrier closing an entrance", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "table", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "piece of furniture with flat top", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "stone", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "hard solid nonmetallic mineral matter", cluster: Some("forest"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "lamp", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "device for giving light", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "cup", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "small bowl-shaped drinking container", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "dog", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "domesticated carnivorous mammal", cluster: None, has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "bird", pos: PartOfSpeech::Noun, cat: SemanticCategory::LivingBeing, def: "warm-blooded feathered vertebrate", cluster: Some("forest"), has_visual: true, visual_cat_aligned: false },
        SeedEntry { word: "boat", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "small vessel propelled on water", cluster: Some("coastal"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "house", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "building for human habitation", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "bridge", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "structure spanning a physical obstacle", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "mountain", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large natural elevation of earth", cluster: Some("forest"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "plain", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large area of flat land", cluster: Some("forest"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "castle", pos: PartOfSpeech::Noun, cat: SemanticCategory::Location, def: "large fortified historic building", cluster: Some("indoor"), has_visual: true, visual_cat_aligned: true },
        SeedEntry { word: "wind", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "perceptible natural movement of air", cluster: Some("coastal"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "tape", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "narrow strip of material for binding", cluster: Some("indoor"), has_visual: false, visual_cat_aligned: false },
        SeedEntry { word: "object", pos: PartOfSpeech::Noun, cat: SemanticCategory::PhysicalObject, def: "a material thing that can be seen and touched", cluster: None, has_visual: false, visual_cat_aligned: true },
        SeedEntry { word: "action", pos: PartOfSpeech::Noun, cat: SemanticCategory::Action, def: "the fact or process of doing something", cluster: None, has_visual: false, visual_cat_aligned: true },
        SeedEntry { word: "property", pos: PartOfSpeech::Noun, cat: SemanticCategory::Property, def: "an attribute, quality, or characteristic", cluster: None, has_visual: false, visual_cat_aligned: true },
    ];

    let mut word_ids: HashMap<&'static str, ConceptId> = HashMap::new();

    for entry in entries {
        let word_basis = deterministic_unit_vec(stable_hash(entry.word.as_bytes()), dim);
        let mut parts: Vec<(&[f32], f32)> = vec![(&word_basis, 0.55)];
        if entry.cat == SemanticCategory::Location {
            parts.push((&loc_anchor, 0.30));
        } else if entry.visual_cat_aligned {
            match entry.cat {
                SemanticCategory::PhysicalObject => parts.push((&phys_anchor, 0.30)),
                SemanticCategory::Action => parts.push((&action_anchor, 0.30)),
                SemanticCategory::Property => parts.push((&prop_anchor, 0.30)),
                _ => {}
            }
        }
        match entry.cluster {
            Some("coastal") => parts.push((&coastal_cluster, 0.45)),
            Some("forest") => parts.push((&forest_cluster, 0.45)),
            Some("indoor") => parts.push((&indoor_cluster, 0.45)),
            Some("motion") => parts.push((&motion_cluster, 0.35)),
            _ => {}
        }
        let emb = blend_unit_vecs(&parts, dim);

        let visual_proto = if entry.has_visual {
            let vis_noise = deterministic_unit_vec(
                stable_hash(format!("visual:{}", entry.word).as_bytes()),
                dim,
            );
            if entry.visual_cat_aligned {
                let cat_vec = match entry.cat {
                    SemanticCategory::Location => &loc_anchor,
                    SemanticCategory::PhysicalObject => &phys_anchor,
                    SemanticCategory::Action => &action_anchor,
                    SemanticCategory::Property => &prop_anchor,
                    _ => &emb,
                };
                Some(blend_unit_vecs(&[(&emb, 0.65), (cat_vec, 0.45), (&vis_noise, 0.10)], dim))
            } else {
                Some(blend_unit_vecs(&[(&emb, 0.92), (&vis_noise, 0.12)], dim))
            }
        } else {
            None
        };

        if let Ok(cid) = mem.insert_concept(
            entry.cat,
            entry.pos,
            Some(entry.def.to_string()),
            emb,
            visual_proto,
            0,
        ) {
            if matches!(
                entry.word,
                "object" | "action" | "property" | "place" | "thing"
            ) {
                if let Some(node) = mem.concepts.get_mut(&cid) {
                    node.is_ontology_root = true;
                }
            }
            mem.bind_lexeme_hebbian(entry.word, LanguageTag::en(), cid, 0.95);
            word_ids.insert(entry.word, cid);
        }
    }

    let link_pairs = [
        ("beach", "ocean", 0.92),
        ("beach", "sand", 0.90),
        ("beach", "water", 0.82),
        ("beach", "sun", 0.76),
        ("beach", "warm", 0.72),
        ("beach", "wave", 0.80),
        ("ocean", "water", 0.90),
        ("ocean", "wave", 0.88),
        ("forest", "tree", 0.92),
        ("forest", "river", 0.75),
        ("river", "water", 0.84),
        ("kitchen", "fridge", 0.88),
        ("traveler", "walked", 0.75),
        ("traveler", "traveled", 0.85),
    ];
    for (a, b, w) in link_pairs {
        if let (Some(&ca), Some(&cb)) = (word_ids.get(a), word_ids.get(b)) {
            mem.add_synapse(ca, cb, w);
        }
    }

    mem
}

// ============================================================================
// Milestone 29a — Attract-Repel Relational Geometry Specialization (R-052/053/057)
// & Gloss-Augmented Contextual Sense Disambiguation (R-054/055/056)
// ============================================================================

/// Hyperparameters for WordNet-grounded Attract-Repel / Counter-Fitting relational geometry
/// specialization with Vector Space Preservation (`Mrkšić et al., NAACL 2016 / TACL 2017`;
/// `Faruqui et al., NAACL 2015`).
#[derive(Debug, Clone)]
pub struct AttractRepelConfig {
    pub iterations: usize,
    pub step_size: f32,
    pub attract_margin: f32,
    pub repel_margin: f32,
    pub similar_weight: f32,
    pub hypernym_weight: f32,
    pub antonym_weight: f32,
    pub indirect_antonym_weight: f32,
    pub vsp_anchor_weight: f32,
    pub min_anchor_cosine: f32,
}

impl Default for AttractRepelConfig {
    fn default() -> Self {
        Self {
            iterations: 20,
            step_size: 0.45,
            attract_margin: 0.88,
            repel_margin: -0.10,
            similar_weight: 1.20,
            hypernym_weight: 0.85,
            antonym_weight: 1.50,
            indirect_antonym_weight: 0.85,
            vsp_anchor_weight: 0.35,
            min_anchor_cosine: 0.55,
        }
    }
}

/// Quantitative audit report returned by [`AssociativeMemory::specialize_relational_geometry`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttractRepelReport {
    pub concepts_updated: usize,
    pub attract_edges: usize,
    pub repel_edges: usize,
    pub mean_similar_cos_before: f32,
    pub mean_similar_cos_after: f32,
    pub mean_antonym_cos_before: f32,
    pub mean_antonym_cos_after: f32,
    pub min_anchor_vsp_cos: f32,
    pub mean_anchor_vsp_cos: f32,
}

/// Configuration for ConceptNet 5 typed PPMI + Randomized Truncated SVD + Orthogonal Procrustes
/// alignment followed by Faruqui/Attract-Repel specialization (`M29b`, `R-062..R-064`).
#[derive(Debug, Clone)]
pub struct SpectralGeometryConfig {
    pub rank: usize,
    pub oversample: usize,
    pub power_iters: usize,
    pub ppmi_alpha: f32,
    pub ppmi_shift: f32,
    pub eigen_power: f32,
    pub spectral_blend: f32,
    pub min_features_per_concept: usize,
    pub attract_repel: AttractRepelConfig,
}

impl Default for SpectralGeometryConfig {
    fn default() -> Self {
        Self {
            rank: 128,
            oversample: 16,
            power_iters: 2,
            ppmi_alpha: 0.75,
            ppmi_shift: 1.5,
            eigen_power: 0.5,
            spectral_blend: 0.60,
            min_features_per_concept: 2,
            attract_repel: AttractRepelConfig {
                iterations: 20,
                vsp_anchor_weight: 0.30,
                min_anchor_cosine: 0.50,
                ..AttractRepelConfig::default()
            },
        }
    }
}

/// Quantitative audit report returned by [`AssociativeMemory::specialize_with_spectral_features`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpectralGeometryReport {
    pub concepts_with_spectral: usize,
    pub unique_features: usize,
    pub nnz_ppmi: usize,
    pub mean_procrustes_cos: f32,
    pub attract_repel: AttractRepelReport,
}

/// Ranked sense candidate produced by [`AssociativeMemory::disambiguate_sense_with_gloss`].
#[derive(Debug, Clone, PartialEq)]
pub struct DisambiguatedSense {
    pub concept_id: ConceptId,
    pub score: f32,
    pub gloss_overlap: f32,
    pub dense_sim: f32,
    pub lexical_prior: f32,
}

/// Outcome of comparing two contextual occurrences of a word via
/// [`AssociativeMemory::compare_contextual_sense`].
#[derive(Debug, Clone, PartialEq)]
pub struct ContextualSenseComparison {
    pub same_sense: bool,
    pub top_sense_a: Option<ConceptId>,
    pub top_sense_b: Option<ConceptId>,
    pub sense_distribution_sim: f32,
    pub context_sim: f32,
    pub combined_score: f32,
    pub multi_sense: bool,
}

fn pos_family_matches(actual: PartOfSpeech, hint: PartOfSpeech) -> bool {
    match hint {
        PartOfSpeech::Noun | PartOfSpeech::ProperNoun => {
            matches!(actual, PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
        }
        PartOfSpeech::Verb | PartOfSpeech::MotionVerb => {
            matches!(actual, PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
        }
        PartOfSpeech::Adjective => actual == PartOfSpeech::Adjective,
        PartOfSpeech::Adverb => actual == PartOfSpeech::Adverb,
        PartOfSpeech::Preposition | PartOfSpeech::SpatialPreposition => {
            matches!(
                actual,
                PartOfSpeech::Preposition | PartOfSpeech::SpatialPreposition
            )
        }
        other => actual == other,
    }
}

fn is_wsd_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "of"
            | "in"
            | "on"
            | "to"
            | "and"
            | "or"
            | "with"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "that"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "this"
            | "these"
            | "those"
            | "for"
            | "by"
            | "as"
            | "from"
            | "at"
            | "into"
            | "onto"
            | "it"
            | "its"
            | "he"
            | "she"
            | "they"
            | "them"
            | "their"
            | "his"
            | "her"
            | "him"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "my"
            | "me"
            | "one"
            | "ones"
            | "some"
            | "any"
            | "all"
            | "such"
            | "other"
            | "than"
            | "then"
            | "very"
            | "also"
            | "just"
            | "only"
            | "more"
            | "most"
            | "much"
            | "many"
            | "have"
            | "has"
            | "had"
            | "having"
            | "do"
            | "does"
            | "did"
            | "doing"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "can"
            | "could"
            | "may"
            | "might"
            | "must"
            | "not"
            | "no"
            | "nor"
            | "but"
            | "if"
            | "about"
            | "over"
            | "after"
            | "before"
            | "between"
            | "through"
            | "during"
            | "under"
            | "up"
            | "down"
            | "out"
            | "off"
            | "there"
            | "here"
            | "when"
            | "where"
            | "while"
            | "how"
            | "what"
            | "usually"
            | "especially"
            | "used"
            | "made"
            | "something"
            | "someone"
            | "person"
            | "thing"
            | "act"
            | "state"
            | "process"
            | "manner"
            | "way"
            | "kind"
            | "type"
            | "form"
            | "part"
            | "de"
            | "da"
            | "das"
            | "dos"
            | "em"
            | "na"
            | "nos"
            | "nas"
            | "um"
            | "uma"
            | "os"
            | "que"
            | "com"
            | "por"
            | "para"
            | "se"
            | "ao"
    )
}

fn is_target_surface_match(tok: &str, target: &str) -> bool {
    if tok == target {
        return true;
    }
    if target.len() >= 3 {
        if let Some(suffix) = tok.strip_prefix(target) {
            if matches!(suffix, "s" | "es" | "ed" | "d" | "ing" | "er" | "ers") {
                return true;
            }
        }
    }
    if target.len() >= 4 && target.ends_with('e') {
        let stem = &target[..target.len() - 1];
        if let Some(suffix) = tok.strip_prefix(stem) {
            if matches!(suffix, "ed" | "ing" | "er" | "ers" | "es") {
                return true;
            }
        }
    }
    false
}

fn wsd_stem_key(tok: &str) -> String {
    let mut s = tok.to_string();
    if s.len() > 5 {
        for suf in ["ingly", "edly", "ness", "ment", "tion", "sion", "able", "ible"] {
            if let Some(base) = s.strip_suffix(suf) {
                if base.len() >= 3 {
                    s = base.to_string();
                    break;
                }
            }
        }
    }
    if s.len() > 4 {
        for suf in ["ies", "ing", "ied", "es", "ed", "ly", "er", "s"] {
            if let Some(base) = s.strip_suffix(suf) {
                if base.len() >= 3 {
                    s = base.to_string();
                    break;
                }
            }
        }
    }
    s
}

fn extract_gloss_content_tokens(text: &str, exclude_target: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        let low = raw.trim_matches('\'').to_lowercase();
        if low.len() < 2 || is_wsd_stopword(&low) || is_target_surface_match(&low, exclude_target) {
            continue;
        }
        if !out.contains(&low) {
            out.push(low);
        }
    }
    out
}

/// Ensures unit vector `cand` stays at least `min_cos` cosine-aligned with unit `anchor`
/// by exact orthogonal projection clamping when needed.
fn enforce_vsp_cosine_floor(cand: &[f32], anchor: &[f32], min_cos: f32) -> Vec<f32> {
    let clamped_min = min_cos.clamp(-1.0, 0.9999);
    let c = cosine_similarity(cand, anchor);
    if c >= clamped_min {
        return cand.to_vec();
    }
    let dim = cand.len().min(anchor.len());
    // Decompose cand = c * anchor + perp, then reconstruct clamped_min * anchor + sqrt(1 - min^2) * perp_unit.
    let mut perp = vec![0.0f32; dim];
    let mut perp_sq = 0.0f32;
    for k in 0..dim {
        let p = cand[k] - c * anchor[k];
        perp[k] = p;
        perp_sq += p * p;
    }
    let perp_norm = perp_sq.sqrt();
    if perp_norm <= 1e-6 {
        return anchor.to_vec();
    }
    let sin_max = (1.0 - clamped_min * clamped_min).max(0.0).sqrt();
    let scale = sin_max / perp_norm;
    let mut out = vec![0.0f32; dim];
    for k in 0..dim {
        out[k] = clamped_min * anchor[k] + scale * perp[k];
    }
    l2_normalize(&out)
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// In-place Modified Gram-Schmidt column orthonormalization of a row-major `rows x cols` matrix.
fn modified_gram_schmidt(mat: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0f64;
            for i in 0..rows {
                dot += mat[i * cols + prev] * mat[i * cols + j];
            }
            for i in 0..rows {
                mat[i * cols + j] -= dot * mat[i * cols + prev];
            }
        }
        let mut norm_sq = 0.0f64;
        for i in 0..rows {
            let v = mat[i * cols + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for i in 0..rows {
                mat[i * cols + j] *= inv;
            }
        } else {
            for i in 0..rows {
                mat[i * cols + j] = 0.0;
            }
        }
    }
}

/// Cyclic Jacobi eigendecomposition of a small symmetric `n x n` matrix `a` (row-major).
/// Returns `(eigenvalues_desc, eigenvectors_cols_row_major)` where column `j` of `v` is the
/// unit eigenvector for `eigenvalues[j]`.
fn cyclic_jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 60usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-11 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= 1e-10 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals.push(a[old_col * n + old_col]);
        for row in 0..n {
            evecs[row * n + new_col] = v[row * n + old_col];
        }
    }
    (evals, evecs)
}

fn is_phrasal_verb_particle(tok: &str) -> bool {
    matches!(
        tok,
        "on" | "off"
            | "out"
            | "up"
            | "down"
            | "over"
            | "into"
            | "away"
            | "back"
            | "through"
            | "around"
            | "in"
            | "by"
            | "for"
            | "with"
            | "to"
            | "at"
            | "about"
            | "apart"
            | "aside"
            | "forward"
            | "together"
    )
}

type MaskedContextProfile<'a> = (
    Vec<(ConceptId, f32, &'a [f32], Vec<String>)>,
    Vec<(String, f32)>,
    Vec<f32>,
);

impl AssociativeMemory {
    /// Refines grounded WordNet concept embeddings in place via Attract-Repel / Counter-Fitting
    /// Preservation (`VSP`).
    ///
    /// - Pulls `Similar` (`&`/`$`) and degree-damped `Hypernym` (`@`/`~`) neighbors closer.
    /// - Pushes direct `Antonym` (`!`) and 2-hop indirect antonyms (`Similar -> Antonym <- Similar`)
    ///   apart below `repel_margin`.
    /// - Anchors every updated concept to its original `DefinitionProjector` vector (`>= min_anchor_cosine`)
    ///   so multimodal encoders, `WorkspaceModel`, and `SleepRetentionGate` remain manifold-compatible.
    pub fn specialize_relational_geometry(&mut self, cfg: &AttractRepelConfig) -> AttractRepelReport {
        let orig_data = self.embedding_data.clone();
        self.specialize_relational_geometry_with_anchors(&orig_data, cfg)
    }

    /// Combines ConceptNet 5 / WordNet typed sparse context features via smoothed shifted PPMI
    /// (`Levy, Goldberg & Dagan, TACL 2015`, `Speer, Chin & Havasi, AAAI 2017`), Halko-Martinsson-Tropp
    /// Randomized Truncated SVD (`2011`), exact Orthogonal Procrustes alignment into `neuroaxis`'s `512d`
    /// manifold (`Schönemann 1966`), and Faruqui/Attract-Repel specialization anchored to true
    /// `DefinitionProjector` vectors (`anchor_overrides` when provided).
    pub fn specialize_with_spectral_features(
        &mut self,
        raw_features: &[(ConceptId, u32, f32)],
        anchor_overrides: Option<&HashMap<ConceptId, Vec<f32>>>,
        cfg: &SpectralGeometryConfig,
    ) -> SpectralGeometryReport {
        let dim = self.dim;
        let num_rows = self.concept_order.len();
        if dim == 0 || num_rows == 0 {
            return SpectralGeometryReport::default();
        }

        // Step A: Snapshot true anchor vectors (`E_0`), applying optional exact DefinitionProjector overrides.
        let mut orig_data = self.embedding_data.clone();
        if let Some(overrides) = anchor_overrides {
            for (row, &cid) in self.concept_order.iter().enumerate() {
                if let Some(vec) = overrides.get(&cid) {
                    if vec.len() == dim && l2_norm(vec) > 1e-4 {
                        let norm = l2_normalize(vec);
                        orig_data[row * dim..(row + 1) * dim].copy_from_slice(&norm);
                    }
                }
            }
        }

        // Reset eligible grounded rows to their true anchor before spectral blending so repeated runs are idempotent.
        let mut eligible = vec![false; num_rows];
        for (row, &cid) in self.concept_order.iter().enumerate() {
            if cid.0 == 0 || self.is_quarantined(cid) {
                continue;
            }
            let Some(node) = self.concepts.get(&cid) else {
                continue;
            };
            if node.provisional || node.nameless || node.synset_key.is_none() {
                continue;
            }
            let anchor = &orig_data[row * dim..(row + 1) * dim];
            if l2_norm(anchor) > 1e-4 {
                eligible[row] = true;
                self.embedding_data[row * dim..(row + 1) * dim].copy_from_slice(anchor);
            }
        }

        // Step B: Aggregate sparse (row, feature_id) weights & compute smoothed shifted PPMI.
        let mut row_feat_map: HashMap<usize, HashMap<u32, f32>> = HashMap::new();
        for &(cid, fid, w) in raw_features {
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            let canon = self.canonical_id(cid);
            let Some(&row) = self.concept_to_row.get(&canon) else {
                continue;
            };
            if row >= num_rows || !eligible[row] {
                continue;
            }
            *row_feat_map.entry(row).or_default().entry(fid).or_insert(0.0) += w;
        }

        let mut feat_df: HashMap<u32, usize> = HashMap::new();
        for fdict in row_feat_map.values() {
            for &fid in fdict.keys() {
                *feat_df.entry(fid).or_insert(0) += 1;
            }
        }
        let max_df = (row_feat_map.len() / 4).max(16);
        let mut feat_to_col: HashMap<u32, usize> = HashMap::new();
        let mut sorted_fids: Vec<u32> = feat_df
            .iter()
            .filter_map(|(&fid, &df)| (df >= 2 && df <= max_df).then_some(fid))
            .collect();
        sorted_fids.sort_unstable();
        for (col, fid) in sorted_fids.into_iter().enumerate() {
            feat_to_col.insert(fid, col);
        }
        let num_cols = feat_to_col.len();

        let mut active_rows: Vec<usize> = row_feat_map.keys().copied().collect();
        active_rows.sort_unstable();

        let mut sparse_rows: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut col_sums = vec![0.0f64; num_cols];
        let mut row_sums = Vec::new();

        for row in active_rows {
            let Some(fdict) = row_feat_map.get(&row) else {
                continue;
            };
            let mut entries: Vec<(usize, f32)> = fdict
                .iter()
                .filter_map(|(&fid, &w)| feat_to_col.get(&fid).map(|&c| (c, w)))
                .collect();
            if entries.len() < cfg.min_features_per_concept {
                continue;
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            let mut rsum = 0.0f64;
            for &(c, w) in &entries {
                rsum += w as f64;
                col_sums[c] += w as f64;
            }
            if rsum > 1e-9 {
                row_sums.push(rsum);
                sparse_rows.push((row, entries));
            }
        }

        let mut report = SpectralGeometryReport {
            unique_features: num_cols,
            ..SpectralGeometryReport::default()
        };

        if sparse_rows.len() >= 4 && num_cols >= 4 && cfg.rank >= 2 {
            let alpha = cfg.ppmi_alpha.clamp(0.1, 1.0) as f64;
            let shift_ln = cfg.ppmi_shift.max(1.0).ln() as f64;
            let col_smoothed: Vec<f64> = col_sums.iter().map(|&s| s.powf(alpha)).collect();
            let total_smoothed: f64 = col_smoothed.iter().sum::<f64>().max(1e-9);

            let mut ppmi_rows: Vec<(usize, Vec<(usize, f32)>)> =
                Vec::with_capacity(sparse_rows.len());
            let mut nnz_ppmi = 0usize;
            for ((row, entries), rsum) in sparse_rows.into_iter().zip(row_sums) {
                let mut prow: Vec<(usize, f32)> = Vec::with_capacity(entries.len());
                let mut norm_sq = 0.0f64;
                for (c, w) in entries {
                    let denom = rsum * col_smoothed[c];
                    if denom <= 1e-12 {
                        continue;
                    }
                    let val = ((w as f64) * total_smoothed / denom).ln() - shift_ln;
                    if val > 0.0 && val.is_finite() {
                        let vf = val as f32;
                        norm_sq += (vf as f64) * (vf as f64);
                        prow.push((c, vf));
                    }
                }
                let norm = norm_sq.sqrt();
                if prow.len() >= cfg.min_features_per_concept && norm > 1e-9 {
                    let inv = (1.0 / norm) as f32;
                    for &mut (_, ref mut v) in &mut prow {
                        *v *= inv;
                    }
                    nnz_ppmi += prow.len();
                    ppmi_rows.push((row, prow));
                }
            }
            report.nnz_ppmi = nnz_ppmi;

            let n_act = ppmi_rows.len();
            if n_act >= 4 {
                // Step C: Halko-Martinsson-Tropp (2011) Randomized Truncated SVD.
                let target_rank = cfg.rank.min(n_act).min(num_cols).min(dim);
                let k = (target_rank + cfg.oversample).min(n_act).min(num_cols);
                let inv_sqrt_k = 1.0 / (k as f64).sqrt();

                let mut rng = 0x517c_c1b7_2722_0a95u64 ^ ((n_act as u64) << 17) ^ (num_cols as u64);
                let mut omega = vec![0.0f64; num_cols * k];
                for val in &mut omega {
                    let bit = splitmix64_next(&mut rng) & 1;
                    *val = if bit == 0 { inv_sqrt_k } else { -inv_sqrt_k };
                }

                // Y = A * Omega (n_act x k)
                let mut q_mat = vec![0.0f64; n_act * k];
                for (i, (_, entries)) in ppmi_rows.iter().enumerate() {
                    let q_row = &mut q_mat[i * k..(i + 1) * k];
                    for &(c, w) in entries {
                        let wf = w as f64;
                        let o_row = &omega[c * k..(c + 1) * k];
                        for t in 0..k {
                            q_row[t] += wf * o_row[t];
                        }
                    }
                }
                modified_gram_schmidt(&mut q_mat, n_act, k);

                let mut z_mat = vec![0.0f64; num_cols * k];
                for _ in 0..cfg.power_iters {
                    z_mat.fill(0.0);
                    for (i, (_, entries)) in ppmi_rows.iter().enumerate() {
                        let q_row = &q_mat[i * k..(i + 1) * k];
                        for &(c, w) in entries {
                            let wf = w as f64;
                            let z_row = &mut z_mat[c * k..(c + 1) * k];
                            for t in 0..k {
                                z_row[t] += wf * q_row[t];
                            }
                        }
                    }
                    q_mat.fill(0.0);
                    for (i, (_, entries)) in ppmi_rows.iter().enumerate() {
                        let q_row = &mut q_mat[i * k..(i + 1) * k];
                        for &(c, w) in entries {
                            let wf = w as f64;
                            let z_row = &z_mat[c * k..(c + 1) * k];
                            for t in 0..k {
                                q_row[t] += wf * z_row[t];
                            }
                        }
                    }
                    modified_gram_schmidt(&mut q_mat, n_act, k);
                }

                // B^T = A^T * Q (num_cols x k) -> G = B B^T = (B^T)^T (B^T) (k x k)
                z_mat.fill(0.0);
                for (i, (_, entries)) in ppmi_rows.iter().enumerate() {
                    let q_row = &q_mat[i * k..(i + 1) * k];
                    for &(c, w) in entries {
                        let wf = w as f64;
                        let z_row = &mut z_mat[c * k..(c + 1) * k];
                        for t in 0..k {
                            z_row[t] += wf * q_row[t];
                        }
                    }
                }
                let mut gram = vec![0.0f64; k * k];
                for c in 0..num_cols {
                    let z_row = &z_mat[c * k..(c + 1) * k];
                    for p in 0..k {
                        let zp = z_row[p];
                        if zp == 0.0 {
                            continue;
                        }
                        for q in p..k {
                            gram[p * k + q] += zp * z_row[q];
                        }
                    }
                }
                for p in 0..k {
                    for q in (p + 1)..k {
                        gram[q * k + p] = gram[p * k + q];
                    }
                }

                let (evals, evecs) = cyclic_jacobi_symmetric_eigen(&gram, k);
                let mut r_eff = 0usize;
                for &ev in evals.iter().take(target_rank) {
                    if ev > 1e-8 {
                        r_eff += 1;
                    }
                }

                if r_eff >= 2 {
                    let eig_pow = cfg.eigen_power.clamp(0.0, 1.0) as f64;
                    let sig_weights: Vec<f64> = evals[..r_eff]
                        .iter()
                        .map(|&ev| ev.sqrt().powf(eig_pow))
                        .collect();

                    // Form U (n_act x r_eff), row-L2-normalized.
                    let mut u_mat = vec![0.0f64; n_act * r_eff];
                    for i in 0..n_act {
                        let q_row = &q_mat[i * k..(i + 1) * k];
                        let u_row = &mut u_mat[i * r_eff..(i + 1) * r_eff];
                        let mut nsq = 0.0f64;
                        for j in 0..r_eff {
                            let mut s = 0.0f64;
                            for t in 0..k {
                                s += q_row[t] * evecs[t * k + j];
                            }
                            let val = s * sig_weights[j];
                            u_row[j] = val;
                            nsq += val * val;
                        }
                        let norm = nsq.sqrt();
                        if norm > 1e-12 {
                            let inv = 1.0 / norm;
                            for val in u_row.iter_mut() {
                                *val *= inv;
                            }
                        }
                    }

                    // Step D: Exact Orthogonal Procrustes Alignment W_orth = P Q^T (r_eff x dim)
                    // maximizing tr(W_orth^T U^T E_0) with W_orth W_orth^T = I_{r_eff} (exact isometry).
                    let mut cross = vec![0.0f64; r_eff * dim];
                    for (i, &(row, _)) in ppmi_rows.iter().enumerate() {
                        let u_row = &u_mat[i * r_eff..(i + 1) * r_eff];
                        let e_row = &orig_data[row * dim..(row + 1) * dim];
                        for a in 0..r_eff {
                            let ua = u_row[a];
                            if ua == 0.0 {
                                continue;
                            }
                            let c_row = &mut cross[a * dim..(a + 1) * dim];
                            for d_idx in 0..dim {
                                c_row[d_idx] += ua * (e_row[d_idx] as f64);
                            }
                        }
                    }

                    let mut s_mat = vec![0.0f64; r_eff * r_eff];
                    for a in 0..r_eff {
                        let ca = &cross[a * dim..(a + 1) * dim];
                        for b in a..r_eff {
                            let cb = &cross[b * dim..(b + 1) * dim];
                            let mut dot = 0.0f64;
                            for d_idx in 0..dim {
                                dot += ca[d_idx] * cb[d_idx];
                            }
                            s_mat[a * r_eff + b] = dot;
                            s_mat[b * r_eff + a] = dot;
                        }
                    }

                    let (s_evals, p_vecs) = cyclic_jacobi_symmetric_eigen(&s_mat, r_eff);
                    let mut q_rows = vec![0.0f64; r_eff * dim];
                    for j in 0..r_eff {
                        if s_evals[j] <= 1e-10 {
                            continue;
                        }
                        let inv_sig = 1.0 / s_evals[j].sqrt();
                        let qr = &mut q_rows[j * dim..(j + 1) * dim];
                        for a in 0..r_eff {
                            let paj = p_vecs[a * r_eff + j] * inv_sig;
                            let ca = &cross[a * dim..(a + 1) * dim];
                            for d_idx in 0..dim {
                                qr[d_idx] += paj * ca[d_idx];
                            }
                        }
                    }

                    let mut w_orth = vec![0.0f64; r_eff * dim];
                    for a in 0..r_eff {
                        let wa = &mut w_orth[a * dim..(a + 1) * dim];
                        for j in 0..r_eff {
                            if s_evals[j] <= 1e-10 {
                                continue;
                            }
                            let paj = p_vecs[a * r_eff + j];
                            let qr = &q_rows[j * dim..(j + 1) * dim];
                            for d_idx in 0..dim {
                                wa[d_idx] += paj * qr[d_idx];
                            }
                        }
                    }

                    // Blend aligned spectral vectors with orig_data and enforce VSP floor.
                    let blend = cfg.spectral_blend.clamp(0.0, 0.95);
                    let mut existing_dirty: HashSet<usize> =
                        self.dirty_embedding_rows.iter().copied().collect();
                    let mut proj = vec![0.0f32; dim];
                    let mut blended = vec![0.0f32; dim];
                    let mut sum_proc_cos = 0.0f64;

                    for (i, &(row, _)) in ppmi_rows.iter().enumerate() {
                        let u_row = &u_mat[i * r_eff..(i + 1) * r_eff];
                        proj.fill(0.0);
                        for a in 0..r_eff {
                            let ua = u_row[a] as f32;
                            if ua == 0.0 {
                                continue;
                            }
                            let wa = &w_orth[a * dim..(a + 1) * dim];
                            for d_idx in 0..dim {
                                proj[d_idx] += ua * (wa[d_idx] as f32);
                            }
                        }
                        if l2_norm(&proj) <= 1e-5 {
                            continue;
                        }
                        let proj_unit = l2_normalize(&proj);
                        let orig_i = &orig_data[row * dim..(row + 1) * dim];
                        sum_proc_cos += cosine_similarity(&proj_unit, orig_i) as f64;
                        for d_idx in 0..dim {
                            blended[d_idx] = (1.0 - blend) * orig_i[d_idx] + blend * proj_unit[d_idx];
                        }
                        let blended_unit = l2_normalize(&blended);
                        let vsp_safe = enforce_vsp_cosine_floor(
                            &blended_unit,
                            orig_i,
                            cfg.attract_repel.min_anchor_cosine,
                        );
                        self.embedding_data[row * dim..(row + 1) * dim].copy_from_slice(&vsp_safe);
                        if existing_dirty.insert(row) {
                            self.dirty_embedding_rows.push(row);
                        }
                        if let Some(&cid) = self.concept_order.get(row) {
                            self.change_tracker.dirty_concepts.insert(cid);
                        }
                        report.concepts_with_spectral += 1;
                    }
                    if report.concepts_with_spectral > 0 {
                        report.mean_procrustes_cos =
                            (sum_proc_cos / report.concepts_with_spectral as f64) as f32;
                    }
                }
            }
        }

        // Step E: Faruqui Retrofitting + Mrkšić Attract-Repel strictly anchored to orig_data (`E_0`).
        report.attract_repel =
            self.specialize_relational_geometry_with_anchors(&orig_data, &cfg.attract_repel);
        report
    }

    fn specialize_relational_geometry_with_anchors(
        &mut self,
        orig_data: &[f32],
        cfg: &AttractRepelConfig,
    ) -> AttractRepelReport {
        if self.dim == 0 || cfg.iterations == 0 {
            return AttractRepelReport::default();
        }
        let dim = self.dim;
        let num_rows = self.concept_order.len();
        if num_rows == 0 || orig_data.len() < num_rows * dim {
            return AttractRepelReport::default();
        }

        // 1. Identify eligible grounded WordNet concept rows.
        let mut eligible = vec![false; num_rows];
        for (row, &cid) in self.concept_order.iter().enumerate() {
            if cid.0 == 0 || self.is_quarantined(cid) {
                continue;
            }
            let Some(node) = self.concepts.get(&cid) else {
                continue;
            };
            if node.provisional || node.nameless || node.synset_key.is_none() {
                continue;
            }
            if let Some(emb) = self.embedding_row(row) {
                if emb.len() == dim && l2_norm(emb) > 1e-4 {
                    eligible[row] = true;
                }
            }
        }

        // 2. Collect symmetric Similar, Hypernym, and Antonym edges from confirmed Dictionary/HumanDirect relations.
        let mut similar_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut hypernym_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut directed_hypernyms: Vec<(usize, usize)> = Vec::new();
        let mut hyp_parents: Vec<Vec<usize>> = vec![Vec::new(); num_rows];
        let mut antonym_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut hyp_degree = vec![0usize; num_rows];

        for rel in &self.relations {
            if !rel.is_confirmed()
                || !matches!(
                    rel.source,
                    RelationSource::Dictionary | RelationSource::HumanDirect
                )
            {
                continue;
            }
            let s = self.canonical_id(rel.subject);
            let t = self.canonical_id(rel.target);
            if s == t {
                continue;
            }
            let (Some(&rs), Some(&rt)) = (self.concept_to_row.get(&s), self.concept_to_row.get(&t))
            else {
                continue;
            };
            if rs >= num_rows || rt >= num_rows || !eligible[rs] || !eligible[rt] {
                continue;
            }
            let pair = if rs < rt { (rs, rt) } else { (rt, rs) };
            match rel.relation {
                SemanticRelationKind::Similar => {
                    similar_pairs.insert(pair);
                }
                SemanticRelationKind::Hypernym => {
                    if hypernym_pairs.insert(pair) {
                        hyp_degree[rs] += 1;
                        hyp_degree[rt] += 1;
                        directed_hypernyms.push((rs, rt));
                        hyp_parents[rs].push(rt);
                    }
                }
                SemanticRelationKind::Antonym => {
                    antonym_pairs.insert(pair);
                }
                _ => {}
            }
        }

        // Compute upward taxonomic depth (distance to root, capped at 16) so ultra-shallow roots
        // (`entity`, `physical_entity`, `abstraction`, `act`) do not collapse unrelated subtrees.
        let mut hyp_depth = vec![0u8; num_rows];
        for r in 0..num_rows {
            if !eligible[r] || hyp_parents[r].is_empty() {
                continue;
            }
            let mut max_d = 0u8;
            let mut frontier = vec![(r, 0u8)];
            let mut visited: HashSet<usize> = HashSet::new();
            visited.insert(r);
            while let Some((u, d)) = frontier.pop() {
                if d > max_d {
                    max_d = d;
                }
                if d >= 16 {
                    continue;
                }
                for &p in &hyp_parents[u] {
                    if visited.insert(p) {
                        frontier.push((p, d + 1));
                    }
                }
            }
            hyp_depth[r] = max_d;
        }

        // Explicit direct antonyms override any taxonomic pull.
        for &p in &antonym_pairs {
            similar_pairs.remove(&p);
            hypernym_pairs.remove(&p);
        }

        // 3. Build Similar adjacency to derive 2-hop indirect antonyms (`u --Sim--> h1 --Ant--> h2 <--Sim-- v`).
        let mut sim_adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(u, v) in &similar_pairs {
            sim_adj.entry(u).or_default().push(v);
            sim_adj.entry(v).or_default().push(u);
        }
        let mut indirect_antonyms: HashSet<(usize, usize)> = HashSet::new();
        if cfg.indirect_antonym_weight > 0.0 {
            let mut per_node_indirect: HashMap<usize, usize> = HashMap::new();
            let mut sorted_ants: Vec<(usize, usize)> = antonym_pairs.iter().copied().collect();
            sorted_ants.sort();
            for (h1, h2) in sorted_ants {
                let mut g1 = vec![h1];
                if let Some(nbrs) = sim_adj.get(&h1) {
                    g1.extend(nbrs.iter().copied().take(8));
                }
                let mut g2 = vec![h2];
                if let Some(nbrs) = sim_adj.get(&h2) {
                    g2.extend(nbrs.iter().copied().take(8));
                }
                for &u in &g1 {
                    for &v in &g2 {
                        if u == v {
                            continue;
                        }
                        let pair = if u < v { (u, v) } else { (v, u) };
                        if antonym_pairs.contains(&pair)
                            || similar_pairs.contains(&pair)
                            || hypernym_pairs.contains(&pair)
                        {
                            continue;
                        }
                        let cu = *per_node_indirect.get(&u).unwrap_or(&0);
                        let cv = *per_node_indirect.get(&v).unwrap_or(&0);
                        if cu < 24 && cv < 24 && indirect_antonyms.insert(pair) {
                            *per_node_indirect.entry(u).or_insert(0) += 1;
                            *per_node_indirect.entry(v).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // 4. Assemble weighted attract & repel adjacency lists.
        let mut attract_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_rows];
        let mut repel_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_rows];

        for &(u, v) in &similar_pairs {
            attract_adj[u].push((v, cfg.similar_weight));
            attract_adj[v].push((u, cfg.similar_weight));
        }
        for &(child, parent) in &directed_hypernyms {
            let pair = if child < parent {
                (child, parent)
            } else {
                (parent, child)
            };
            if !hypernym_pairs.contains(&pair) || similar_pairs.contains(&pair) {
                continue;
            }
            // Skip ultra-shallow mega-hubs (`entity`, `abstraction`, `act`) so unrelated subtrees stay separated.
            if hyp_depth[parent] <= 1 || hyp_degree[parent] > 80 {
                continue;
            }
            let depth_spec = hyp_depth[parent] as f32 / (hyp_depth[parent] as f32 + 2.0);
            let w = cfg.hypernym_weight * depth_spec / (1.0 + (hyp_degree[parent] as f32).sqrt());
            attract_adj[child].push((parent, w));
            attract_adj[parent].push((child, w));
        }
        for &(u, v) in &antonym_pairs {
            repel_adj[u].push((v, cfg.antonym_weight));
            repel_adj[v].push((u, cfg.antonym_weight));
        }
        for &(u, v) in &indirect_antonyms {
            repel_adj[u].push((v, cfg.indirect_antonym_weight));
            repel_adj[v].push((u, cfg.indirect_antonym_weight));
        }

        let active_rows: Vec<usize> = (0..num_rows)
            .filter(|&r| eligible[r] && (!attract_adj[r].is_empty() || !repel_adj[r].is_empty()))
            .collect();
        if active_rows.is_empty() {
            return AttractRepelReport::default();
        }

        // 5. Use caller-provided anchor embeddings for VSP and measure before-metrics.
        let mut cur_data = self.embedding_data.clone();
        let mut next_data = self.embedding_data.clone();

        let mean_pair_cos = |data: &[f32], pairs: &HashSet<(usize, usize)>| -> f32 {
            if pairs.is_empty() {
                return 0.0;
            }
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for &(u, v) in pairs {
                let eu = &data[u * dim..(u + 1) * dim];
                let ev = &data[v * dim..(v + 1) * dim];
                sum += cosine_similarity(eu, ev) as f64;
                cnt += 1;
            }
            if cnt == 0 {
                0.0
            } else {
                (sum / cnt as f64) as f32
            }
        };

        let mean_similar_cos_before = mean_pair_cos(&cur_data, &similar_pairs);
        let mean_antonym_cos_before = mean_pair_cos(&cur_data, &antonym_pairs);

        // 6. Run Faruqui (NAACL 2015, R-057) normalized retrofitting + Mrkšić (2016/2017, R-052/053)
        //    Attract-Repel antonym hinge updates with exact VSP cosine floor.
        let mut att_vec = vec![0.0f32; dim];
        let mut cand = vec![0.0f32; dim];
        let alpha = cfg.vsp_anchor_weight.clamp(0.05, 0.95);
        for _ in 0..cfg.iterations {
            for &r in &active_rows {
                let rs = r * dim;
                let qi = &cur_data[rs..rs + dim];
                let orig_i = &orig_data[rs..rs + dim];
                att_vec.fill(0.0);
                let mut att_w = 0.0f32;

                for &(j, w) in &attract_adj[r] {
                    let qj = &cur_data[j * dim..(j + 1) * dim];
                    let c = cosine_similarity(qi, qj);
                    if c < cfg.attract_margin {
                        att_w += w;
                        for k in 0..dim {
                            att_vec[k] += w * qj[k];
                        }
                    }
                }

                if att_w > 1e-6 {
                    let inv_att = 1.0 / att_w;
                    for k in 0..dim {
                        cand[k] = alpha * orig_i[k] + (1.0 - alpha) * (att_vec[k] * inv_att);
                    }
                } else {
                    cand.copy_from_slice(qi);
                }

                if !repel_adj[r].is_empty() {
                    let cand_unit = l2_normalize(&cand);
                    for &(j, w) in &repel_adj[r] {
                        let qj = &cur_data[j * dim..(j + 1) * dim];
                        let c = cosine_similarity(&cand_unit, qj);
                        if c > cfg.repel_margin {
                            let scale = cfg.step_size * w * (c - cfg.repel_margin);
                            for k in 0..dim {
                                cand[k] -= scale * qj[k];
                            }
                        }
                    }
                }

                let norm_cand = l2_normalize(&cand);
                let vsp_safe = enforce_vsp_cosine_floor(&norm_cand, orig_i, cfg.min_anchor_cosine);
                next_data[rs..rs + dim].copy_from_slice(&vsp_safe);
            }
            for &r in &active_rows {
                let rs = r * dim;
                cur_data[rs..rs + dim].copy_from_slice(&next_data[rs..rs + dim]);
            }
        }

        // 7. Write back updated embeddings and mark dirty rows in O(N).
        let mean_similar_cos_after = mean_pair_cos(&cur_data, &similar_pairs);
        let mean_antonym_cos_after = mean_pair_cos(&cur_data, &antonym_pairs);

        let mut existing_dirty: HashSet<usize> = self.dirty_embedding_rows.iter().copied().collect();
        let mut min_vsp = 1.0f32;
        let mut sum_vsp = 0.0f64;

        for &r in &active_rows {
            let rs = r * dim;
            let orig_i = &orig_data[rs..rs + dim];
            let new_i = &cur_data[rs..rs + dim];
            let vsp_c = cosine_similarity(new_i, orig_i);
            min_vsp = min_vsp.min(vsp_c);
            sum_vsp += vsp_c as f64;
            self.embedding_data[rs..rs + dim].copy_from_slice(new_i);
            if existing_dirty.insert(r) {
                self.dirty_embedding_rows.push(r);
            }
            if let Some(&cid) = self.concept_order.get(r) {
                self.change_tracker.dirty_concepts.insert(cid);
            }
        }

        AttractRepelReport {
            concepts_updated: active_rows.len(),
            attract_edges: similar_pairs.len() + hypernym_pairs.len(),
            repel_edges: antonym_pairs.len() + indirect_antonyms.len(),
            mean_similar_cos_before,
            mean_similar_cos_after,
            mean_antonym_cos_before,
            mean_antonym_cos_after,
            min_anchor_vsp_cos: min_vsp,
            mean_anchor_vsp_cos: (sum_vsp / active_rows.len() as f64) as f32,
        }
    }

    fn synapse_degree(&self, cid: ConceptId) -> usize {
        self.concept_to_row
            .get(&cid)
            .and_then(|&row| self.synapses.get(row))
            .map(Vec::len)
            .unwrap_or(0)
    }

    fn concept_graph_degree(&self, cid: ConceptId) -> usize {
        let rel_deg = self
            .relations_by_subject
            .get(&self.canonical_id(cid))
            .map(Vec::len)
            .unwrap_or(0);
        self.synapse_degree(cid) + rel_deg
    }

    /// Deterministic empirical mean pairwise cosine between unrelated grounded concepts in `self`
    /// (64 stride-sampled pairs, `< 0.02 ms`, zero dataset dependence). Automatically adapts
    /// contextual similarity baselines to both isotropic (ConceptNet PPMI-SVD) and anisotropic
    /// (`DefinitionProjector`) embedding manifolds.
    fn empirical_background_cosine(&self) -> f32 {
        let n = self.concept_order.len();
        if n < 4 || self.dim == 0 {
            return 0.0;
        }
        let samples = 64usize.min(n / 2);
        let stride = (n / samples).max(1);
        let half = (n / 2).max(1);
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for s in 0..samples {
            let i = (s * stride) % n;
            let j = (i + half + s * 7) % n;
            if i == j {
                continue;
            }
            let ci = self.concept_order[i];
            let cj = self.concept_order[j];
            if self.is_quarantined(ci) || self.is_quarantined(cj) {
                continue;
            }
            if let (Some(ei), Some(ej)) = (self.concept_embedding(ci), self.concept_embedding(cj)) {
                sum += cosine_similarity(ei, ej);
                cnt += 1;
            }
        }
        if cnt > 0 {
            (sum / cnt as f32).clamp(-0.2, 0.7)
        } else {
            0.0
        }
    }

    /// Resolves `context_tokens` (excluding `exclude_target` & stopwords) into IDF- and
    /// positional-distance-weighted concept records `(cid, weight, emb_slice, gloss_stem_set)`
    /// and a blended `512d` vector (`Navigli 2009`, `Yarowsky 1995`).
    fn build_masked_context_profile<'a>(
        &'a self,
        lang: &LanguageTag,
        exclude_target: &str,
        context_tokens: &[String],
        target_idx: Option<usize>,
    ) -> MaskedContextProfile<'a> {
        let mut cleaned_tokens: Vec<(String, f32)> = Vec::new();
        for (idx, raw) in context_tokens.iter().enumerate() {
            if target_idx == Some(idx) {
                continue;
            }
            let pos_w = match target_idx {
                Some(tidx) => {
                    let dist = idx.abs_diff(tidx).max(1);
                    1.0 / (1.0 + 0.35 * (dist.saturating_sub(1) as f32))
                }
                None => 1.0,
            };
            let low = normalize_token(raw);
            if low.len() < 2
                || is_wsd_stopword(&low)
                || (target_idx.is_none() && is_target_surface_match(&low, exclude_target))
            {
                continue;
            }
            if let Some(ex) = cleaned_tokens.iter_mut().find(|(t, _)| *t == low) {
                ex.1 = ex.1.max(pos_w);
            } else {
                cleaned_tokens.push((low, pos_w));
            }
        }

        let mut resolved = Vec::new();
        let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
        for (tok, pos_w) in &cleaned_tokens {
            let mut hits = self.resolve_lexeme(lang, tok);
            if hits.is_empty() {
                let stem = wsd_stem_key(tok);
                if stem != *tok {
                    hits = self.resolve_lexeme(lang, &stem);
                }
            }
            let best = hits
                .into_iter()
                .map(|(cid, _)| self.canonical_id(cid))
                .find(|&cid| !self.is_quarantined(cid) && self.concept_embedding(cid).is_some());
            if let Some(w_cid) = best {
                if let Some(emb) = self.concept_embedding(w_cid) {
                    let deg = self.concept_graph_degree(w_cid);
                    let idf = 1.0 / (1.0 + (1.0 + deg as f32).ln());
                    let total_w = idf * *pos_w;
                    let mut gloss_stems = self
                        .concepts
                        .get(&w_cid)
                        .and_then(|n| n.definition.as_deref())
                        .map(|def| {
                            extract_gloss_content_tokens(def, exclude_target)
                                .into_iter()
                                .map(|t| wsd_stem_key(&t))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    let mut rel_added = 0usize;
                    for (rk, tgt, _) in self.relations_for(w_cid) {
                        if rk == SemanticRelationKind::Antonym {
                            continue;
                        }
                        if rel_added >= 5 {
                            break;
                        }
                        let tc = self.canonical_id(tgt);
                        if let Some(lbl) = self.canonical_label(tc, lang) {
                            for t in extract_gloss_content_tokens(lbl, exclude_target) {
                                gloss_stems.push(wsd_stem_key(&t));
                            }
                        }
                        if matches!(
                            rk,
                            SemanticRelationKind::Hypernym | SemanticRelationKind::Similar
                        ) {
                            if let Some(def) = self
                                .concepts
                                .get(&tc)
                                .and_then(|n| n.definition.as_deref())
                            {
                                for t in extract_gloss_content_tokens(def, exclude_target)
                                    .into_iter()
                                    .take(8)
                                {
                                    gloss_stems.push(wsd_stem_key(&t));
                                }
                            }
                        }
                        rel_added += 1;
                    }
                    vec_parts.push((emb, total_w));
                    resolved.push((w_cid, total_w, emb, gloss_stems));
                }
            }
        }

        let ctx_vec = if vec_parts.is_empty() || self.dim == 0 {
            vec![0.0f32; self.dim]
        } else {
            blend_unit_vecs(&vec_parts, self.dim)
        };
        (resolved, cleaned_tokens, ctx_vec)
    }

    /// Gloss-augmented contextual word sense disambiguation (`R-054` Extended Gloss Overlap,
    /// `R-055` Gloss-Informed Bi-Encoder WSD, `R-056` WiC).
    ///
    /// Builds a headword-free semantic profile for each candidate sense of `(lang, surface)` from
    /// its stored WordNet/learned `definition`, synonym lemmas, non-antonym typed relations, and
    /// Hebbian neighborhood, then ranks candidates against the target-masked context.
    pub fn disambiguate_sense_with_gloss(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        context_tokens: &[String],
        external_context_vec: Option<&[f32]>,
        active_neighbors: &[(ConceptId, f32)],
    ) -> Vec<DisambiguatedSense> {
        self.disambiguate_sense_with_gloss_with_prior(
            lang,
            surface,
            pos_hint,
            context_tokens,
            None,
            external_context_vec,
            active_neighbors,
            0.06,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn disambiguate_sense_with_gloss_with_prior(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        context_tokens: &[String],
        target_idx: Option<usize>,
        external_context_vec: Option<&[f32]>,
        active_neighbors: &[(ConceptId, f32)],
        prior_weight: f32,
    ) -> Vec<DisambiguatedSense> {
        self.disambiguate_sense_with_gloss_internal(
            lang,
            surface,
            pos_hint,
            context_tokens,
            target_idx,
            external_context_vec,
            active_neighbors,
            prior_weight,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn disambiguate_sense_with_gloss_internal(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        context_tokens: &[String],
        target_idx: Option<usize>,
        external_context_vec: Option<&[f32]>,
        active_neighbors: &[(ConceptId, f32)],
        prior_weight: f32,
    ) -> (Vec<DisambiguatedSense>, HashMap<ConceptId, Vec<f32>>) {
        let norm = normalize_token(surface);
        if norm.is_empty() {
            return (Vec::new(), HashMap::new());
        }

        // 1. Collect all non-quarantined candidate senses (exact + morphological).
        let mut pool: Vec<(ConceptId, f32)> = Vec::new();
        if let Some(hits) = self.lexicon.get(&(lang.clone(), norm.clone())) {
            for &(cid, conf) in hits {
                let canon = self.canonical_id(cid);
                if !self.concepts.contains_key(&canon) || self.is_quarantined(canon) {
                    continue;
                }
                if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == canon) {
                    ex.1 = ex.1.max(conf);
                } else {
                    pool.push((canon, conf));
                }
            }
        }
        for (cid, conf) in self.collect_morphological_hits(lang, &norm) {
            if self.is_quarantined(cid) {
                continue;
            }
            if let Some(ex) = pool.iter_mut().find(|(id, _)| *id == cid) {
                ex.1 = ex.1.max(conf);
            } else {
                pool.push((cid, conf));
            }
        }
        if pool.is_empty() {
            return (Vec::new(), HashMap::new());
        }

        // 2. POS family filter when pos_hint matches at least one candidate.
        if let Some(hint) = pos_hint {
            let matching: Vec<(ConceptId, f32)> = pool
                .iter()
                .copied()
                .filter(|&(cid, _)| {
                    self.concepts
                        .get(&cid)
                        .is_some_and(|n| pos_family_matches(n.canonical_pos, hint))
                })
                .collect();
            if !matching.is_empty() {
                pool = matching;
            }
        }

        // 3. Build target-masked, position-weighted context profile.
        let (ctx_concepts, cleaned_ctx_tokens, mem_ctx_vec) =
            self.build_masked_context_profile(lang, &norm, context_tokens, target_idx);
        let ctx_stems: HashSet<String> = cleaned_ctx_tokens
            .iter()
            .map(|(t, _)| wsd_stem_key(t))
            .collect();
        let mut ctx_gloss_stems: HashSet<String> = HashSet::new();
        for (_, _, _, gstems) in &ctx_concepts {
            for s in gstems {
                ctx_gloss_stems.insert(s.clone());
            }
        }
        let has_mem_ctx = self.dim > 0 && l2_norm(&mem_ctx_vec) > 1e-4;
        let norm_ext_ctx = external_context_vec.and_then(|v| {
            if self.dim > 0 && v.len() == self.dim && l2_norm(v) > 1e-4 {
                Some(l2_normalize(v))
            } else {
                None
            }
        });
        let has_any_ctx =
            has_mem_ctx || norm_ext_ctx.is_some() || !cleaned_ctx_tokens.is_empty() || !active_neighbors.is_empty();

        let mut results = Vec::with_capacity(pool.len());
        let mut gloss_vecs: HashMap<ConceptId, Vec<f32>> = HashMap::with_capacity(pool.len());
        for (cid, lex_conf) in pool {
            if !has_any_ctx {
                results.push(DisambiguatedSense {
                    concept_id: cid,
                    score: lex_conf,
                    gloss_overlap: 0.0,
                    dense_sim: 0.0,
                    lexical_prior: lex_conf,
                });
                continue;
            }

            // 4. Construct headword-free semantic profile for this candidate sense.
            let mut sense_gloss_tokens: Vec<String> = Vec::new();
            let mut sense_stems: HashSet<String> = HashSet::new();
            let mut sense_vec_parts: Vec<(&[f32], f32)> = Vec::new();
            let mut sense_anchor_vecs: Vec<&[f32]> = Vec::new();
            let mut rel_neighbor_ids: HashSet<ConceptId> = HashSet::new();

            if let Some(node) = self.concepts.get(&cid) {
                if let Some(def) = node.definition.as_deref() {
                    for tok in extract_gloss_content_tokens(def, &norm) {
                        sense_stems.insert(wsd_stem_key(&tok));
                        sense_gloss_tokens.push(tok);
                    }
                }
            }
            // Alternate synonym lemmas bound to this sense in `lang` (O(1) reverse_lexicon lookup).
            if let Some(syns) = self.reverse_lexicon.get(&(cid, lang.clone())) {
                for (lem, _) in syns {
                    for piece in lem.split(['_', ' ']) {
                        let low = normalize_token(piece);
                        if low.len() >= 2
                            && !is_wsd_stopword(&low)
                            && !is_target_surface_match(&low, &norm)
                        {
                            sense_stems.insert(wsd_stem_key(&low));
                            if !sense_gloss_tokens.contains(&low) {
                                sense_gloss_tokens.push(low);
                            }
                        }
                    }
                }
            }

            for tok in &sense_gloss_tokens {
                if let Some((gcid, _)) = self.resolve_lexeme(lang, tok).into_iter().next() {
                    let gcanon = self.canonical_id(gcid);
                    if gcanon != cid && !self.is_quarantined(gcanon) {
                        if let Some(emb) = self.concept_embedding(gcanon) {
                            let idf = 1.0 / (1.0 + (1.0 + self.concept_graph_degree(gcanon) as f32).ln());
                            sense_vec_parts.push((emb, 0.90 * idf));
                            if sense_anchor_vecs.len() < 8 {
                                sense_anchor_vecs.push(emb);
                            }
                        }
                    }
                }
            }

            // Typed relational neighbors (1-hop + 2-hop Hypernym + capped Hyponym + ConceptNet commonsense),
            // explicitly excluding Antonym.
            let mut hop1_hypernyms: Vec<ConceptId> = Vec::new();
            let mut hyponym_added = 0usize;
            let mut cs_stems_added = 0usize;
            for (rel_kind, tgt, w) in self.relations_for(cid) {
                if rel_kind == SemanticRelationKind::Antonym {
                    continue;
                }
                if rel_kind == SemanticRelationKind::Hyponym {
                    if hyponym_added >= 6 {
                        continue;
                    }
                    hyponym_added += 1;
                }
                let tcanon = self.canonical_id(tgt);
                if tcanon == cid || self.is_quarantined(tcanon) {
                    continue;
                }
                let rw = match rel_kind {
                    SemanticRelationKind::Hypernym | SemanticRelationKind::Similar => 1.0 * w,
                    SemanticRelationKind::PartOf
                    | SemanticRelationKind::Meronym
                    | SemanticRelationKind::Holonym
                    | SemanticRelationKind::UsedFor
                    | SemanticRelationKind::LocatedIn
                    | SemanticRelationKind::Causes
                    | SemanticRelationKind::HasProperty => 0.78 * w,
                    SemanticRelationKind::Hyponym => 0.55 * w,
                    _ => 0.60 * w,
                };
                rel_neighbor_ids.insert(tcanon);
                if rel_kind == SemanticRelationKind::Hypernym {
                    hop1_hypernyms.push(tcanon);
                }
                if let Some(emb) = self.concept_embedding(tcanon) {
                    sense_vec_parts.push((emb, rw));
                    // Cap total anchor vectors symmetrically across senses so high-degree senses
                    // cannot dominate `top_pair_cos` via extreme-value order-statistic bias.
                    if sense_anchor_vecs.len() < 12 {
                        sense_anchor_vecs.push(emb);
                    }
                }
                if matches!(
                    rel_kind,
                    SemanticRelationKind::Hypernym | SemanticRelationKind::Similar
                ) {
                    if let Some(lbl) = self.canonical_label(tcanon, lang) {
                        for tok in extract_gloss_content_tokens(lbl, &norm) {
                            sense_stems.insert(wsd_stem_key(&tok));
                        }
                    }
                    if let Some(def) = self
                        .concepts
                        .get(&tcanon)
                        .and_then(|n| n.definition.as_deref())
                    {
                        for tok in extract_gloss_content_tokens(def, &norm).into_iter().take(10) {
                            sense_stems.insert(wsd_stem_key(&tok));
                        }
                    }
                } else if cs_stems_added < 8 {
                    if let Some(lbl) = self.canonical_label(tcanon, lang) {
                        for tok in extract_gloss_content_tokens(lbl, &norm) {
                            sense_stems.insert(wsd_stem_key(&tok));
                        }
                        cs_stems_added += 1;
                    }
                }
            }
            for h1 in hop1_hypernyms.into_iter().take(4) {
                for (rk, h2, w) in self.relations_for(h1) {
                    if rk == SemanticRelationKind::Hypernym {
                        let h2c = self.canonical_id(h2);
                        if h2c != cid && !self.is_quarantined(h2c) {
                            rel_neighbor_ids.insert(h2c);
                            if let Some(emb) = self.concept_embedding(h2c) {
                                sense_vec_parts.push((emb, 0.45 * w));
                            }
                        }
                    }
                }
            }

            // Top-8 Hebbian synapses of `cid`.
            if let Some(&row) = self.concept_to_row.get(&cid) {
                if let Some(syns) = self.synapses.get(row) {
                    let mut top_syns: Vec<(ConceptId, f32)> = syns
                        .iter()
                        .copied()
                        .filter(|&(nid, _)| !self.is_quarantined(nid) && nid != cid)
                        .collect();
                    top_syns.sort_by(|a, b| b.1.total_cmp(&a.1));
                    for (nid, sw) in top_syns.into_iter().take(8) {
                        if let Some(emb) = self.concept_embedding(nid) {
                            sense_vec_parts.push((emb, 0.50 * sw));
                        }
                    }
                }
            }

            // Mild anchor to the concept's own embedding so terse glosses keep a valid vector.
            if let Some(own_emb) = self.concept_embedding(cid) {
                sense_vec_parts.push((own_emb, 0.25));
                if sense_anchor_vecs.is_empty() {
                    sense_anchor_vecs.push(own_emb);
                }
            }

            let sense_gloss_vec = if sense_vec_parts.is_empty() || self.dim == 0 {
                vec![0.0f32; self.dim]
            } else {
                blend_unit_vecs(&sense_vec_parts, self.dim)
            };
            if l2_norm(&sense_gloss_vec) > 1e-4 {
                gloss_vecs.insert(cid, sense_gloss_vec.clone());
            }

            // 5. Dense similarity (mem_ctx + top-2 max-pairwise clue + optional external projector ctx).
            let mem_cos = if has_mem_ctx && l2_norm(&sense_gloss_vec) > 1e-4 {
                cosine_similarity(&mem_ctx_vec, &sense_gloss_vec)
            } else {
                0.0
            };

            let mut clue_sims: Vec<(f32, f32)> = ctx_concepts
                .iter()
                .filter_map(|(_, w_ctx, w_emb, _)| {
                    if sense_anchor_vecs.is_empty() {
                        None
                    } else {
                        let best = sense_anchor_vecs
                            .iter()
                            .map(|a_emb| cosine_similarity(w_emb, a_emb))
                            .fold(f32::NEG_INFINITY, f32::max);
                        Some((best, *w_ctx))
                    }
                })
                .collect();
            clue_sims.sort_by(|a, b| b.0.total_cmp(&a.0));
            let top_pair_cos = if clue_sims.is_empty() {
                0.0
            } else {
                let k = clue_sims.len().min(3);
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for &(sim, w) in &clue_sims[..k] {
                    num += sim * w;
                    den += w;
                }
                if den > 1e-6 { num / den } else { 0.0 }
            };

            let ext_cos = if let Some(ref ext) = norm_ext_ctx {
                let g_c = if l2_norm(&sense_gloss_vec) > 1e-4 {
                    cosine_similarity(ext, &sense_gloss_vec)
                } else {
                    0.0
                };
                let o_c = self
                    .concept_embedding(cid)
                    .map(|e| cosine_similarity(ext, e))
                    .unwrap_or(0.0);
                0.55 * g_c + 0.45 * o_c
            } else {
                0.0
            };

            let dense_sim = if has_mem_ctx && !ctx_concepts.is_empty() {
                0.55 * mem_cos + 0.45 * top_pair_cos
            } else if has_mem_ctx {
                mem_cos
            } else {
                ext_cos
            };

            // 6. Extended Lesk gloss lexical overlap (1st-order + 2nd-order gloss-to-gloss).
            let direct_hits = ctx_stems.intersection(&sense_stems).count() as f32;
            let second_order_hits = ctx_gloss_stems.intersection(&sense_stems).count() as f32;
            let norm_denom = 1.0 + (1.0 + sense_stems.len() as f32).ln();
            let gloss_overlap = ((direct_hits + 0.40 * second_order_hits.min(8.0)) / norm_denom)
                .clamp(0.0, 1.0);

            // 7. Direct Hebbian synapse / 1-hop relation hit from context concepts + active neighbors.
            let mut nbr_syn = 0.0f32;
            for &(w_cid, _, _, _) in &ctx_concepts {
                if w_cid == cid {
                    continue;
                }
                let mut s = self.synapse_weight(cid, w_cid);
                if rel_neighbor_ids.contains(&w_cid) {
                    s = s.max(0.85);
                }
                nbr_syn = nbr_syn.max(s);
            }
            for &(nid, act) in active_neighbors {
                let nc = self.canonical_id(nid);
                if nc == cid {
                    continue;
                }
                let mut s = (self.synapse_weight(cid, nc) * act.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                if rel_neighbor_ids.contains(&nc) {
                    s = s.max(0.75 * act.clamp(0.0, 1.0));
                }
                nbr_syn = nbr_syn.max(s);
            }

            let score =
                0.45 * dense_sim + 0.40 * gloss_overlap + 0.15 * nbr_syn + prior_weight * lex_conf;
            results.push(DisambiguatedSense {
                concept_id: cid,
                score,
                gloss_overlap,
                dense_sim,
                lexical_prior: lex_conf,
            });
        }

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.gloss_overlap.total_cmp(&a.gloss_overlap))
                .then_with(|| b.dense_sim.total_cmp(&a.dense_sim))
                .then_with(|| b.lexical_prior.total_cmp(&a.lexical_prior))
                .then_with(|| a.concept_id.cmp(&b.concept_id))
        });
        (results, gloss_vecs)
    }

    /// Compares two contextual occurrences of `surface` (`WiC`, Pilehvar & Camacho-Collados 2019,
    /// `R-056`) using zero-MFS-bias [`disambiguate_sense_with_gloss`] self-calibrated sense-mixture
    /// geometry, Pearson sense-profile correlation, symmetric IDF-weighted greedy max-pairwise
    /// alignment (`BERTScore`, `R-058`), and Extended-Lesk context overlap (`R-054`).
    #[allow(clippy::too_many_arguments)]
    pub fn compare_contextual_sense(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        ctx_tokens_1: &[String],
        ext_vec_1: Option<&[f32]>,
        ctx_tokens_2: &[String],
        ext_vec_2: Option<&[f32]>,
    ) -> ContextualSenseComparison {
        self.compare_contextual_sense_positioned(
            lang,
            surface,
            pos_hint,
            ctx_tokens_1,
            None,
            ext_vec_1,
            ctx_tokens_2,
            None,
            ext_vec_2,
        )
    }

    /// Position-aware contextual sense comparison (`Navigli 2009`, `R-066`; `WiC`, `R-056`):
    /// weights context words by distance from `target_idx`, tracks phrasal-verb particles, and
    /// compares self-calibrated sense-mixture embeddings against the target word's own inter-sense
    /// cosine baseline (zero dataset threshold fitting).
    #[allow(clippy::too_many_arguments)]
    pub fn compare_contextual_sense_positioned(
        &self,
        lang: &LanguageTag,
        surface: &str,
        pos_hint: Option<PartOfSpeech>,
        raw_tokens_1: &[String],
        target_idx_1: Option<usize>,
        ext_vec_1: Option<&[f32]>,
        raw_tokens_2: &[String],
        target_idx_2: Option<usize>,
        ext_vec_2: Option<&[f32]>,
    ) -> ContextualSenseComparison {
        let norm = normalize_token(surface);
        // Zero MFS lexical prior prevents Sense #1 from creating false-positive agreement.
        let (r1, gloss_vecs_1) = self.disambiguate_sense_with_gloss_internal(
            lang,
            &norm,
            pos_hint,
            raw_tokens_1,
            target_idx_1,
            ext_vec_1,
            &[],
            0.0,
        );
        let (r2, gloss_vecs_2) = self.disambiguate_sense_with_gloss_internal(
            lang,
            &norm,
            pos_hint,
            raw_tokens_2,
            target_idx_2,
            ext_vec_2,
            &[],
            0.0,
        );

        let (c1_concepts, c1_toks, c1_vec) =
            self.build_masked_context_profile(lang, &norm, raw_tokens_1, target_idx_1);
        let (c2_concepts, c2_toks, c2_vec) =
            self.build_masked_context_profile(lang, &norm, raw_tokens_2, target_idx_2);

        // Phrasal verb particle cue when POS is verb and target index is known.
        let is_verb = matches!(
            pos_hint,
            Some(PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
        );
        let extract_particle = |toks: &[String], tidx: Option<usize>| -> Option<String> {
            if !is_verb {
                return None;
            }
            let next_raw = toks.get(tidx? + 1)?;
            let next_norm = normalize_token(next_raw);
            is_phrasal_verb_particle(&next_norm).then_some(next_norm)
        };
        let p1_part = extract_particle(raw_tokens_1, target_idx_1);
        let p2_part = extract_particle(raw_tokens_2, target_idx_2);
        let particle_adj = match (p1_part.as_deref(), p2_part.as_deref()) {
            (Some(a), Some(b)) if a == b => 0.08f32,
            (Some(_), Some(_)) => -0.10f32,
            (Some(_), None) | (None, Some(_)) => -0.07f32,
            (None, None) => 0.0f32,
        };

        let mem_ctx_cos = if self.dim > 0 && l2_norm(&c1_vec) > 1e-4 && l2_norm(&c2_vec) > 1e-4 {
            cosine_similarity(&c1_vec, &c2_vec)
        } else {
            0.0
        };
        let ext_ctx_cos = match (ext_vec_1, ext_vec_2) {
            (Some(v1), Some(v2))
                if self.dim > 0
                    && v1.len() == self.dim
                    && v2.len() == self.dim
                    && l2_norm(v1) > 1e-4
                    && l2_norm(v2) > 1e-4 =>
            {
                Some(cosine_similarity(v1, v2))
            }
            _ => None,
        };

        // Symmetric IDF * positional-weighted greedy max-pairwise alignment (BERTScore-style, R-058).
        let align_sim = if !c1_concepts.is_empty() && !c2_concepts.is_empty() {
            let mut prec_num = 0.0f32;
            let mut prec_den = 0.0f32;
            for &(_, w1, e1, _) in &c1_concepts {
                let best = c2_concepts
                    .iter()
                    .map(|&(_, _, e2, _)| cosine_similarity(e1, e2))
                    .fold(f32::NEG_INFINITY, f32::max);
                prec_num += w1 * best;
                prec_den += w1;
            }
            let mut rec_num = 0.0f32;
            let mut rec_den = 0.0f32;
            for &(_, w2, e2, _) in &c2_concepts {
                let best = c1_concepts
                    .iter()
                    .map(|&(_, _, e1, _)| cosine_similarity(e2, e1))
                    .fold(f32::NEG_INFINITY, f32::max);
                rec_num += w2 * best;
                rec_den += w2;
            }
            let p = if prec_den > 1e-6 { prec_num / prec_den } else { 0.0 };
            let r = if rec_den > 1e-6 { rec_num / rec_den } else { 0.0 };
            (0.5 * (p + r)).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // Extended-Lesk context cosine (direct content stems + expanded gloss/hypernym stems).
        let dir1: HashSet<String> = c1_toks.iter().map(|(t, _)| wsd_stem_key(t)).collect();
        let dir2: HashSet<String> = c2_toks.iter().map(|(t, _)| wsd_stem_key(t)).collect();
        let ov_dir = (dir1.intersection(&dir2).count() as f32)
            / (((dir1.len() + 1) * (dir2.len() + 1)) as f32).sqrt();

        let mut bag1 = dir1;
        for (_, _, _, gs) in &c1_concepts {
            for s in gs {
                bag1.insert(s.clone());
            }
        }
        let mut bag2 = dir2;
        for (_, _, _, gs) in &c2_concepts {
            for s in gs {
                bag2.insert(s.clone());
            }
        }
        let ov_exp = (bag1.intersection(&bag2).count() as f32)
            / (((bag1.len() + 1) * (bag2.len() + 1)) as f32).sqrt();
        let lesk_sim = 0.60 * ov_dir + 0.40 * ov_exp;
        let lesk_scaled = (lesk_sim * 4.0).clamp(0.0, 1.0);

        // Self-calibrated zero-centered context excess (adapts automatically to both isotropic
        // ConceptNet PPMI-SVD and anisotropic DefinitionProjector manifolds, zero dataset fitting).
        let mu_bg = self.empirical_background_cosine();
        let geom_len = if !c1_concepts.is_empty() && !c2_concepts.is_empty() {
            ((c1_concepts.len() * c2_concepts.len()) as f32).sqrt()
        } else {
            1.0
        };
        let align_bg = (mu_bg + 0.14 + 0.06 * (1.0 + geom_len).ln()).clamp(0.10, 0.85);
        let context_sim = (0.55 * align_sim.max(0.0) + 0.25 * mem_ctx_cos.max(0.0) + 0.20 * lesk_scaled)
            .clamp(0.0, 1.0);

        let top_sense_a = r1.first().map(|s| s.concept_id);
        let top_sense_b = r2.first().map(|s| s.concept_id);
        let multi_sense = r1.len() >= 2 && r2.len() >= 2;

        if multi_sense {
            let mut ids: Vec<ConceptId> = r1.iter().map(|s| s.concept_id).collect();
            for s in &r2 {
                if !ids.contains(&s.concept_id) {
                    ids.push(s.concept_id);
                }
            }
            let raw_scores = |ranked: &[DisambiguatedSense]| -> Vec<f32> {
                ids.iter()
                    .map(|&id| {
                        ranked
                            .iter()
                            .find(|s| s.concept_id == id)
                            .map(|s| s.score)
                            .unwrap_or(0.0)
                    })
                    .collect()
            };
            let s1 = raw_scores(&r1);
            let s2 = raw_scores(&r2);
            let center = |v: &[f32]| -> (Vec<f32>, f32) {
                let mean = v.iter().sum::<f32>() / (v.len().max(1) as f32);
                let c: Vec<f32> = v.iter().map(|&x| x - mean).collect();
                let std = (c.iter().map(|&x| x * x).sum::<f32>() / (c.len().max(1) as f32)).sqrt();
                (c, std)
            };
            let (z1, std1) = center(&s1);
            let (z2, std2) = center(&s2);
            let sense_corr = if l2_norm(&z1) >= 0.02 && l2_norm(&z2) >= 0.02 {
                cosine_similarity(&z1, &z2).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            let softmax_post = |z: &[f32], std: f32| -> Vec<f32> {
                let inv_std = if std > 1e-4 { 2.0 / std } else { 0.0 };
                let max_logit = z
                    .iter()
                    .map(|&x| x * inv_std)
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut exps: Vec<f32> = z
                    .iter()
                    .map(|&x| (x * inv_std - max_logit).clamp(-20.0, 0.0).exp())
                    .collect();
                let sum: f32 = exps.iter().sum::<f32>().max(1e-9);
                for v in &mut exps {
                    *v /= sum;
                }
                exps
            };
            let p1 = softmax_post(&z1, std1);
            let p2 = softmax_post(&z2, std2);

            // Mix strictly headword-free `sense_gloss_vec`s centered around the word's own mean
            // sense centroid `g_bar` so flat/independent posteriors yield exact 0.0 and distinct
            // senses yield negative cosine (eliminating uncentered mixture FP collapse).
            let sense_embs: Vec<Option<&[f32]>> = ids
                .iter()
                .map(|&id| {
                    gloss_vecs_1
                        .get(&id)
                        .or_else(|| gloss_vecs_2.get(&id))
                        .map(Vec::as_slice)
                        .or_else(|| self.concept_embedding(id))
                })
                .collect();
            let mut inter_sum = 0.0f32;
            let mut inter_cnt = 0usize;
            for (a, ea_opt) in sense_embs.iter().enumerate() {
                if let Some(ea) = ea_opt {
                    for eb in sense_embs[(a + 1)..].iter().flatten() {
                        inter_sum += cosine_similarity(ea, eb);
                        inter_cnt += 1;
                    }
                }
            }
            let mean_inter_sense_cos = if inter_cnt > 0 {
                inter_sum / (inter_cnt as f32)
            } else {
                0.0
            };

            let k_f = ids.len().max(2) as f32;
            let unif = 1.0 / k_f;
            let mut g_bar = vec![0.0f32; self.dim];
            let mut valid_cnt = 0usize;
            for emb in sense_embs.iter().flatten() {
                if emb.len() == self.dim {
                    for d_idx in 0..self.dim {
                        g_bar[d_idx] += emb[d_idx];
                    }
                    valid_cnt += 1;
                }
            }
            if valid_cnt > 0 {
                let inv_c = 1.0 / (valid_cnt as f32);
                for val in &mut g_bar {
                    *val *= inv_c;
                }
            }

            let centered_mix = |probs: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; self.dim];
                for (eo, &p) in sense_embs.iter().zip(probs.iter()) {
                    let dp = p - unif;
                    if let Some(emb) = eo {
                        if emb.len() == self.dim {
                            for d_idx in 0..self.dim {
                                out[d_idx] += dp * (emb[d_idx] - g_bar[d_idx]);
                            }
                        }
                    }
                }
                out
            };
            let v1_tilde = centered_mix(&p1);
            let v2_tilde = centered_mix(&p2);
            let centered_sense_cos =
                if l2_norm(&v1_tilde) > 1e-4 && l2_norm(&v2_tilde) > 1e-4 {
                    cosine_similarity(&v1_tilde, &v2_tilde).clamp(-1.0, 1.0)
                } else {
                    0.0
                };

            let ctx_null = (mu_bg.max(0.0) + 0.09).max(mean_inter_sense_cos * 0.65);
            let ctx_excess = if !c1_concepts.is_empty() && !c2_concepts.is_empty() {
                0.55 * (mem_ctx_cos - ctx_null)
                    + 0.30 * (align_sim - align_bg)
                    + 0.15 * (lesk_sim - 0.06)
            } else if let Some(ec) = ext_ctx_cos {
                0.70 * (ec - ctx_null) + 0.30 * (lesk_sim - 0.06)
            } else {
                lesk_sim - 0.06
            };

            // Chance-centered top-sense agreement (exact null expectation = 0.0 for K senses).
            let top_agree = if top_sense_a.is_some() && top_sense_a == top_sense_b {
                1.0 - unif
            } else {
                -unif
            };

            let combined_score = (0.45 * ctx_excess
                + 0.25 * centered_sense_cos
                + 0.18 * sense_corr
                + 0.12 * top_agree
                + particle_adj)
                .clamp(-1.5, 1.5);
            let same_sense = combined_score > 0.0;
            ContextualSenseComparison {
                same_sense,
                top_sense_a,
                top_sense_b,
                sense_distribution_sim: sense_corr,
                context_sim,
                combined_score,
                multi_sense: true,
            }
        } else {
            let ctx_null = mu_bg.max(0.0) + 0.09;
            let ctx_excess = if !c1_concepts.is_empty() && !c2_concepts.is_empty() {
                0.55 * (mem_ctx_cos - ctx_null)
                    + 0.30 * (align_sim - align_bg)
                    + 0.15 * (lesk_sim - 0.06)
            } else if let Some(ec) = ext_ctx_cos {
                0.70 * (ec - ctx_null) + 0.30 * (lesk_sim - 0.06)
            } else {
                lesk_sim - 0.06
            };
            let combined_score = (ctx_excess + particle_adj).clamp(-1.5, 1.5);
            let same_sense = combined_score > 0.0;
            ContextualSenseComparison {
                same_sense,
                top_sense_a,
                top_sense_b,
                sense_distribution_sim: 0.0,
                context_sim,
                combined_score,
                multi_sense: false,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn associative_priming_recalls_related_concepts() {
        let mem = seed_english_lexicon(64);
        let en = LanguageTag::en();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_emb = mem.concept_embedding(beach_id).unwrap();

        let (_, recalls) = mem.recall(beach_emb, &[(beach_id, 1.0)], &en, 5);
        let recalled_labels: Vec<&str> = recalls.iter().map(|(_, l, _)| l.as_str()).collect();
        assert!(
            recalled_labels.contains(&"ocean") && recalled_labels.contains(&"sand"),
            "expected 'ocean' and 'sand' in recalls for 'beach', got {:?}",
            recalled_labels
        );
    }

    #[test]
    fn resolve_lexeme_handles_exceptions_and_inflections() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let goose_id = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("web-footed swimming bird".to_string()),
                Some("n:01855672".to_string()),
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("goose", en.clone(), goose_id, 0.9);
        mem.register_inflection(en.clone(), "geese", "goose");

        let walk_id = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::MotionVerb,
                Some("use one's feet to advance".to_string()),
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("walk", en.clone(), walk_id, 0.9);

        assert_eq!(mem.resolve_lexeme(&en, "geese")[0].0, goose_id);
        assert_eq!(mem.resolve_lexeme(&en, "walked")[0].0, walk_id);
        assert_eq!(mem.resolve_lexeme(&en, "walking")[0].0, walk_id);
    }

    #[test]
    fn resolve_lexeme_with_hint_prefers_verb_sense_for_walked() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        // Register a higher-confidence noun sense ("base_on_balls" / "walk") first, then motion verb.
        let noun_walk = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("baseball base on balls".to_string()),
                Some("n:00000001".to_string()),
                deterministic_unit_vec(10, 16),
                None,
                0,
            )
            .unwrap();
        let verb_walk = mem
            .insert_concept_with_synset(
                SemanticCategory::Action,
                PartOfSpeech::MotionVerb,
                Some("use one's feet to advance".to_string()),
                Some("v:01904930".to_string()),
                deterministic_unit_vec(20, 16),
                None,
                0,
            )
            .unwrap();

        mem.bind_lexeme_hebbian("walk", en.clone(), noun_walk, 0.90);
        mem.bind_lexeme_hebbian("walk", en.clone(), verb_walk, 0.76);

        assert_eq!(mem.resolve_lexeme(&en, "walk")[0].0, noun_walk);
        assert_eq!(mem.resolve_lexeme(&en, "walked")[0].0, verb_walk);
        assert_eq!(
            mem.resolve_lexeme_with_hint(&en, "walk", Some(PartOfSpeech::Verb))[0].0,
            verb_walk
        );
    }

    #[test]
    fn homeostasis_scales_and_prunes_without_losing_symmetry() {
        let mut mem = AssociativeMemory::new(16);
        let center = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();

        let mut neighbors = Vec::new();
        for i in 0..8u64 {
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(100 + i, 16),
                    None,
                    0,
                )
                .unwrap();
            let weight = if i < 2 { 0.05 } else { 0.90 };
            mem.add_synapse(center, cid, weight);
            neighbors.push(cid);
        }

        let cfg = HomeostasisConfig {
            max_degree_per_concept: 4,
            target_weight_budget: 2.0,
            prune_threshold: 0.08,
            global_decay: 0.05,
            consolidated_floor: 0.22,
        };
        let report = mem.apply_homeostasis(&cfg, true);

        assert!(report.concepts_scaled >= 1);
        assert!(report.synapses_pruned >= 4);
        assert!(report.max_degree <= 4);
        for &n_id in &neighbors {
            assert!(
                (mem.synapse_weight(center, n_id) - mem.synapse_weight(n_id, center)).abs() < 1e-6
            );
        }
    }

    #[test]
    fn sleep_consolidation_strengthens_high_surprise_and_prunes_noise() {
        let mut mem = AssociativeMemory::new(16);
        let a = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        let b = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        let bridge = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(3, 16),
                None,
                0,
            )
            .unwrap();
        let noise = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Unknown,
                None,
                deterministic_unit_vec(4, 16),
                None,
                0,
            )
            .unwrap();

        mem.add_synapse(a, noise, 0.081);
        mem.store_episodic_trace(
            deterministic_unit_vec(1, 16),
            vec![(a, 0.95), (b, 0.90)],
            0.85,
            10,
        );

        let replay_indices = mem.select_sleep_replay_indices(4);
        assert_eq!(replay_indices, vec![0]);

        let cfg = SleepConfig::default();
        let report = mem.consolidate_sleep(&cfg, &[(0, vec![(bridge, 0.65)])]);
        assert_eq!(report.replayed_episodes, 1);
        assert!(report.synapses_strengthened >= 2);
        assert!(mem.synapse_weight(a, b) > 0.15);
        assert!(mem.synapse_weight(a, bridge) > 0.15);
        assert_eq!(mem.synapse_weight(a, noise), 0.0);
        assert!(mem.episodes()[0].consolidated);
        assert_eq!(mem.episodes()[0].replay_count, 1);
    }

    #[test]
    fn induce_concept_normalizes_unscaled_context_hint() {
        let mut mem = AssociativeMemory::new(256);
        let en = LanguageTag::en();
        let scaled_ctx: Vec<f32> = deterministic_unit_vec(99, 256)
            .into_iter()
            .map(|v| v * 16.0)
            .collect();
        let cid = mem
            .induce_concept(
                "thalora",
                en,
                PartOfSpeech::ProperNoun,
                SemanticCategory::Location,
                &scaled_ctx,
                &[],
                1,
            )
            .expect("concept induction succeeds");
        let emb = mem.concept_embedding(cid).expect("induced concept has embedding");
        let cos = cosine_similarity(emb, mem.location_prototype());
        assert!(
            cos > 0.65,
            "expected induced Location concept to preserve > 0.65 alignment with location_prototype despite unscaled LayerNorm context, got {cos:.3}"
        );
    }

    #[test]
    fn associative_memory_cbor_snapshot_roundtrip_preserves_bilingual_state() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let beach_cid = mem
            .bind_translation_online(&en, "beach", &pt, "praia", Some(PartOfSpeech::Noun))
            .expect("online translation binding succeeds");
        assert!(!mem.top_neighbors(beach_cid, &pt, 3).is_empty());
        assert!(!mem.visual_concept_labels(&pt).is_empty());

        let induced_id = mem
            .induce_concept(
                "valdris",
                pt.clone(),
                PartOfSpeech::ProperNoun,
                SemanticCategory::Location,
                &deterministic_unit_vec(17, 32),
                &[(beach_cid, 0.8)],
                5,
            )
            .expect("induce concept succeeds");
        mem.store_episodic_trace(deterministic_unit_vec(21, 32), vec![(beach_cid, 0.9)], 0.72, 5);

        let path = std::env::temp_dir().join(format!(
            "neuroaxis_mem_roundtrip_{}_{}.cbor",
            std::process::id(),
            mem.concept_count()
        ));
        mem.save_cbor(&path).expect("save_cbor succeeds");
        let loaded = AssociativeMemory::load_cbor(&path).expect("load_cbor succeeds");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.dim(), mem.dim());
        assert_eq!(loaded.concept_count(), mem.concept_count());
        assert_eq!(loaded.total_synapse_count(), mem.total_synapse_count());
        assert_eq!(loaded.episode_count(), mem.episode_count());
        assert_eq!(
            loaded.resolve_lexeme_with_hint(&pt, "praia", Some(PartOfSpeech::Noun))[0].0,
            beach_cid
        );
        assert_eq!(loaded.resolve_lexeme(&pt, "valdris")[0].0, induced_id);
        assert!(loaded.visual_prototype(beach_cid).is_some());
    }

    #[test]
    fn nameless_perceptual_concept_unifies_with_word_during_sleep_and_roundtrips_cbor() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        // Bind a pure text-only concept `C_word` with zero visual prototype.
        let dog_emb = deterministic_unit_vec(stable_hash(b"word:wolfhound"), 32);
        let c_word = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("large sighthound".to_string()),
                dog_emb,
                None,
                1,
            )
            .expect("insert text concept");
        mem.bind_lexeme_hebbian("wolfhound", en.clone(), c_word, 0.95);
        assert!(!mem.is_nameless(c_word));
        assert!(mem.visual_prototype(c_word).is_none());

        // Seeing an unfamiliar object creates a brand-new NAMELESS visual concept `C_vis` separate from `C_word`.
        let vis_obs = deterministic_unit_vec(stable_hash(b"vis:wolfhound_photo"), 32);
        let (c_vis, _, induced_vis) = mem
            .match_or_induce_perceptual_concept(ModalityId::vision(), &vis_obs, 0.60, &[], 2)
            .expect("perceptual vision induction");
        assert!(induced_vis);
        assert_ne!(c_vis, c_word);
        assert!(mem.is_nameless(c_vis));

        // Slightly perturbed repeat observation hits the SAME nameless concept without duplicating.
        let mut vis_noisy = vis_obs.clone();
        vis_noisy[0] += 0.08;
        let (c_vis_again, sim_again, induced_again) = mem
            .match_or_induce_perceptual_concept(ModalityId::vision(), &vis_noisy, 0.60, &[], 3)
            .expect("repeat view re-identifies nameless concept");
        assert!(!induced_again);
        assert_eq!(c_vis_again, c_vis);
        assert!(sim_again > 0.95);

        // Co-occurring `C_vis` and `C_word` twice builds identity evidence; sleep unifies them.
        assert!(mem.record_cross_modal_coactivation(c_vis, c_word, 0.90, 4));
        assert!(mem.record_cross_modal_coactivation(c_vis, c_word, 0.90, 5));

        let sleep_cfg = SleepConfig::default();
        let report = mem.consolidate_sleep_at_cycle(&sleep_cfg, &[], 1);
        assert_eq!(report.unified_concepts.len(), 1);
        assert_eq!(report.unified_concepts[0].0, c_word);
        assert_eq!(report.unified_concepts[0].1, c_vis);
        assert_eq!(mem.canonical_id(c_vis), c_word);
        assert!(mem.concept(c_word).expect("keep alive").has_visual_prototype);

        // Visual-only lookup now resolves straight onto named `C_word`.
        let vis_hits = mem.match_modality_prototype(&ModalityId::vision(), &vis_obs, 0.60);
        assert_eq!(vis_hits[0].0, c_word);
        assert!(!mem.is_nameless(c_word));

        // Absorbed row is zeroed in dirty_embedding_rows so VRAM sync zeroes its vector in place.
        let dirty = mem.take_dirty_embedding_rows();
        assert!(!dirty.is_empty());

        // CBOR v3 snapshot preserves merged aliases and modality prototypes across reload.
        let cbor_path = std::env::temp_dir().join(format!(
            "neuroaxis_m10_unify_roundtrip_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&cbor_path).expect("save cbor v3");
        let reloaded = AssociativeMemory::load_cbor(&cbor_path).expect("load cbor v3");
        let _ = fs::remove_file(&cbor_path);

        assert_eq!(reloaded.canonical_id(c_vis), c_word);
        assert_eq!(reloaded.merged_alias_count(), 1);
        assert_eq!(
            reloaded.match_modality_prototype(&ModalityId::vision(), &vis_obs, 0.60)[0].0,
            c_word
        );
    }

    #[test]
    fn canonical_label_overrides_secondary_synonyms_and_roundtrips_cbor_v4() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let walk_emb = deterministic_unit_vec(101, 16);
        let open_emb = deterministic_unit_vec(202, 16);

        let c_walk = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::MotionVerb,
                Some("use one's feet to advance".to_string()),
                walk_emb.clone(),
                None,
                0,
            )
            .expect("insert walk");
        // Even if a secondary synonym carries higher historical confidence in reverse_lexicon,
        // canonical_labels wins cleanly for display.
        mem.bind_lexeme_hebbian("walk", en.clone(), c_walk, 0.76);
        mem.bind_lexeme_hebbian("take_the_air", en.clone(), c_walk, 0.90);
        mem.set_canonical_label(c_walk, en.clone(), "walk");

        let c_open = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("cause to open".to_string()),
                open_emb.clone(),
                None,
                0,
            )
            .expect("insert open");
        mem.bind_lexeme_hebbian("open", en.clone(), c_open, 0.76);
        mem.bind_lexeme_hebbian("open_up", en.clone(), c_open, 0.90);
        mem.set_canonical_label(c_open, en.clone(), "open");

        mem.store_episodic_trace_with_modalities(
            walk_emb.clone(),
            vec![(c_walk, 0.9)],
            0.4,
            3,
            vec![ModalityId::text(), ModalityId::vision()],
        );

        assert_eq!(mem.label_for(c_walk, &en), "walk");
        assert_eq!(mem.label_for(c_open, &en), "open");

        let path = std::env::temp_dir().join(format!(
            "neuroaxis_cbor_v4_canon_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&path).expect("save cbor v4");
        let reloaded = AssociativeMemory::load_cbor(&path).expect("load cbor v4");
        let _ = fs::remove_file(&path);

        assert_eq!(reloaded.label_for(c_walk, &en), "walk");
        assert_eq!(reloaded.label_for(c_open, &en), "open");
        assert_eq!(reloaded.canonical_label(c_walk, &en), Some("walk"));
        assert_eq!(
            reloaded.concept_embedding(c_walk).unwrap(),
            mem.concept_embedding(c_walk).unwrap()
        );
        assert_eq!(
            reloaded.episodes()[0].modalities,
            vec![ModalityId::text(), ModalityId::vision()]
        );
    }

    #[test]
    fn hypernym_chain_traverses_multi_hop_and_avoids_cycles() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        let make = |m: &mut AssociativeMemory, w: &str, seed: u64| {
            let id = m
                .insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    deterministic_unit_vec(seed, 16),
                    None,
                    1,
                )
                .expect("insert concept");
            m.bind_lexeme_hebbian(w, en.clone(), id, 0.92);
            id
        };

        let towards = make(&mut mem, "towards", 1);
        let direction = make(&mut mem, "direction", 2);
        let relation = make(&mut mem, "spatial_relation", 3);

        mem.learn_definitional_relation(towards, SemanticRelationKind::Hypernym, direction, 0.5, 2);
        mem.learn_definitional_relation(direction, SemanticRelationKind::Hypernym, relation, 0.5, 3);
        // Cycle back edge: relation -> towards
        mem.learn_definitional_relation(relation, SemanticRelationKind::Hypernym, towards, 0.2, 4);

        let chain = mem.hypernym_chain(towards, 5);
        assert_eq!(
            chain,
            vec![
                (direction, SemanticRelationKind::Hypernym),
                (relation, SemanticRelationKind::Hypernym),
            ]
        );
        assert!(!mem.incoming_relations_for(direction).is_empty());
        assert!(!mem.relations_for(towards).is_empty());
    }

    #[test]
    fn noise_quarantine_expires_hashes_and_reuses_rows_while_promoting_grounded_concepts() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        let initial_rows = mem.embedding_row_count();

        let noise_id = mem
            .induce_provisional_concept("deadbeef99", en.clone(), &[], &[], 1)
            .expect("induce noise hash");
        let valid_id = mem
            .induce_provisional_concept("valdris_word", en.clone(), &[], &[], 2)
            .expect("induce clean provisional");
        assert!(mem.is_quarantined(noise_id));
        assert!(mem.is_quarantined(valid_id));
        assert!(is_noise_like_surface("whats"));
        assert!(is_noise_like_surface("a3f91b2c"));
        assert!(!is_noise_like_surface("valdris"));

        // Teach a real relation for `valid_id` -> promotes out of quarantine immediately.
        let place = mem.lookup_lexeme(&en, "place").unwrap()[0].0;
        mem.learn_definitional_relation(valid_id, SemanticRelationKind::Hypernym, place, 0.5, 3);
        assert!(!mem.is_quarantined(valid_id));

        // Sleep 1 should expire the hex noise token and free its physical matrix row.
        let r1 = mem.consolidate_sleep_at_cycle_and_epoch(&SleepConfig::default(), &[], 1, 10);
        assert!(r1.quarantine.expired_ids.contains(&noise_id));
        assert_eq!(mem.free_row_count(), 1);
        assert!(mem.concept(noise_id).is_none());
        assert!(mem.concept(valid_id).is_some());

        // Inserting another concept must reuse the freed physical row cleanly.
        let _reused = mem
            .induce_provisional_concept("abcdef1234", en, &[], &[], 11)
            .expect("reuse freed row");
        assert_eq!(mem.free_row_count(), 0);
        assert_eq!(mem.embedding_row_count(), initial_rows + 2);
    }

    #[test]
    fn incremental_wal_roundtrip_compaction_and_truncated_tail_recovery() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_wal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        IncrementalMemoryStore::save_base(&dir, &mut mem).expect("save base");

        let cfg = WalConfig {
            max_wal_frames: 4,
            max_wal_bytes: 1024 * 1024,
        };
        let p1 = mem
            .induce_provisional_concept("northward", en.clone(), &[], &[], 1)
            .expect("p1");
        let w1 = IncrementalMemoryStore::append_delta(&dir, &mut mem, 1, &cfg).expect("wal 1");
        assert!(!w1.compacted);
        assert_eq!(w1.wal_frames_after, 1);

        let place = mem.lookup_lexeme(&en, "place").unwrap()[0].0;
        mem.learn_definitional_relation(p1, SemanticRelationKind::Hypernym, place, 0.5, 2);
        let w2 = IncrementalMemoryStore::append_delta(&dir, &mut mem, 2, &cfg).expect("wal 2");
        assert!(!w2.compacted);
        assert_eq!(w2.wal_frames_after, 2);

        // Append torn bytes to simulate crash mid-write on WAL tail.
        let wal_file = IncrementalMemoryStore::wal_path(&dir);
        let mut f = fs::OpenOptions::new().append(true).open(&wal_file).unwrap();
        std::io::Write::write_all(&mut f, b"NMW1\x20\x00\x00\x00corrupt").unwrap();
        drop(f);

        let (reloaded, report) =
            IncrementalMemoryStore::load_with_wal(&dir).expect("recover WAL");
        assert_eq!(report.replayed_frames, 2);
        assert!(report.truncated_tail_recovered);
        assert_eq!(reloaded.resolve_lexeme(&en, "northward")[0].0, p1);
        assert_eq!(reloaded.hypernym_chain(p1, 2)[0].0, place);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ingestion_cursor_store_roundtrips_json() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_cursor_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("cursors.json");

        let mut store = IngestionCursorStore::new();
        store.update(StudyCursor {
            source_id: "simple_wiki_001".to_string(),
            modality: ModalityId::text(),
            byte_offset: 4096,
            record_index: 120,
            items_ingested: 120,
            last_epoch: 500,
            completed: false,
        });
        store.save_json(&path).expect("save cursors");
        let reloaded = IngestionCursorStore::load_json(&path).expect("load cursors");
        assert_eq!(reloaded, store);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn typed_semantic_relations_traverse_multi_hop_and_roundtrip_cbor() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        let dir = std::env::temp_dir().join(format!("neuroaxis_rel_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cbor_path = dir.join("memory.cbor");

        let battery = mem
            .induce_anchor_noun("battery", en.clone(), &deterministic_unit_vec(11, 16), 1)
            .unwrap();
        let lithium = mem
            .induce_anchor_noun("lithium", en.clone(), &deterministic_unit_vec(12, 16), 1)
            .unwrap();
        let brine = mem
            .induce_anchor_noun("brine", en.clone(), &deterministic_unit_vec(13, 16), 1)
            .unwrap();

        mem.learn_definitional_relation(battery, SemanticRelationKind::DependsOn, lithium, 0.4, 2);
        mem.learn_definitional_relation(lithium, SemanticRelationKind::LocatedIn, brine, 0.4, 3);
        mem.learn_definitional_relation(battery, SemanticRelationKind::UsedFor, lithium, 0.3, 4);

        let chain = mem.relation_chain(
            battery,
            &[SemanticRelationKind::DependsOn, SemanticRelationKind::LocatedIn],
            4,
        );
        assert_eq!(
            chain,
            vec![
                (lithium, SemanticRelationKind::DependsOn),
                (brine, SemanticRelationKind::LocatedIn),
            ]
        );
        let inc = mem.incoming_typed_relations_for(lithium, &[SemanticRelationKind::DependsOn]);
        assert_eq!(inc.first().map(|&(s, _, _)| s), Some(battery));

        mem.save_cbor(&cbor_path).expect("save cbor");
        let reloaded = AssociativeMemory::load_cbor(&cbor_path).expect("load cbor");
        let chain2 = reloaded.relation_chain(
            battery,
            &[SemanticRelationKind::DependsOn, SemanticRelationKind::LocatedIn],
            4,
        );
        assert_eq!(chain2, chain);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn grounded_wordnet_embedding_resists_non_hypernym_relation_drift() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();

        let grounded_init = deterministic_unit_vec(101, 16);
        let dog = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("domesticated canine".to_string()),
                Some("dog.n.01".to_string()),
                grounded_init.clone(),
                None,
                1,
            )
            .expect("insert grounded dog");
        mem.bind_lexeme_hebbian("hound", en.clone(), dog, 0.95);

        let loud = mem
            .induce_anchor_noun("loud", en.clone(), &deterministic_unit_vec(202, 16), 1)
            .expect("loud");
        let park = mem
            .induce_anchor_noun("park", en.clone(), &deterministic_unit_vec(303, 16), 1)
            .expect("park");
        let bark = mem
            .induce_anchor_noun("bark", en.clone(), &deterministic_unit_vec(404, 16), 1)
            .expect("bark");
        let animal = mem
            .induce_anchor_noun("animal", en.clone(), &deterministic_unit_vec(505, 16), 1)
            .expect("animal");

        mem.learn_definitional_relation(dog, SemanticRelationKind::HasProperty, loud, 0.5, 2);
        mem.learn_definitional_relation(dog, SemanticRelationKind::LocatedIn, park, 0.5, 3);
        mem.learn_definitional_relation(dog, SemanticRelationKind::Causes, bark, 0.5, 4);

        let after_non_hyp = mem.concept_embedding(dog).expect("emb").to_vec();
        assert!(
            cosine_similarity(&grounded_init, &after_non_hyp) >= 0.999,
            "non-Hypernym relations must not drift grounded WordNet embeddings"
        );
        assert_eq!(mem.typed_relations_for(dog).len(), 3);

        mem.learn_definitional_relation(dog, SemanticRelationKind::Hypernym, animal, 0.5, 5);
        let after_hyp = mem.concept_embedding(dog).expect("emb").to_vec();
        assert!(
            cosine_similarity(&grounded_init, &after_hyp) >= 0.98,
            "Hypernym relation should only gently nudge grounded WordNet embeddings"
        );

        let prov_init = deterministic_unit_vec(606, 16);
        let prov = mem
            .induce_provisional_concept("blorf", en, &prov_init, &[], 6)
            .expect("provisional");
        mem.learn_definitional_relation(prov, SemanticRelationKind::Hypernym, animal, 0.5, 7);
        let prov_after = mem.concept_embedding(prov).expect("prov emb").to_vec();
        assert!(
            cosine_similarity(&prov_after, mem.concept_embedding(animal).expect("animal"))
                > cosine_similarity(&prov_init, mem.concept_embedding(animal).expect("animal")),
            "provisional concepts should still align strongly toward their Hypernym target"
        );
    }

    #[test]
    fn consolidated_synapses_survive_hundreds_of_sleeps_while_noise_prunes() {
        let mut mem = AssociativeMemory::new(16);
        let a = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        let b = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        let noise = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Unknown,
                None,
                deterministic_unit_vec(3, 16),
                None,
                0,
            )
            .unwrap();

        mem.add_synapse(a, b, 0.72);
        mem.add_synapse(a, noise, 0.12);

        let mut wal_mem = mem.clone();
        let dir = std::env::temp_dir().join("neuroaxis_test_homeostasis_floor_wal");
        let _ = fs::remove_dir_all(&dir);
        crate::IncrementalMemoryStore::save_base(&dir, &mut wal_mem).expect("save base");

        let cfg = SleepConfig::default();
        for cycle in 1..=250u64 {
            mem.consolidate_sleep_at_cycle(&cfg, &[], cycle);
            wal_mem.consolidate_sleep_at_cycle(&cfg, &[], cycle);
        }

        let w_strong = mem.synapse_weight(a, b);
        assert!(
            w_strong >= cfg.homeostasis.consolidated_floor - 1e-6,
            "consolidated strong synapse should remain at or above floor {}, got {w_strong}",
            cfg.homeostasis.consolidated_floor
        );
        assert_eq!(
            mem.synapse_weight(a, noise),
            0.0,
            "weak noise synapse (< consolidated_floor) should decay and prune"
        );

        let wal_cfg = crate::WalConfig {
            max_wal_frames: 512,
            max_wal_bytes: 64 * 1024 * 1024,
        };
        crate::IncrementalMemoryStore::append_delta(&dir, &mut wal_mem, 250, &wal_cfg)
            .expect("append delta");
        let (reloaded, _) = crate::IncrementalMemoryStore::load_with_wal(&dir).expect("load wal");
        assert!(
            (reloaded.synapse_weight(a, b) - w_strong).abs() < 1e-5,
            "WAL replay must preserve floored synapse weights"
        );
        assert_eq!(reloaded.synapse_weight(a, noise), 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corpus_staging_generic_guard_sleep_pruning_and_contradiction_work() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();

        let dog = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("domesticated canine".to_string()),
                Some("n:02084071".to_string()),
                deterministic_unit_vec(71, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("dog", en.clone(), dog, 0.95);
        let case_c = mem.induce_anchor_noun("case", en.clone(), &[], 0).unwrap();
        let fur = mem.induce_anchor_noun("fur", en.clone(), &[], 0).unwrap();
        let mammal = mem.induce_anchor_noun("mammal", en.clone(), &[], 0).unwrap();
        let blip = mem.induce_anchor_noun("blip", en.clone(), &[], 0).unwrap();

        // 1. Generic-noun guard blocks `"dog is a case"` / `"dog has case"` in Corpus mode.
        assert_eq!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::Hypernym,
                case_c,
                0.4,
                1,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Rejected
        );
        assert_eq!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::HasProperty,
                case_c,
                0.4,
                1,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Rejected
        );

        // 2. Corpus single sighting of `"dog has fur"` stays staged & hidden until corroborated.
        assert_eq!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::HasProperty,
                fur,
                0.35,
                2,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Staged
        );
        assert!(mem.typed_relations_for(dog).is_empty());
        assert_eq!(mem.all_relations_for(dog).len(), 1);

        // Unseen candidate `"dog is a blip"` decays & prunes during sleep without corroboration.
        assert_eq!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::Hypernym,
                blip,
                0.4,
                2,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Staged
        );
        for step in 0..8 {
            mem.prune_relations_in_sleep(100 + step * 50);
        }
        assert!(
            mem.all_relations_for(dog)
                .iter()
                .all(|r| r.target != blip && r.target != fur),
            "uncorroborated corpus candidates should prune after aging in sleep"
        );

        // 3. Corroborated corpus sightings (2x) graduate into semantic Q&A, while grounded WordNet
        //    definition stays clean (`"domesticated canine"` without `"; has fur"` appended).
        assert_eq!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::HasProperty,
                fur,
                0.35,
                500,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Staged
        );
        assert!(matches!(
            mem.learn_relation_with_source_status(
                dog,
                SemanticRelationKind::HasProperty,
                fur,
                0.35,
                501,
                RelationSource::Corpus,
            ),
            RelationLearnStatus::Confirmed { .. }
        ));
        assert_eq!(mem.typed_relations_for(dog).len(), 1);
        assert_eq!(
            mem.concept(dog).and_then(|c| c.definition.as_deref()),
            Some("domesticated canine")
        );

        // 4. HumanDirect commits on 1 sighting and explicit contradiction removes/demotes it.
        mem.learn_definitional_relation(dog, SemanticRelationKind::Hypernym, mammal, 0.4, 502);
        assert_eq!(mem.typed_relations_for(dog).len(), 2);
        assert!(mem.contradict_relation(dog, Some(SemanticRelationKind::Hypernym), mammal, 503));
        assert!(mem
            .typed_relations_for(dog)
            .iter()
            .all(|&(rel, tgt, _)| !(rel == SemanticRelationKind::Hypernym && tgt == mammal)));
    }

    #[test]
    fn context_disambiguates_polysemous_banco_across_four_senses() {
        let mut mem = AssociativeMemory::new(32);
        let pt = LanguageTag::pt();

        let bench_ctx = deterministic_unit_vec(stable_hash(b"ctx:sentar"), 32);
        let money_ctx = deterministic_unit_vec(stable_hash(b"ctx:dinheiro"), 32);
        let eye_ctx = deterministic_unit_vec(stable_hash(b"ctx:olhos"), 32);
        let pay_ctx = deterministic_unit_vec(stable_hash(b"ctx:pagar"), 32);

        let sentar = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("sentar".to_string()),
                bench_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let dinheiro = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("dinheiro".to_string()),
                money_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let olhos = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("olhos".to_string()),
                eye_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let pagar = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("pagar".to_string()),
                pay_ctx.clone(),
                None,
                0,
            )
            .unwrap();

        let c_bench = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("banco de sentar".to_string()),
                bench_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let c_fin = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("banco de dinheiro".to_string()),
                money_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let c_eye = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("banco de olhos".to_string()),
                eye_ctx.clone(),
                None,
                0,
            )
            .unwrap();
        let c_bancar = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("eu bancar".to_string()),
                pay_ctx.clone(),
                None,
                0,
            )
            .unwrap();

        mem.bind_lexeme_hebbian("banco", pt.clone(), c_bench, 0.90);
        mem.bind_lexeme_hebbian("banco", pt.clone(), c_fin, 0.88);
        mem.bind_lexeme_hebbian("banco", pt.clone(), c_eye, 0.87);
        mem.bind_lexeme_hebbian("bancar", pt.clone(), c_bancar, 0.90);

        mem.add_synapse(c_bench, sentar, 0.85);
        mem.add_synapse(c_fin, dinheiro, 0.85);
        mem.add_synapse(c_eye, olhos, 0.85);
        mem.add_synapse(c_bancar, pagar, 0.85);

        assert_eq!(
            mem.resolve_lexeme_in_context(&pt, "banco", Some(PartOfSpeech::Noun), &bench_ctx, &[(sentar, 0.9)])[0].0,
            c_bench
        );
        assert_eq!(
            mem.resolve_lexeme_in_context(&pt, "banco", Some(PartOfSpeech::Noun), &money_ctx, &[(dinheiro, 0.9)])[0].0,
            c_fin
        );
        assert_eq!(
            mem.resolve_lexeme_in_context(&pt, "banco", Some(PartOfSpeech::Noun), &eye_ctx, &[(olhos, 0.9)])[0].0,
            c_eye
        );
        assert_eq!(
            mem.resolve_lexeme_in_context(&pt, "banco", Some(PartOfSpeech::Verb), &pay_ctx, &[(pagar, 0.9)])[0].0,
            c_bancar
        );
        assert_eq!(mem.all_senses_for(&pt, "banco").len(), 4);
    }

    #[test]
    fn sense_fission_splits_orthogonal_contexts_without_surface_hash_and_reconciles_converged() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let pt = LanguageTag::pt();

        let make_basis_vec = |start: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            for slot in v.iter_mut().skip(start).take(12) {
                *slot = 1.0;
            }
            l2_normalize(&v)
        };

        let ctx_a = make_basis_vec(0);
        let ctx_b = make_basis_vec(16);
        let ctx_c = make_basis_vec(32);

        let madeira = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_a.clone(), None, 0)
            .unwrap();
        let praca = mem
            .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, ctx_a.clone(), None, 0)
            .unwrap();
        let dinheiro = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_b.clone(), None, 0)
            .unwrap();
        let conta = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, ctx_b.clone(), None, 0)
            .unwrap();
        let cornea = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_c.clone(), None, 0)
            .unwrap();
        let doacao = mem
            .insert_concept(SemanticCategory::Action, PartOfSpeech::Noun, None, ctx_c.clone(), None, 0)
            .unwrap();

        let c_bench = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, Some("banco madeira".to_string()), ctx_a.clone(), None, 0)
            .unwrap();
        mem.bind_lexeme_hebbian("banco", pt.clone(), c_bench, 0.90);
        mem.add_synapse(c_bench, madeira, 0.8);
        mem.add_synapse(c_bench, praca, 0.8);

        let nbrs_b = vec![(dinheiro, 0.9), (conta, 0.9)];
        let nbrs_c = vec![(cornea, 0.9), (doacao, 0.9)];

        // 1-off orthogonal context must not immediately split on matching POS.
        let one_off = mem
            .evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &ctx_b, &nbrs_b, 1, true)
            .unwrap();
        assert!(one_off.is_none());

        // 2nd consistent sighting triggers fission without hash("banco") contamination.
        let c_fin = mem
            .evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &ctx_b, &nbrs_b, 2, true)
            .unwrap()
            .expect("second consistent orthogonal sighting splits sense");
        assert_ne!(c_fin, c_bench);
        let cos_ab = cosine_similarity(
            mem.concept_embedding(c_bench).unwrap(),
            mem.concept_embedding(c_fin).unwrap(),
        );
        assert!(
            cos_ab < 0.25,
            "split embedding must stay orthogonal without surface-hash bleed, got cos={cos_ab}"
        );

        // Enforce MAX_SENSES_PER_SURFACE cap.
        mem.evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &ctx_c, &nbrs_c, 3, true).unwrap();
        let c_eye = mem
            .evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &ctx_c, &nbrs_c, 4, true)
            .unwrap()
            .expect("third orthogonal sense splits");
        for k in 0..10u64 {
            let mut extra = vec![0.0f32; dim];
            let offset = (48 + ((k as usize * 3) % 12)) % dim;
            extra[offset] = 1.0;
            extra[(offset + 1) % dim] = 1.0;
            let n_vec = l2_normalize(&extra);
            let n1 = mem.insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, n_vec.clone(), None, 5).unwrap();
            let n2 = mem.insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, n_vec.clone(), None, 5).unwrap();
            let _ = mem.evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &n_vec, &[(n1, 0.9), (n2, 0.9)], 10 + k * 2, true);
            let _ = mem.evaluate_sense_fission("banco", &pt, Some(PartOfSpeech::Noun), SemanticCategory::Unknown, &n_vec, &[(n1, 0.9), (n2, 0.9)], 11 + k * 2, true);
        }
        assert!(mem.lookup_lexeme(&pt, "banco").unwrap().len() <= MAX_SENSES_PER_SURFACE);

        // Sleep convergence merges an accidental provisional split back when embeddings converge.
        let mut mem_conv = AssociativeMemory::new(dim);
        let n_base = mem_conv.insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_a.clone(), None, 0).unwrap();
        let n_nbr = mem_conv.insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, ctx_a.clone(), None, 0).unwrap();
        let split_dup = mem_conv
            .induce_polysemous_sense("banco", pt.clone(), PartOfSpeech::Noun, SemanticCategory::Unknown, &ctx_a, &[(n_nbr, 0.9)], 1)
            .unwrap_or(c_eye);
        mem_conv.bind_lexeme_hebbian("banco", pt.clone(), n_base, 0.90);
        assert_eq!(mem_conv.all_senses_for(&pt, "banco").len(), 2);
        let rep = mem_conv.consolidate_sleep_at_cycle_and_epoch(&SleepConfig::default(), &[], 1, 2);
        assert_eq!(rep.unified_concepts.len(), 1);
        assert_eq!(mem_conv.canonical_id(split_dup), mem_conv.canonical_id(n_base));
    }

    #[test]
    fn bulk_dictionary_relations_index_o1_and_survive_sleep() {
        let mut mem = AssociativeMemory::new(16);
        let cat = mem.insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, None, deterministic_unit_vec(1, 16), None, 0).unwrap();
        let feline = mem.insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, None, deterministic_unit_vec(2, 16), None, 0).unwrap();
        let claw = mem.insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, deterministic_unit_vec(3, 16), None, 0).unwrap();

        let inserted = mem.seed_dictionary_relations_bulk(&[
            (cat, SemanticRelationKind::Hypernym, feline, 0.85),
            (claw, SemanticRelationKind::PartOf, cat, 0.80),
            (cat, SemanticRelationKind::Hypernym, feline, 0.85),
        ]);
        assert_eq!(inserted, 2);
        assert_eq!(mem.relations_for(cat).len(), 1);
        assert_eq!(mem.hypernym_chain(cat, 3), vec![(feline, SemanticRelationKind::Hypernym)]);
        assert_eq!(mem.relation_chain(claw, &[SemanticRelationKind::PartOf], 3), vec![(cat, SemanticRelationKind::PartOf)]);

        for step in 0..10 {
            mem.prune_relations_in_sleep(100 + step * 50);
        }
        assert_eq!(mem.relations_for(cat).len(), 1);
        assert_eq!(mem.relations_for(claw).len(), 1);
    }

    #[test]
    fn recall_suppresses_stop_words_and_damps_high_degree_story_hubs() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        let query_seed = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 16),
                None,
                0,
            )
            .unwrap();
        let was_hub = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(2, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("was", en.clone(), was_hub, 0.96);

        let noisy_hub = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::ProperNoun,
                None,
                deterministic_unit_vec(3, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("max_hub", en.clone(), noisy_hub, 0.94);

        let semantic_nbr = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(4, 16),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("kitten", en.clone(), semantic_nbr, 0.94);

        // Give `noisy_hub` degree ~180 while `semantic_nbr` is specific (degree <= 4).
        for k in 0..180u64 {
            let sp = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    deterministic_unit_vec(100 + k, 16),
                    None,
                    0,
                )
                .unwrap();
            mem.add_synapse(noisy_hub, sp, 0.5);
        }

        mem.add_synapse(query_seed, was_hub, 0.95);
        mem.add_synapse(query_seed, noisy_hub, 0.90);
        mem.add_synapse(query_seed, semantic_nbr, 0.65);

        let (_, recalls) = mem.recall(
            &deterministic_unit_vec(1, 16),
            &[(query_seed, 1.0)],
            &en,
            5,
        );
        let labels: Vec<&str> = recalls.iter().map(|(_, l, _)| l.as_str()).collect();
        assert!(!labels.contains(&"was"), "stop-word must be suppressed: {labels:?}");
        assert_eq!(
            labels.first().copied(),
            Some("kitten"),
            "specific neighbor must outrank high-degree hub: {labels:?}"
        );
    }

    #[test]
    fn sleep_cross_lingual_abstract_alignment_unifies_pt_to_en_without_merging_loanwords() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        assert!(
            mem.cross_lingual_suffix_bridges().is_empty(),
            "AssociativeMemory::new must start with zero hardcoded suffix bridges (M140-4)"
        );
        mem.register_cross_lingual_suffix_bridges(vec![
            CrossLingualSuffixBridge {
                src_suffix: "dade".to_string(),
                dst_suffix: "ty".to_string(),
                support: 0,
            },
            CrossLingualSuffixBridge {
                src_suffix: "ia".to_string(),
                dst_suffix: "y".to_string(),
                support: 0,
            },
            CrossLingualSuffixBridge {
                src_suffix: "ica".to_string(),
                dst_suffix: "ic".to_string(),
                support: 0,
            },
        ]);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        // Grounded EN WordNet concepts (created with smaller or even larger IDs than PT nodes).
        let pt_liberdade = mem
            .insert_concept(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                None,
                deterministic_unit_vec(10, dim),
                None,
                1,
            )
            .unwrap();
        let pt_energia = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(11, dim),
                None,
                1,
            )
            .unwrap();
        let pt_musica = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(12, dim),
                None,
                1,
            )
            .unwrap();
        let pt_sun_loan = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(13, dim),
                None,
                1,
            )
            .unwrap();
        let pt_rust_loan = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(14, dim),
                None,
                1,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("liberdade", pt.clone(), pt_liberdade, 0.90);
        mem.bind_lexeme_hebbian("energia", pt.clone(), pt_energia, 0.90);
        mem.bind_lexeme_hebbian("música", pt.clone(), pt_musica, 0.90);
        mem.bind_lexeme_hebbian("sun", pt.clone(), pt_sun_loan, 0.88);
        mem.bind_lexeme_hebbian("rust", pt.clone(), pt_rust_loan, 0.88);

        let en_freedom = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("the condition of being free".to_string()),
                Some("wn:freedom".to_string()),
                deterministic_unit_vec(20, dim),
                None,
                0,
            )
            .unwrap();
        let en_energy = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("the capacity for doing work".to_string()),
                Some("wn:energy".to_string()),
                deterministic_unit_vec(21, dim),
                None,
                0,
            )
            .unwrap();
        let en_music = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("an artistic form of auditory communication".to_string()),
                Some("wn:music".to_string()),
                deterministic_unit_vec(22, dim),
                None,
                0,
            )
            .unwrap();
        let en_sun = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("the star at the center of our planetary system".to_string()),
                Some("wn:sun".to_string()),
                deterministic_unit_vec(23, dim),
                None,
                0,
            )
            .unwrap();
        let en_rust = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("iron oxide coating".to_string()),
                Some("wn:rust".to_string()),
                deterministic_unit_vec(24, dim),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("freedom", en.clone(), en_freedom, 0.95);
        mem.bind_lexeme_hebbian("liberty", en.clone(), en_freedom, 0.95);
        mem.bind_lexeme_hebbian("energy", en.clone(), en_energy, 0.95);
        mem.bind_lexeme_hebbian("music", en.clone(), en_music, 0.95);
        mem.bind_lexeme_hebbian("sun", en.clone(), en_sun, 0.95);
        mem.bind_lexeme_hebbian("rust", en, en_rust, 0.95);

        let rep = mem.consolidate_sleep_at_cycle_and_epoch(&SleepConfig::default(), &[], 1, 20);
        assert_eq!(rep.unified_concepts.len(), 3, "unified: {:?}", rep.unified_concepts);

        // Even when PT had lower raw ConceptId, grounded EN ConceptId must be kept!
        assert_eq!(mem.canonical_id(pt_liberdade), en_freedom);
        assert_eq!(mem.canonical_id(pt_energia), en_energy);
        assert_eq!(mem.canonical_id(pt_musica), en_music);
        assert_eq!(mem.label_for(en_freedom, &pt), "liberdade");
        assert_eq!(mem.label_for(en_energy, &pt), "energia");
        assert_eq!(mem.label_for(en_music, &pt), "música");

        // Identical English loanwords/homographs MUST remain separate.
        assert_ne!(mem.canonical_id(pt_sun_loan), en_sun);
        assert_ne!(mem.canonical_id(pt_rust_loan), en_rust);
    }

    #[test]
    fn timestamped_episodes_roundtrip_cbor_and_wal_with_legacy_defaults() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let ts_ep1 = 1_750_000_100u64;
        let ts_ep2 = 1_750_000_250u64;
        let beach = mem
            .lookup_lexeme(&LanguageTag::en(), "beach")
            .unwrap()[0]
            .0;

        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(101, dim),
            vec![(beach, 0.9)],
            0.5,
            10,
            vec![ModalityId::vision()],
            ts_ep1,
        );

        let dir = std::env::temp_dir().join("neuroaxis_test_m21a_wal");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let wal_cfg = crate::journal::WalConfig::default();
        crate::journal::IncrementalMemoryStore::save_base(&dir, &mut mem).unwrap();

        // Append a second timestamped episode via delta WAL frame.
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(102, dim),
            vec![(beach, 1.0)],
            0.7,
            15,
            vec![ModalityId::text(), ModalityId::time()],
            ts_ep2,
        );
        let _ = crate::journal::IncrementalMemoryStore::append_delta(&dir, &mut mem, 15, &wal_cfg)
            .unwrap();

        let (reloaded, rep) = crate::journal::IncrementalMemoryStore::load_with_wal(&dir).unwrap();
        assert_eq!(rep.replayed_frames, 1);
        assert_eq!(reloaded.last_observed_unix_secs(), ts_ep2);
        assert_eq!(reloaded.episode_count(), 2);
        assert_eq!(reloaded.episodes()[0].timestamp_unix_secs, ts_ep1);
        assert_eq!(reloaded.episodes()[1].timestamp_unix_secs, ts_ep2);
        assert!(reloaded.episodes()[1].modalities.contains(&ModalityId::time()));

        // Verify serde/CBOR backwards-compatibility when new timestamp fields are omitted.
        let legacy_json = serde_json::json!({
            "context_vec": vec![0.0f32; dim],
            "active_concepts": [],
            "prediction_surprise": 0.25,
            "origin_epoch": 3,
            "replay_count": 0,
            "consolidated": false,
            "modalities": []
        });
        let legacy_ep: EpisodicTrace = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy_ep.timestamp_unix_secs, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recency_weighted_hopfield_prefers_newer_matching_episode() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        let old_vec = deterministic_unit_vec(10, dim);
        let new_vec = deterministic_unit_vec(20, dim);
        let query = blend_unit_vecs(&[(&old_vec, 1.0), (&new_vec, 1.0)], dim);

        let now = 1_750_010_000u64;
        mem.store_episodic_trace_with_modalities_and_timestamp(
            old_vec.clone(),
            Vec::new(),
            0.5,
            1,
            vec![ModalityId::text()],
            now - 86_400,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            new_vec.clone(),
            Vec::new(),
            0.5,
            2,
            vec![ModalityId::text()],
            now - 10,
        );

        let uniform = mem.hopfield_retrieve(&query, 2.0);
        let recency = mem.hopfield_retrieve_recency_weighted(&query, 2.0, now, 2.5, 3600.0);
        let sim_new_rec = neuroaxis_core::cosine_similarity(&recency, &new_vec);
        let sim_old_rec = neuroaxis_core::cosine_similarity(&recency, &old_vec);
        let sim_new_uni = neuroaxis_core::cosine_similarity(&uniform, &new_vec);
        assert!(
            sim_new_rec > sim_old_rec && sim_new_rec > sim_new_uni + 0.1,
            "expected recency retrieval to prefer newer trace: new={sim_new_rec}, old={sim_old_rec}, uni={sim_new_uni}"
        );
    }

    #[test]
    fn temporal_episode_ordering_queries_before_after_and_pairs() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let forest = mem.lookup_lexeme(&en, "forest").unwrap()[0].0;
        let ocean = mem.lookup_lexeme(&en, "ocean").unwrap()[0].0;

        let t0 = 1_750_000_000u64;
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(1, dim),
            vec![(beach, 1.0)],
            0.3,
            1,
            vec![ModalityId::vision()],
            t0,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(2, dim),
            vec![(forest, 1.0)],
            0.4,
            2,
            vec![ModalityId::text()],
            t0 + 60,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(3, dim),
            vec![(ocean, 1.0)],
            0.5,
            3,
            vec![ModalityId::audio()],
            t0 + 180,
        );

        let latest = mem.latest_episode_for_concept(forest).unwrap();
        assert_eq!(latest.timestamp_unix_secs, t0 + 60);

        let before = mem.episodes_before_concept(ocean, 4);
        assert_eq!(before.len(), 2);
        assert_eq!(before[0].timestamp_unix_secs, t0 + 60);
        assert_eq!(before[1].timestamp_unix_secs, t0);

        let after = mem.episodes_after_concept(beach, 4);
        assert_eq!(after.len(), 2);
        assert_eq!(after[0].timestamp_unix_secs, t0 + 60);
        assert_eq!(after[1].timestamp_unix_secs, t0 + 180);

        let pairs = mem.timestamped_episode_pairs(16);
        assert!(!pairs.is_empty());
        assert!(pairs.iter().all(|&(i, j, dt)| i < j && dt > 0.0));
        assert!(pairs.iter().any(|&(i, j, dt)| i == 0 && j == 2 && (dt - 180.0).abs() < 1e-3));
    }

    #[test]
    fn dirty_vram_modality_tracking_records_inserts_unification_and_quarantine_expiry() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let audio_mod = ModalityId::audio();
        let vis_mod = ModalityId::vision();
        let text_mod = ModalityId::text();

        // Drain seed baseline.
        let _ = mem.take_dirty_vram_modality_updates();

        // Text prototype writes are ignored by non-text VRAM dirty tracking.
        let v_txt = deterministic_unit_vec(11, dim);
        mem.set_modality_prototype(beach, text_mod, v_txt).unwrap();
        let (up0, rem0) = mem.take_dirty_vram_modality_updates();
        assert!(up0.is_empty() && rem0.is_empty());

        // Non-text perceptual prototype & match_or_induce_perceptual_concept_with_hint work cleanly.
        let v_aud = deterministic_unit_vec(22, dim);
        let (cid_aud, _, induced_aud) = mem
            .match_or_induce_perceptual_concept_with_hint(
                audio_mod.clone(),
                &v_aud,
                0.70,
                &[],
                1,
                Some(None),
            )
            .unwrap();
        assert!(induced_aud);
        let (up1, rem1) = mem.take_dirty_vram_modality_updates();
        assert!(up1.contains(&(cid_aud, audio_mod.clone())));
        assert!(rem1.is_empty());

        // Precomputed hit re-identifies identically.
        let (hit_id, hit_sim, induced_again) = mem
            .match_or_induce_perceptual_concept_with_hint(
                audio_mod.clone(),
                &v_aud,
                0.70,
                &[],
                2,
                Some(Some((cid_aud, 0.98))),
            )
            .unwrap();
        assert!(!induced_again);
        assert_eq!(hit_id, cid_aud);
        assert!((hit_sim - 0.98).abs() < 1e-5);
        let _ = mem.take_dirty_vram_modality_updates();

        // Unification records removal rebuild trigger for the migrated modality.
        let v_vis = deterministic_unit_vec(33, dim);
        let (cid_vis, _, _) = mem
            .match_or_induce_perceptual_concept(vis_mod.clone(), &v_vis, 0.60, &[], 3)
            .unwrap();
        let _ = mem.take_dirty_vram_modality_updates();
        assert!(mem.record_explicit_identity(beach, cid_vis, 4));
        let merged = mem.unify_concepts_in_sleep(&SleepConfig::default());
        assert!(!merged.is_empty());
        let (_up2, rem2) = mem.take_dirty_vram_modality_updates();
        assert!(rem2.contains(&vis_mod));

        // Quarantine expiry records removal rebuild trigger cleanly.
        let q_cfg = QuarantineConfig {
            enabled: true,
            promote_min_sightings: 5,
            max_unpromoted_sleep_cycles: 1,
            max_noise_sleep_cycles: 1,
            max_quarantined_concepts: 1024,
            ..QuarantineConfig::default()
        };
        let _ = mem.take_dirty_vram_modality_updates();
        let rep = mem.sweep_quarantine_in_sleep(&q_cfg, 50);
        assert!(rep.expired_ids.contains(&cid_aud));
        let (_up3, rem3) = mem.take_dirty_vram_modality_updates();
        assert!(rem3.contains(&audio_mod));
    }

    #[test]
    fn one_off_induction_synapse_decays_below_consolidated_floor_while_repeated_survives() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let ocean = mem.lookup_lexeme(&en, "ocean").unwrap()[0].0;

        let transient = mem
            .induce_provisional_concept("oneoff_noise_edge", en.clone(), &[], &[(beach, 1.0)], 1)
            .expect("induce transient");
        let w_init = mem.synapse_weight(transient, beach);
        assert!(
            w_init > 0.05 && w_init < default_consolidated_floor(),
            "single-sighting induction synapse must start below consolidated floor, got {w_init}"
        );

        let recurrent = mem
            .induce_provisional_concept("recurrent_edge", en, &[], &[(ocean, 1.0)], 1)
            .expect("induce recurrent");
        for _ in 0..3 {
            mem.strengthen_hebbian(&[(recurrent, 1.0), (ocean, 1.0)], 0.08, 0.0);
        }
        assert!(
            mem.synapse_weight(recurrent, ocean) >= default_consolidated_floor(),
            "corroborated synapse must cross consolidated floor"
        );

        let mut cfg = SleepConfig::default();
        cfg.quarantine.enabled = false;
        for cycle in 1..=120u64 {
            mem.consolidate_sleep_at_cycle(&cfg, &[], cycle);
        }

        assert_eq!(
            mem.synapse_weight(transient, beach),
            0.0,
            "uncorroborated induction edge must decay and prune"
        );
        assert!(
            mem.synapse_weight(recurrent, ocean) >= cfg.homeostasis.consolidated_floor - 1e-6,
            "corroborated induction edge must stay at or above consolidated floor"
        );
    }

    #[test]
    fn recall_excludes_quarantined_and_provisional_concepts() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_emb = mem.concept_embedding(beach).unwrap().to_vec();

        let prov = mem
            .induce_provisional_concept("junk_prov_tok", en.clone(), &[], &[(beach, 1.0)], 1)
            .expect("induce provisional");
        assert!(mem.is_quarantined_or_provisional(prov));

        let seagull = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(777, 32),
                None,
                1,
            )
            .expect("insert grounded concept");
        mem.bind_lexeme_hebbian("seagull", en.clone(), seagull, 0.92);
        mem.add_synapse(beach, seagull, 0.65);

        let (_, recalls) = mem.recall_with_candidates(
            &beach_emb,
            &[(beach, 1.0)],
            &en,
            5,
            &[(prov, 0.99), (seagull, 0.70)],
            None,
        );
        let ids: Vec<ConceptId> = recalls.iter().map(|(c, _, _)| *c).collect();
        assert!(
            !ids.contains(&prov),
            "quarantined/provisional concept must not appear in recall: {recalls:?}"
        );
        assert!(
            ids.contains(&seagull),
            "promoted/grounded neighbor must still recall normally: {recalls:?}"
        );
    }

    #[test]
    fn sleep_reconciles_overfissioned_senses_with_shared_neighbors() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        assert!(
            mem.cross_lingual_suffix_bridges().is_empty(),
            "AssociativeMemory::new must start with zero hardcoded suffix bridges (M140-4)"
        );
        mem.register_cross_lingual_suffix_bridges(vec![
            CrossLingualSuffixBridge {
                src_suffix: "dade".to_string(),
                dst_suffix: "ty".to_string(),
                support: 0,
            },
            CrossLingualSuffixBridge {
                src_suffix: "ia".to_string(),
                dst_suffix: "y".to_string(),
                support: 0,
            },
            CrossLingualSuffixBridge {
                src_suffix: "ica".to_string(),
                dst_suffix: "ic".to_string(),
                support: 0,
            },
        ]);
        let en = LanguageTag::en();

        let rain_base = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("water falling in drops".to_string()),
                Some("n:11501381".to_string()),
                deterministic_unit_vec(1, dim),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("rain", en.clone(), rain_base, 0.96);

        let cloud = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, dim),
                None,
                0,
            )
            .unwrap();
        let storm = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(3, dim),
                None,
                0,
            )
            .unwrap();
        mem.add_synapse(rain_base, cloud, 0.80);
        mem.add_synapse(rain_base, storm, 0.80);

        let split_rain = mem
            .induce_polysemous_sense(
                "rain",
                en.clone(),
                PartOfSpeech::Noun,
                SemanticCategory::Unknown,
                &deterministic_unit_vec(99, dim),
                &[],
                1,
            )
            .unwrap();
        mem.add_synapse(split_rain, cloud, 0.30);
        mem.add_synapse(split_rain, storm, 0.30);
        assert_eq!(mem.all_senses_for(&en, "rain").len(), 2);

        let rep = mem.consolidate_sleep_at_cycle_and_epoch(&SleepConfig::default(), &[], 1, 2);
        assert!(
            !rep.unified_concepts.is_empty(),
            "expected shared-neighbor sense split to unify in sleep"
        );
        assert_eq!(mem.canonical_id(split_rain), mem.canonical_id(rain_base));
        assert_eq!(mem.all_senses_for(&en, "rain").len(), 1);
    }

    #[test]
    fn episodes_before_any_concept_finds_alternate_sense_episodes() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let ocean = mem.lookup_lexeme(&en, "ocean").unwrap()[0].0;
        let forest_primary = mem.lookup_lexeme(&en, "forest").unwrap()[0].0;

        let forest_alt = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                Some("alt forest".to_string()),
                deterministic_unit_vec(88, 32),
                None,
                1,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("forest", en, forest_alt, 0.72);

        mem.store_episodic_trace(deterministic_unit_vec(10, 32), vec![(beach, 1.0)], 0.5, 1);
        mem.store_episodic_trace(deterministic_unit_vec(11, 32), vec![(forest_alt, 1.0)], 0.5, 2);
        mem.store_episodic_trace(deterministic_unit_vec(12, 32), vec![(ocean, 1.0)], 0.5, 3);

        assert!(mem.episodes_before_concept(forest_primary, 3).is_empty());
        let before = mem.episodes_before_any_concept(&[forest_primary, forest_alt], 3);
        assert_eq!(before.len(), 1);
        assert!(before[0].active_concepts.iter().any(|&(c, _)| c == beach));

        let after = mem.episodes_after_any_concept(&[forest_primary, forest_alt], 3);
        assert_eq!(after.len(), 1);
        assert!(after[0].active_concepts.iter().any(|&(c, _)| c == ocean));
    }

    #[test]
    fn corpus_induced_concept_needs_second_document_before_recall() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_emb = mem.concept_embedding(beach).unwrap().to_vec();
        let mut cfg = SleepConfig::default();
        cfg.quarantine.max_corpus_unpromoted_sleep_cycles = 3;

        let corroborated = mem
            .induce_concept("zorbexton", en.clone(), PartOfSpeech::ProperNoun, SemanticCategory::Location, &[], &[(beach, 1.0)], 1)
            .unwrap();
        mem.quarantine_corpus_induced(corroborated, 1);
        let one_off = mem
            .induce_concept("quelmarith", en.clone(), PartOfSpeech::ProperNoun, SemanticCategory::Location, &[], &[(beach, 1.0)], 1)
            .unwrap();
        mem.quarantine_corpus_induced(one_off, 1);
        assert!(mem.is_quarantined(corroborated) && mem.is_quarantined(one_off));
        assert!(!mem.concept(corroborated).unwrap().provisional);

        let recall_ids = |m: &AssociativeMemory| -> Vec<ConceptId> {
            m.recall_with_candidates(&beach_emb, &[(beach, 1.0)], &en, 8, &[(corroborated, 0.9), (one_off, 0.9)], None)
                .1
                .into_iter()
                .map(|(c, _, _)| c)
                .collect()
        };
        assert!(!recall_ids(&mem).contains(&corroborated));

        // Repeated mentions inside the same document do not count as corroboration.
        mem.touch_concept_sighting(corroborated, 2);
        mem.touch_concept_sighting(corroborated, 3);
        mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 1, 4);
        assert!(mem.is_quarantined(corroborated), "same-document repeats must not promote");

        // A sighting in a second, independent document promotes it at the next sleep.
        mem.begin_new_document();
        mem.touch_concept_sighting(corroborated, 5);
        mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 2, 6);
        assert!(!mem.is_quarantined(corroborated));
        assert!(recall_ids(&mem).contains(&corroborated));

        // The uncorroborated one-off expires after the corpus TTL.
        mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 3, 7);
        assert!(mem.concept(one_off).is_none(), "uncorroborated corpus concept must expire");
        assert!(mem.concept(corroborated).is_some());
    }

    #[test]
    fn corpus_concept_survives_on_live_edges_and_promotes_via_cross_modal_hebbian_edge() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let cfg = SleepConfig::default();

        let word = mem
            .induce_concept("zorbexton", en, PartOfSpeech::Noun, SemanticCategory::PhysicalObject, &[], &[(beach, 1.0)], 1)
            .unwrap();
        mem.quarantine_corpus_induced(word, 1);

        // Seen only in one text document, no re-sightings: still alive while its edge lives,
        // instead of being cut by a short fixed TTL.
        for cycle in 1..=8u64 {
            mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], cycle, 1 + cycle);
        }
        assert!(mem.concept(word).is_some(), "concept with live Hebbian edges must survive");
        assert!(mem.is_quarantined(word));

        // Later co-activated with a sound: the cross-modal edge consolidates past the floor.
        let (sound, _, induced) = mem
            .match_or_induce_perceptual_concept(ModalityId::audio(), &deterministic_unit_vec(4242, 32), 0.70, &[], 20)
            .unwrap();
        assert!(induced);
        for _ in 0..3 {
            mem.strengthen_hebbian(&[(word, 1.0), (sound, 1.0)], 0.08, 0.0);
        }
        assert!(mem.synapse_weight(word, sound) >= cfg.quarantine.promote_min_synapse_weight);
        mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 9, 21);
        assert!(
            !mem.is_quarantined(word),
            "cross-modal consolidated edge must promote even within a single text document"
        );
    }

    #[test]
    fn orphaned_induced_concept_is_pruned_once_hebbian_edges_decay() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let ocean = mem.lookup_lexeme(&en, "ocean").unwrap()[0].0;
        let mut cfg = SleepConfig::default();
        cfg.quarantine.orphan_prune_grace_epochs = 100;

        // Trusted (non-quarantined) inductions: one never reinforced, one consolidated.
        let fading = mem
            .induce_concept("plimbarak", en.clone(), PartOfSpeech::Noun, SemanticCategory::Abstract, &[], &[(beach, 1.0)], 1)
            .unwrap();
        let kept = mem
            .induce_concept("vostrelle", en, PartOfSpeech::Noun, SemanticCategory::Abstract, &[], &[(ocean, 1.0)], 1)
            .unwrap();
        for _ in 0..3 {
            mem.strengthen_hebbian(&[(kept, 1.0), (ocean, 1.0)], 0.08, 0.0);
        }
        // `Abstract` anchors (`concept`/`idea`) are absent from the seed lexicon, so only
        // co-occurrence evidence links these concepts.
        assert_eq!(mem.synapse_degree_and_max(fading).0, 1);
        assert!(!mem.is_quarantined(fading) && !mem.is_quarantined(kept));

        // Grace window protects young concepts even once they are edgeless.
        for cycle in 1..=40u64 {
            mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], cycle, 50);
        }
        assert!(mem.concept(fading).is_some(), "grace window must protect young concepts");

        mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 41, 500);
        assert!(mem.concept(fading).is_none(), "edgeless induced concept must be pruned");
        assert!(mem.concept(kept).is_some(), "consolidated induced concept must survive");
        assert!(mem.concept(beach).is_some(), "seed lexicon concepts are never orphan-pruned");
    }

    #[test]
    fn label_for_o1_fallback_resolves_third_language_across_bind_unify_and_cbor() {
        let mut mem = seed_english_lexicon(32);
        let es = LanguageTag::new("es");
        let en = LanguageTag::en();
        let (c_nameless, _, induced) = mem
            .match_or_induce_perceptual_concept(
                ModalityId::vision(),
                &deterministic_unit_vec(9001, 32),
                0.70,
                &[],
                1,
            )
            .unwrap();
        assert!(induced);
        mem.bind_lexeme_hebbian("mariposa", es.clone(), c_nameless, 0.90);
        // Querying in English when only Spanish is bound must hit O(1) any_label_index.
        assert_eq!(mem.label_for(c_nameless, &en), "mariposa");

        // Survives CBOR save/load roundtrip.
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m30_any_label_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&tmp).unwrap();
        let reloaded = AssociativeMemory::load_cbor(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(reloaded.label_for(c_nameless, &en), "mariposa");
    }

    #[test]
    fn unify_concepts_in_sleep_preserves_grounded_lexicon_embedding() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        // Mark as a grounded WordNet synset (matching hydrated WordNet concepts).
        mem.concepts.get_mut(&beach).unwrap().synset_key = Some("n:09217230".to_string());
        let orig_emb = mem.concept_embedding(beach).unwrap().to_vec();

        let proto = deterministic_unit_vec(7777, 32);
        let (vis_id, _, induced) = mem
            .match_or_induce_perceptual_concept(ModalityId::vision(), &proto, 0.70, &[], 1)
            .unwrap();
        assert!(induced);
        mem.record_explicit_identity(beach, vis_id, 1);

        let cfg = SleepConfig::default();
        let report = mem.consolidate_sleep_at_cycle_and_epoch(&cfg, &[], 1, 2);
        assert!(
            !report.unified_concepts.is_empty(),
            "explicit identity teaching must unify nameless percept into beach"
        );
        assert_eq!(mem.canonical_id(vis_id), beach);
        let after_emb = mem.concept_embedding(beach).unwrap();
        let cos = cosine_similarity(&orig_emb, after_emb);
        assert!(
            (cos - 1.0).abs() < 1e-5,
            "grounded WordNet/seed embedding must not drift on sleep unification (cos={cos})"
        );
        assert!(
            mem.modality_prototype(beach, &ModalityId::vision()).is_some(),
            "absorbed vision prototype must still migrate onto grounded keep concept"
        );
    }

    #[test]
    fn valence_weighted_sleep_replay_prioritizes_pain_and_roundtrips_cbor() {
        let mut mem = seed_english_lexicon(32);
        let cids: Vec<ConceptId> = mem.concept_order().iter().copied().take(3).collect();
        let v0 = deterministic_unit_vec(1001, 32);
        let v1 = deterministic_unit_vec(1002, 32);
        let v2 = deterministic_unit_vec(1003, 32);

        // Neutral episode (index 0), high-joy episode (index 1), high-pain episode (index 2).
        mem.store_episodic_trace_with_affect(
            v0,
            vec![(cids[0], 1.0)],
            0.25,
            1,
            vec![ModalityId::text()],
            100,
            0.0,
            0.0,
        );
        mem.store_episodic_trace_with_affect(
            v1,
            vec![(cids[1], 1.0)],
            0.25,
            2,
            vec![ModalityId::text()],
            101,
            0.85,
            0.0,
        );
        mem.store_episodic_trace_with_affect(
            v2,
            vec![(cids[2], 1.0)],
            0.25,
            3,
            vec![ModalityId::sensor()],
            102,
            -1.25,
            1.35,
        );

        let top = mem.select_sleep_replay_indices(3);
        assert_eq!(top, vec![2, 1, 0], "pain > joy > neutral replay priority");

        let tmp = std::env::temp_dir().join(format!("neuroaxis_m32_affect_{}.cbor", std::process::id()));
        mem.save_cbor(&tmp).expect("save cbor");
        let reloaded = AssociativeMemory::load_cbor(&tmp).expect("load cbor");
        let _ = std::fs::remove_file(&tmp);

        let eps = reloaded.episodes();
        assert_eq!(eps.len(), 3);
        assert!((eps[2].affect_pain - 1.35).abs() < 1e-5);
        assert!((eps[2].affect_valence - (-1.25)).abs() < 1e-5);
        assert_eq!(reloaded.select_sleep_replay_indices(3), vec![2, 1, 0]);
    }

    #[test]
    fn spaced_exercise_grows_stability_and_entrenchment_over_massed_repetition() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let emb = deterministic_unit_vec(701, 32);
        let spaced = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("spaced_item".to_string()),
                emb.clone(),
                None,
                1,
            )
            .expect("spaced");
        let massed = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("massed_item".to_string()),
                emb,
                None,
                1,
            )
            .expect("massed");
        mem.bind_lexeme_hebbian("spaced_item", en.clone(), spaced, 0.9);
        mem.bind_lexeme_hebbian("massed_item", en, massed, 0.9);

        // 5 massed sightings at the exact same epoch vs 5 spaced sightings across epochs
        for _ in 0..5 {
            mem.touch_concept_sighting(massed, 10);
        }
        for k in 1..=5 {
            mem.touch_concept_sighting(spaced, 10 + k * 6);
        }

        let s_node = mem.concept(spaced).expect("spaced node");
        let m_node = mem.concept(massed).expect("massed node");
        assert!(
            s_node.stability > m_node.stability + 0.5,
            "spaced stability ({}) should exceed massed ({})",
            s_node.stability,
            m_node.stability
        );
        assert!(s_node.exercise_count > m_node.exercise_count);
        assert!(mem.concept_entrenchment(spaced) > mem.concept_entrenchment(massed));
    }

    #[test]
    fn definitional_teaching_reconsolidates_misinduced_concept_category_while_protecting_wordnet() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let person = mem.resolve_lexeme(&en, "person")[0].0;
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;

        // Simulate "eduardo" previously mis-induced as Action/Verb
        let eduardo = mem
            .induce_concept(
                "eduardo",
                en.clone(),
                PartOfSpeech::Verb,
                SemanticCategory::Action,
                &deterministic_unit_vec(702, 32),
                &[],
                5,
            )
            .expect("induce eduardo");
        assert_eq!(mem.concept(eduardo).unwrap().category, SemanticCategory::Action);

        // Teaching "eduardo is a person" reconsolidates Action -> LivingBeing
        let revised = mem.learn_definitional_relation(
            eduardo,
            SemanticRelationKind::Hypernym,
            person,
            0.45,
            12,
        );
        assert!(revised);
        let node = mem.concept(eduardo).expect("eduardo node");
        assert_eq!(node.category, SemanticCategory::LivingBeing);
        assert_eq!(node.canonical_pos, PartOfSpeech::Noun);

        // Foundational WordNet synset concept must NOT have its category overwritten
        let wn_cid = mem
            .insert_concept_with_synset(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("wn forest".to_string()),
                Some("08438533-n".to_string()),
                deterministic_unit_vec(703, 32),
                None,
                0,
            )
            .expect("wn concept");
        mem.learn_definitional_relation(wn_cid, SemanticRelationKind::Hypernym, person, 0.45, 20);
        assert_eq!(
            mem.concept(wn_cid).unwrap().category,
            SemanticCategory::Location,
            "foundational WordNet synset category must stay protected"
        );
        assert_eq!(mem.concept(forest).unwrap().category, SemanticCategory::Location);
    }

    #[test]
    fn spaced_counter_evidence_reconsolidates_wrong_category_without_explicit_definition() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let kestrel = mem
            .induce_concept(
                "kestrelin",
                en,
                PartOfSpeech::Verb,
                SemanticCategory::Action,
                &deterministic_unit_vec(704, 32),
                &[],
                1,
            )
            .expect("induce kestrelin");

        // Single corpus sighting shouldn't immediately flip a non-provisional concept
        let r1 = mem.record_category_evidence(
            kestrel,
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            0.85,
            RelationSource::Corpus,
            5,
        );
        assert!(r1.is_none(), "single corpus sighting should accumulate, not flip immediately");

        // Second spaced high-confidence sighting overcomes entrenchment and reconsolidates
        let r2 = mem.record_category_evidence(
            kestrel,
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            0.85,
            RelationSource::Corpus,
            10,
        );
        assert_eq!(
            r2,
            Some((SemanticCategory::Action, SemanticCategory::PhysicalObject))
        );
        assert_eq!(
            mem.concept(kestrel).unwrap().category,
            SemanticCategory::PhysicalObject
        );
        assert_eq!(mem.concept(kestrel).unwrap().canonical_pos, PartOfSpeech::Noun);
    }

    #[test]
    fn entrenchment_resists_single_corpus_fake_news_but_retracts_low_entrenchment_claims() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let dog = mem.resolve_lexeme(&en, "dog")[0].0;
        let bird = mem.resolve_lexeme(&en, "bird")[0].0;
        let tree = mem.resolve_lexeme(&en, "tree")[0].0;

        // 1. Foundational Dictionary relation resists a single noisy Corpus contradiction
        mem.seed_dictionary_relations_bulk(&[(dog, SemanticRelationKind::Hypernym, bird, 0.90)]);
        assert!(mem.contradict_relation_with_source(
            dog,
            Some(SemanticRelationKind::Hypernym),
            bird,
            10,
            RelationSource::Corpus,
        ));
        assert!(
            mem.relations_for(dog)
                .iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == bird),
            "Dictionary relation should resist single Corpus contradiction"
        );

        // 2. Low-entrenchment fake-news Corpus claim is immediately retracted by HumanDirect contradiction
        mem.learn_relation_with_source_status(
            dog,
            SemanticRelationKind::Hypernym,
            tree,
            0.3,
            12,
            RelationSource::Corpus,
        );
        mem.learn_relation_with_source_status(
            dog,
            SemanticRelationKind::Hypernym,
            tree,
            0.3,
            14,
            RelationSource::Corpus,
        );
        assert!(
            mem.relations_for(dog)
                .iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == tree)
        );
        assert!(mem.contradict_relation(dog, Some(SemanticRelationKind::Hypernym), tree, 16));
        assert!(
            !mem.relations_for(dog)
                .iter()
                .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == tree),
            "fake-news corpus claim should be retracted cleanly"
        );
    }

    #[test]
    fn cbor_v4_backwards_compat_loads_nodes_with_stability_and_exercise_fields() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;
        mem.touch_concept_sighting(forest, 5);
        mem.touch_concept_sighting(forest, 12);
        mem.touch_concept_sighting(forest, 20);

        let tmp = std::env::temp_dir().join(format!("neuroaxis_m36_cbor_{}.cbor", std::process::id()));
        mem.save_cbor(&tmp).expect("save cbor");
        let reloaded = AssociativeMemory::load_cbor(&tmp).expect("load cbor");
        let _ = std::fs::remove_file(&tmp);

        let n = reloaded.concept(forest).expect("forest node");
        assert!(n.exercise_count >= 2);
        assert!(n.stability > 1.2);
    }

    #[test]
    fn attract_repel_specializes_similar_and_antonym_geometry_with_vsp() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();

        // Construct correlated initial vectors where antonyms start close (like raw gloss embeddings)
        // and synonyms start only moderately close.
        let base_temp = deterministic_unit_vec(7001, 64);
        let eps_hot = deterministic_unit_vec(7002, 64);
        let eps_cold = deterministic_unit_vec(7003, 64);
        let eps_warm = deterministic_unit_vec(7004, 64);
        let eps_chilly = deterministic_unit_vec(7005, 64);

        let hot_v = blend_unit_vecs(&[(&base_temp, 0.85), (&eps_hot, 0.52)], 64);
        let cold_v = blend_unit_vecs(&[(&base_temp, 0.85), (&eps_cold, 0.52)], 64);
        let warm_v = blend_unit_vecs(&[(&base_temp, 0.45), (&eps_warm, 0.89)], 64);
        let chilly_v = blend_unit_vecs(&[(&base_temp, 0.45), (&eps_chilly, 0.89)], 64);

        let hot = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("having a high temperature".to_string()),
                Some("a:01247240".to_string()),
                hot_v,
                None,
                0,
            )
            .expect("insert hot");
        let cold = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("having a low temperature".to_string()),
                Some("a:01251128".to_string()),
                cold_v,
                None,
                0,
            )
            .expect("insert cold");
        let warm = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("moderately hot".to_string()),
                Some("a:01247999".to_string()),
                warm_v,
                None,
                0,
            )
            .expect("insert warm");
        let chilly = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some("noticeably cold".to_string()),
                Some("a:01252999".to_string()),
                chilly_v,
                None,
                0,
            )
            .expect("insert chilly");

        mem.bind_lexeme_hebbian("hot", en.clone(), hot, 0.94);
        mem.bind_lexeme_hebbian("cold", en.clone(), cold, 0.94);
        mem.bind_lexeme_hebbian("warm", en.clone(), warm, 0.94);
        mem.bind_lexeme_hebbian("chilly", en.clone(), chilly, 0.94);

        mem.seed_dictionary_relations_bulk(&[
            (hot, SemanticRelationKind::Antonym, cold, 0.90),
            (hot, SemanticRelationKind::Similar, warm, 0.88),
            (cold, SemanticRelationKind::Similar, chilly, 0.88),
        ]);

        let ant_before = cosine_similarity(
            mem.concept_embedding(hot).expect("hot"),
            mem.concept_embedding(cold).expect("cold"),
        );
        let sim_before = cosine_similarity(
            mem.concept_embedding(hot).expect("hot"),
            mem.concept_embedding(warm).expect("warm"),
        );

        let cfg = AttractRepelConfig::default();
        let rep = mem.specialize_relational_geometry(&cfg);

        let ant_after = cosine_similarity(
            mem.concept_embedding(hot).expect("hot"),
            mem.concept_embedding(cold).expect("cold"),
        );
        let sim_after = cosine_similarity(
            mem.concept_embedding(hot).expect("hot"),
            mem.concept_embedding(warm).expect("warm"),
        );
        let indirect_after = cosine_similarity(
            mem.concept_embedding(warm).expect("warm"),
            mem.concept_embedding(chilly).expect("chilly"),
        );

        assert_eq!(rep.concepts_updated, 4);
        assert!(rep.repel_edges >= 2, "direct + 2-hop indirect antonyms should be derived");
        assert!(
            sim_after > sim_before + 0.15,
            "Similar pair should pull closer: {sim_before:.3} -> {sim_after:.3}"
        );
        assert!(
            ant_after < ant_before - 0.30,
            "Antonym pair should push apart: {ant_before:.3} -> {ant_after:.3}"
        );
        assert!(
            indirect_after < sim_after,
            "2-hop indirect antonyms ({indirect_after:.3}) should stay well below synonyms ({sim_after:.3})"
        );
        assert!(
            rep.min_anchor_vsp_cos >= cfg.min_anchor_cosine - 1e-3,
            "VSP floor violated: min={:.4}",
            rep.min_anchor_vsp_cos
        );
        assert!(!mem.take_dirty_embedding_rows().is_empty());
    }

    #[test]
    fn disambiguate_sense_with_gloss_separates_homonyms_via_gloss_and_hypernyms() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();

        // Seed context anchor words.
        let seed_word = |m: &mut AssociativeMemory, w: &str, def: &str, seed: u64| -> ConceptId {
            let cid = m
                .insert_concept_with_synset(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(def.to_string()),
                    Some(format!("n:{seed:08}")),
                    deterministic_unit_vec(seed, 64),
                    None,
                    0,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
            m.set_canonical_label(cid, en.clone(), w);
            cid
        };

        let timber = seed_word(&mut mem, "timber", "wood prepared for building", 8001);
        let nail = seed_word(&mut mem, "nail", "metal pin hammered into wood timber", 8002);
        let window = seed_word(&mut mem, "window", "opening in a wall or building frame", 8003);
        let meal = seed_word(&mut mem, "meal", "food served at a table for lodging", 8004);
        let room = seed_word(&mut mem, "room", "sleeping lodging space inside a house", 8005);

        // Two homonym senses of "board" sharing identical raw headword-dominated embeddings!
        let shared_headword = deterministic_unit_vec(8010, 64);
        let board_wood = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("a stout length of sawn timber wood plank".to_string()),
                Some("n:02856463".to_string()),
                shared_headword.clone(),
                None,
                0,
            )
            .expect("board wood");
        let board_meals = mem
            .insert_concept_with_synset(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("lodging and meals provided for payment in a house".to_string()),
                Some("n:07577615".to_string()),
                shared_headword,
                None,
                0,
            )
            .expect("board meals");
        // Give board_wood higher MFS lexical prior to prove gloss overrides MFS when context fits board_meals!
        mem.bind_lexeme_hebbian("board", en.clone(), board_wood, 0.94);
        mem.bind_lexeme_hebbian("board", en.clone(), board_meals, 0.78);
        mem.seed_dictionary_relations_bulk(&[
            (board_wood, SemanticRelationKind::Hypernym, timber, 0.85),
            (board_meals, SemanticRelationKind::Hypernym, meal, 0.85),
        ]);
        let _ = (nail, window, room);

        let wood_ctx = vec!["nailed".to_string(), "across".to_string(), "windows".to_string()];
        let meal_ctx = vec!["room".to_string(), "lodging".to_string(), "meals".to_string()];

        let r_wood = mem.disambiguate_sense_with_gloss(
            &en,
            "board",
            Some(PartOfSpeech::Noun),
            &wood_ctx,
            None,
            &[],
        );
        let r_meal = mem.disambiguate_sense_with_gloss(
            &en,
            "board",
            Some(PartOfSpeech::Noun),
            &meal_ctx,
            None,
            &[],
        );
        assert_eq!(r_wood[0].concept_id, board_wood);
        assert_eq!(r_meal[0].concept_id, board_meals);

        let cmp_diff = mem.compare_contextual_sense(
            &en,
            "board",
            Some(PartOfSpeech::Noun),
            &wood_ctx,
            None,
            &meal_ctx,
            None,
        );
        let cmp_same = mem.compare_contextual_sense(
            &en,
            "board",
            Some(PartOfSpeech::Noun),
            &wood_ctx,
            None,
            &["timber".to_string(), "nail".to_string(), "plank".to_string()],
            None,
        );
        assert!(!cmp_diff.same_sense, "contrasting board contexts should be different senses");
        assert!(cmp_same.same_sense, "matching board contexts should be same sense");
    }

    #[test]
    fn spectral_ppmi_svd_procrustes_separates_similarity_from_association_and_preserves_vsp() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();
        let mut add = |name: &str, key: &str, seed: u64, pos: PartOfSpeech| -> ConceptId {
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::PhysicalObject,
                    pos,
                    Some(format!("{name} gloss")),
                    Some(key.to_string()),
                    deterministic_unit_vec(seed, 64),
                    None,
                    0,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.94);
            cid
        };

        let cup = add("cup", "n:00000101", 11, PartOfSpeech::Noun);
        let mug = add("mug", "n:00000102", 22, PartOfSpeech::Noun);
        let glass = add("glass", "n:00000103", 33, PartOfSpeech::Noun);
        let coffee = add("coffee", "n:00000104", 44, PartOfSpeech::Noun);
        let tea = add("tea", "n:00000105", 55, PartOfSpeech::Noun);
        let hot = add("hot", "a:00000106", 66, PartOfSpeech::Adjective);
        let cold = add("cold", "a:00000107", 77, PartOfSpeech::Adjective);
        let warm = add("warm", "a:00000108", 88, PartOfSpeech::Adjective);

        mem.seed_dictionary_relations_bulk(&[
            (hot, SemanticRelationKind::Antonym, cold, 0.9),
            (cold, SemanticRelationKind::Antonym, hot, 0.9),
            (hot, SemanticRelationKind::Similar, warm, 0.9),
            (warm, SemanticRelationKind::Similar, hot, 0.9),
        ]);

        let mut feats: Vec<(ConceptId, u32, f32)> = Vec::new();
        for &c in &[cup, mug, glass] {
            for fid in [1u32, 2, 3, 4] {
                feats.push((c, fid, 3.0));
            }
        }
        for &c in &[coffee, tea] {
            for fid in [10u32, 11, 12, 13] {
                feats.push((c, fid, 3.0));
            }
        }
        for &c in &[hot, warm] {
            for fid in [20u32, 21, 22] {
                feats.push((c, fid, 3.0));
            }
        }
        for fid in [30u32, 31, 32] {
            feats.push((cold, fid, 3.0));
        }

        let cfg = SpectralGeometryConfig {
            rank: 6,
            oversample: 2,
            power_iters: 2,
            ppmi_shift: 1.0,
            spectral_blend: 0.70,
            min_features_per_concept: 2,
            attract_repel: AttractRepelConfig {
                iterations: 15,
                min_anchor_cosine: 0.50,
                ..AttractRepelConfig::default()
            },
            ..SpectralGeometryConfig::default()
        };
        let rep = mem.specialize_with_spectral_features(&feats, None, &cfg);
        assert!(rep.concepts_with_spectral >= 6);
        assert!(rep.attract_repel.min_anchor_vsp_cos >= 0.495);

        let cos_cup_mug = cosine_similarity(
            mem.concept_embedding(cup).expect("cup"),
            mem.concept_embedding(mug).expect("mug"),
        );
        let cos_cup_coffee = cosine_similarity(
            mem.concept_embedding(cup).expect("cup"),
            mem.concept_embedding(coffee).expect("coffee"),
        );
        let cos_hot_cold = cosine_similarity(
            mem.concept_embedding(hot).expect("hot"),
            mem.concept_embedding(cold).expect("cold"),
        );
        assert!(
            cos_cup_mug > cos_cup_coffee + 0.15,
            "paradigmatic cup/mug ({cos_cup_mug:.3}) must exceed cup/coffee ({cos_cup_coffee:.3})"
        );
        assert!(
            cos_hot_cold < 0.05,
            "antonyms hot/cold should be repelled, got {cos_hot_cold:.3}"
        );
    }

    #[test]
    fn positioned_wic_comparison_uses_sense_mixture_and_particle_cues() {
        let mut mem = AssociativeMemory::new(64);
        let en = LanguageTag::en();
        let make = |mem: &mut AssociativeMemory,
                    lemma: &str,
                    pos: PartOfSpeech,
                    gloss: &str,
                    seed: u64|
         -> ConceptId {
            let cid = mem
                .insert_concept_with_synset(
                    SemanticCategory::Action,
                    pos,
                    Some(gloss.to_string()),
                    Some(format!("v:{seed:08}")),
                    deterministic_unit_vec(seed, 64),
                    None,
                    0,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(lemma, en.clone(), cid, 0.90);
            cid
        };

        let pick_select = make(&mut mem, "pick", PartOfSpeech::Verb, "select or gather rags or fruit", 1001);
        let pick_tease = make(&mut mem, "pick", PartOfSpeech::Verb, "harass tease or bully a brother", 1002);
        let rags = make(&mut mem, "rags", PartOfSpeech::Noun, "torn cloth pieces", 1003);
        let fruit = make(&mut mem, "fruit", PartOfSpeech::Noun, "ripened produce", 1004);
        let brother = make(&mut mem, "brother", PartOfSpeech::Noun, "male sibling", 1005);
        mem.seed_dictionary_relations_bulk(&[
            (pick_select, SemanticRelationKind::Associated, rags, 0.85),
            (pick_select, SemanticRelationKind::Associated, fruit, 0.85),
            (pick_tease, SemanticRelationKind::Associated, brother, 0.85),
        ]);

        let s_rags: Vec<String> = ["to", "pick", "rags"].iter().map(|s| s.to_string()).collect();
        let s_fruit: Vec<String> = ["to", "pick", "fruit"].iter().map(|s| s.to_string()).collect();
        let s_bully: Vec<String> = ["do", "not", "pick", "on", "your", "brother"]
            .iter()
            .map(|s| s.to_string())
            .collect();

        let same = mem.compare_contextual_sense_positioned(
            &en,
            "pick",
            Some(PartOfSpeech::Verb),
            &s_rags,
            Some(1),
            None,
            &s_fruit,
            Some(1),
            None,
        );
        let diff = mem.compare_contextual_sense_positioned(
            &en,
            "pick",
            Some(PartOfSpeech::Verb),
            &s_rags,
            Some(1),
            None,
            &s_bully,
            Some(2),
            None,
        );
        assert!(same.multi_sense && diff.multi_sense);
        assert!(
            same.combined_score > diff.combined_score + 0.15,
            "same-sense score ({:.3}) should exceed phrasal-verb diff-sense ({:.3})",
            same.combined_score,
            diff.combined_score
        );
        assert!(!diff.same_sense);
    }

    #[test]
    fn quantized_i8_storage_preserves_cosine_parity_and_cbor_roundtrip() {
        let dim = 512;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();
        let mut cids = Vec::new();
        for i in 0..128u64 {
            let emb = deterministic_unit_vec(4400 + i, dim);
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(format!("item_{i}")),
                    emb,
                    None,
                    0,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(&format!("item_{i}"), en.clone(), cid, 0.95);
            cids.push(cid);
        }
        let dense_bytes = mem.embedding_ram_bytes();
        let probe = mem.concept_embedding(cids[7]).expect("dense emb").to_vec();
        let (_, dense_rec) = mem.recall(&probe, &[], &en, 5);

        mem.compact_to_quantized_i8();
        assert!(mem.is_quantized_storage());
        let quant_bytes = mem.embedding_ram_bytes();
        assert!(
            dense_bytes >= quant_bytes * 3,
            "expected >= 3x embedding RAM reduction, dense={dense_bytes}, quant={quant_bytes}"
        );

        let deq = mem.concept_embedding_vec(cids[7]).expect("deq emb");
        let self_cos = cosine_similarity(&probe, &deq);
        assert!(self_cos > 0.999, "expected dequantized cosine > 0.999, got {self_cos}");

        let (_, quant_rec) = mem.recall(&probe, &[], &en, 5);
        assert_eq!(
            dense_rec.first().map(|r| r.0),
            quant_rec.first().map(|r| r.0),
            "top-1 recall must match after i8 compaction"
        );

        // CBOR roundtrip from quantized storage must stay 100% backwards-compatible.
        let path = std::env::temp_dir().join(format!(
            "neuroaxis_m44_quant_cbor_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&path).expect("save quantized cbor");
        let reloaded = AssociativeMemory::load_cbor(&path).expect("reload cbor");
        let _ = std::fs::remove_file(&path);
        assert_eq!(reloaded.concept_count(), mem.concept_count());
        let rel_emb = reloaded.concept_embedding(cids[7]).expect("reloaded emb");
        assert!(cosine_similarity(&probe, rel_emb) > 0.999);
    }

    #[test]
    fn episodic_eviction_compresses_into_chapters_and_recalls_past_ring_cap() {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_m61_episodic_chapters_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut mem = seed_english_lexicon(64);
        mem.set_max_episodes(128);
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(&dir)));

        let en = LanguageTag::en();
        let prev_cid = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("prev landmark".to_string()),
                deterministic_unit_vec(stable_hash(b"m61:prev"), 64),
                None,
                1,
            )
            .expect("prev");
        let target_cid = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("early landmark".to_string()),
                deterministic_unit_vec(stable_hash(b"m61:target"), 64),
                None,
                1,
            )
            .expect("target");
        let next_cid = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("next landmark".to_string()),
                deterministic_unit_vec(stable_hash(b"m61:next"), 64),
                None,
                1,
            )
            .expect("next");
        mem.bind_lexeme_hebbian("earlyland", en, target_cid, 0.95);

        let target_vec = deterministic_unit_vec(stable_hash(b"m61:ep_target"), 64);
        let base_ts = 1_700_000_000u64;
        for ep in 1u64..=600 {
            let (vec, concepts) = if ep == 49 {
                (
                    deterministic_unit_vec(stable_hash(b"m61:ep_49"), 64),
                    vec![(prev_cid, 0.95)],
                )
            } else if ep == 50 {
                (target_vec.clone(), vec![(target_cid, 0.98)])
            } else if ep == 51 {
                (
                    deterministic_unit_vec(stable_hash(b"m61:ep_51"), 64),
                    vec![(next_cid, 0.95)],
                )
            } else {
                (
                    deterministic_unit_vec(stable_hash(&ep.to_le_bytes()), 64),
                    vec![(ConceptId(1), 0.7)],
                )
            };
            mem.store_episodic_trace_with_modalities_and_timestamp(
                vec,
                concepts,
                0.35,
                ep,
                vec![ModalityId::text()],
                base_ts + ep * 10,
            );
            if ep.is_multiple_of(150) {
                let _ = mem.consolidate_sleep_at_cycle_and_epoch(
                    &SleepConfig::default(),
                    &[],
                    ep / 150,
                    ep,
                );
            }
        }

        // Fast ring has strictly evicted epoch 50!
        assert!(mem.latest_episode_for_concept(target_cid).is_none());
        assert!(mem.episodic_chapter_count() > 0);
        assert!(mem.total_evicted_episodes() >= 472);

        // Hierarchical retrieval recovers exact evicted episode, before/after neighbors, and semantic search!
        let found = mem
            .latest_episode_hierarchical(&[target_cid])
            .expect("hierarchical recall must find evicted episode");
        assert_eq!(found.origin_epoch, 50);

        let before = mem.episodes_before_hierarchical(&[target_cid], 2);
        assert!(
            before.iter().any(|e| e.origin_epoch == 49),
            "expected ep 49 before target, got {:?}",
            before.iter().map(|e| e.origin_epoch).collect::<Vec<_>>()
        );
        let after = mem.episodes_after_hierarchical(&[target_cid], 2);
        assert!(
            after.iter().any(|e| e.origin_epoch == 51),
            "expected ep 51 after target, got {:?}",
            after.iter().map(|e| e.origin_epoch).collect::<Vec<_>>()
        );

        let hits = mem.search_episodes_hierarchical(&target_vec, &[target_cid], 5, 8);
        assert!(
            hits.iter().any(|(e, _)| e.origin_epoch == 50),
            "semantic hierarchical search must retrieve evicted episode 50"
        );
        let hop = mem.hopfield_retrieve_hierarchical(&target_vec, 6.0, 4);
        assert!(cosine_similarity(&hop, &target_vec) > 0.5);

        // Full IncrementalMemoryStore save + WAL delta + cold disk reload preserves archived recall!
        IncrementalMemoryStore::save_base(&dir, &mut mem).expect("save base");
        for ep in 601u64..=660 {
            mem.store_episodic_trace_with_modalities_and_timestamp(
                deterministic_unit_vec(stable_hash(&ep.to_le_bytes()), 64),
                vec![(ConceptId(1), 0.6)],
                0.2,
                ep,
                vec![ModalityId::text()],
                base_ts + ep * 10,
            );
        }
        let _ = mem.compress_evicted_episodes_in_sleep();
        IncrementalMemoryStore::append_delta(&dir, &mut mem, 660, &WalConfig::default())
            .expect("append delta");

        let (reloaded, wal_rep) =
            IncrementalMemoryStore::load_with_wal(&dir).expect("cold reload with wal");
        assert_eq!(wal_rep.replayed_frames, 1);
        let found_reloaded = reloaded
            .latest_episode_hierarchical(&[target_cid])
            .expect("cold-reloaded memory must hydrate evicted episode from disk");
        assert_eq!(found_reloaded.origin_epoch, 50);
        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod m97_priming_tests {
    use super::*;

    #[test]
    fn lexical_priming_overrides_canonical_and_decays() {
        let mut mem = AssociativeMemory::new(16);
        let pt = LanguageTag::pt();
        let emb = deterministic_unit_vec(stable_hash(b"m97:dog"), 16);
        let cid = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("canid".to_string()),
                emb,
                None,
                0,
            )
            .expect("insert");
        mem.bind_lexeme_hebbian("cachorra", pt.clone(), cid, 1.0);
        mem.bind_lexeme_hebbian("cachorro", pt.clone(), cid, 0.9);
        mem.set_canonical_label(cid, pt.clone(), "cachorra");
        assert_eq!(mem.label_for(cid, &pt), "cachorra");

        mem.prime_lexeme(cid, pt.clone(), "cachorro", 1.0);
        assert_eq!(mem.primed_label(cid, &pt), Some("cachorro"));
        assert_eq!(mem.preferred_label(cid, &pt), Some("cachorro"));
        assert_eq!(mem.label_for(cid, &pt), "cachorro");

        // Decay until below threshold (0.20) falls back to canonical label.
        for _ in 0..12 {
            mem.decay_lexical_priming(0.85);
        }
        assert_eq!(mem.primed_label(cid, &pt), None);
        assert_eq!(mem.label_for(cid, &pt), "cachorra");

        // Clear immediately resets priming.
        mem.prime_lexeme(cid, pt.clone(), "cachorro", 2.0);
        assert_eq!(mem.label_for(cid, &pt), "cachorro");
        mem.clear_lexical_priming();
        assert_eq!(mem.label_for(cid, &pt), "cachorra");
    }

    #[test]
    fn m102_resolve_lexeme_with_topic_disambiguates_homograph_by_neighborhood() {
        let dim = 16;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();

        let mut vec_a = vec![0.0f32; dim];
        vec_a[0] = 1.0;
        let mut vec_b = vec![0.0f32; dim];
        vec_b[1] = 1.0;

        let hyp_a = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("avian".into()),
                vec_a.clone(),
                None,
                0,
            )
            .expect("insert hyp_a");
        let hyp_b = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("machinery".into()),
                vec_b.clone(),
                None,
                0,
            )
            .expect("insert hyp_b");

        let sense_a = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("crane bird".into()),
                vec_a.clone(),
                None,
                0,
            )
            .expect("insert sense_a");
        let sense_b = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("crane hoist".into()),
                vec_b.clone(),
                None,
                0,
            )
            .expect("insert sense_b");

        mem.bind_lexeme_hebbian("crane", en.clone(), sense_a, 0.85);
        mem.bind_lexeme_hebbian("crane", en.clone(), sense_b, 0.85);
        mem.learn_relation_with_source_status(
            sense_a,
            SemanticRelationKind::Hypernym,
            hyp_a,
            0.9,
            0,
            RelationSource::Dictionary,
        );
        mem.learn_relation_with_source_status(
            sense_b,
            SemanticRelationKind::Hypernym,
            hyp_b,
            0.9,
            0,
            RelationSource::Dictionary,
        );

        let hits_a = mem.resolve_lexeme_with_topic(&en, "crane", None, &vec_a, &[]);
        assert_eq!(hits_a[0].0, sense_a);
        let hits_b = mem.resolve_lexeme_with_topic(&en, "crane", None, &vec_b, &[]);
        assert_eq!(hits_b[0].0, sense_b);

        // Cold-start (empty topic) falls back identically to resolve_lexeme_with_hint.
        let cold = mem.resolve_lexeme_with_topic(&en, "crane", None, &[], &[]);
        let plain = mem.resolve_lexeme_with_hint(&en, "crane", None);
        assert_eq!(cold.len(), plain.len());
        assert_eq!(cold[0].0, plain[0].0);
    }

    #[test]
    fn thought_hypotheses_stay_hidden_until_verified_and_fall_with_their_premises() {
        use SemanticRelationKind::LocatedIn;
        let mut mem = AssociativeMemory::new(16);
        let mut add = |i: u64| {
            let emb = deterministic_unit_vec(i, 16);
            mem.insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, emb, None, 1)
                .expect("concept")
        };
        let [a, b, c, d] = [add(1), add(2), add(3), add(4)];
        let human = RelationSource::HumanDirect;
        for (s, t) in [(a, b), (b, c), (c, d)] {
            mem.learn_relation_with_source(s, LocatedIn, t, 0.9, 1, human);
        }
        let (ab, bc) = ((a, LocatedIn, b), (b, LocatedIn, c));
        let knows = |m: &AssociativeMemory, s, t| m.relations_for(s).iter().any(|r| r.1 == t);

        // Staged: invisible to every reader, and not a premise for another thought.
        assert!(mem.stage_thought_hypothesis(a, LocatedIn, c, &[ab, bc], 2));
        assert_eq!(mem.all_relations_for(a).len(), 1);
        assert!(!knows(&mem, a, c));
        assert!(!mem.stage_thought_hypothesis(a, LocatedIn, d, &[(a, LocatedIn, c)], 2));
        let direct = RelationSource::ThoughtHypothesis;
        assert_eq!(
            mem.learn_relation_with_source_status(a, LocatedIn, d, 0.9, 2, direct),
            RelationLearnStatus::Rejected
        );

        // Verified by deduction: known, but gone as soon as a premise is.
        assert!(mem.confirm_thought_hypothesis(a, LocatedIn, c, ThoughtOracle::Deduction, 3));
        assert!(knows(&mem, a, c));
        assert!(!mem.stage_thought_hypothesis(a, LocatedIn, d, &[(a, LocatedIn, c)], 3));
        mem.contradict_relation(b, Some(LocatedIn), c, 4);
        assert!(!knows(&mem, a, c));
        assert!(!mem.relations().iter().any(|r| r.source == direct));

        // Refuted: a tombstone blocks the same thought, even across a save, until a human teaches it.
        mem.learn_relation_with_source(b, LocatedIn, c, 0.9, 5, human);
        assert!(mem.stage_thought_hypothesis(a, LocatedIn, c, &[ab, bc], 5));
        mem.contradict_relation(a, Some(LocatedIn), c, 6);
        let path = std::env::temp_dir().join(format!("m114_{}.cbor", std::process::id()));
        mem.save_cbor(&path).expect("save");
        let mut mem = AssociativeMemory::load_cbor(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        assert!(!mem.stage_thought_hypothesis(a, LocatedIn, c, &[ab, bc], 7));
        assert!(!mem.confirm_thought_hypothesis(a, LocatedIn, c, ThoughtOracle::External, 7));
        mem.learn_relation_with_source(a, LocatedIn, c, 0.9, 8, human);
        assert!(knows(&mem, a, c));
    }

    #[test]
    fn a_thought_is_not_evidence_for_a_corpus_claim_and_expires_untested() {
        use SemanticRelationKind::Causes;
        let mut mem = AssociativeMemory::new(16);
        let mut add = |i: u64| {
            let emb = deterministic_unit_vec(i, 16);
            mem.insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, emb, None, 1)
                .expect("concept")
        };
        let [a, b, c] = [add(1), add(2), add(3)];
        for (s, t) in [(a, b), (b, c)] {
            mem.learn_relation_with_source(s, Causes, t, 0.9, 1, RelationSource::HumanDirect);
        }
        let premises = [(a, Causes, b), (b, Causes, c)];
        assert!(mem.stage_thought_hypothesis(a, Causes, c, &premises, 2));
        mem.prune_relations_in_sleep(100);
        assert_eq!(mem.thought_hypotheses().count(), 1);
        mem.prune_relations_in_sleep(2 + THOUGHT_HYPOTHESIS_TTL_EPOCHS);
        assert_eq!(mem.thought_hypotheses().count(), 0);

        // One sighting plus a thought must stay a one-sighting candidate.
        assert!(mem.stage_thought_hypothesis(a, Causes, c, &premises, 3));
        let sighting = |m: &mut AssociativeMemory, epoch| {
            m.learn_relation_with_source_status(a, Causes, c, 0.9, epoch, RelationSource::Corpus)
        };
        assert_eq!(sighting(&mut mem, 4), RelationLearnStatus::Staged);
        assert!(matches!(sighting(&mut mem, 5), RelationLearnStatus::Confirmed { .. }));
    }

    #[test]
    fn tombstones_do_not_consume_pending_cap_and_corpus_cannot_override_refutation_or_tms() {
        use SemanticRelationKind::LocatedIn;
        let mut mem = AssociativeMemory::new(16);
        let mut add = |i: u64| {
            let emb = deterministic_unit_vec(i, 16);
            mem.insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, emb, None, 1)
                .expect("concept")
        };
        let [a, b, c, d] = [add(1), add(2), add(3), add(4)];
        let human = RelationSource::HumanDirect;
        for (s, t) in [(a, b), (b, c), (c, d)] {
            mem.learn_relation_with_source(s, LocatedIn, t, 0.9, 1, human);
        }
        let ab = (a, LocatedIn, b);
        let bc = (b, LocatedIn, c);
        let cd = (c, LocatedIn, d);

        // Refuted tombstone is excluded from `thought_hypotheses()` and `all_relations_for()`,
        // cannot be erased by a noisy Corpus sighting, and falls when a premise is retracted.
        assert!(mem.stage_thought_hypothesis(a, LocatedIn, c, &[ab, bc], 2));
        assert!(mem.contradict_relation(a, Some(LocatedIn), c, 3));
        assert_eq!(mem.thought_hypotheses().count(), 0);
        assert_eq!(mem.all_relations_for(a).len(), 1);
        assert_eq!(
            mem.learn_relation_with_source_status(a, LocatedIn, c, 0.9, 4, RelationSource::Corpus),
            RelationLearnStatus::Rejected
        );
        assert!(!mem.stage_thought_hypothesis(a, LocatedIn, c, &[ab, bc], 5));
        mem.contradict_relation(b, Some(LocatedIn), c, 6);
        assert!(
            !mem.relations()
                .iter()
                .any(|r| r.subject == a && r.relation == LocatedIn && r.target == c),
            "tombstone must drop once its premise is retracted"
        );

        // Single Corpus sighting cannot sever TMS premises on a confirmed Deduction.
        mem.learn_relation_with_source(b, LocatedIn, c, 0.9, 7, human);
        assert!(mem.stage_thought_hypothesis(b, LocatedIn, d, &[bc, cd], 8));
        assert!(mem.confirm_thought_hypothesis(b, LocatedIn, d, ThoughtOracle::Deduction, 9));
        assert_eq!(
            mem.learn_relation_with_source_status(b, LocatedIn, d, 0.9, 10, RelationSource::Corpus),
            RelationLearnStatus::Staged
        );
        assert!(
            mem.relations()
                .iter()
                .any(|r| r.subject == b && r.target == d && !r.premises.is_empty()),
            "Corpus must not clear TMS premises on a Deduction"
        );
        mem.contradict_relation(c, Some(LocatedIn), d, 11);
        assert!(!mem.relations_for(b).iter().any(|r| r.1 == d));
    }

    #[test]
    fn expiring_intermediate_concept_retracts_dependent_deduction() {
        use SemanticRelationKind::LocatedIn;
        let mut mem = AssociativeMemory::new(16);
        let mut add = |i: u64| {
            let emb = deterministic_unit_vec(i, 16);
            mem.insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, emb, None, 1)
                .expect("concept")
        };
        let [a, b, c] = [add(10), add(20), add(30)];
        let human = RelationSource::HumanDirect;
        mem.learn_relation_with_source(a, LocatedIn, b, 0.9, 1, human);
        mem.learn_relation_with_source(b, LocatedIn, c, 0.9, 1, human);
        assert!(mem.stage_thought_hypothesis(a, LocatedIn, c, &[(a, LocatedIn, b), (b, LocatedIn, c)], 2));
        assert!(mem.confirm_thought_hypothesis(a, LocatedIn, c, ThoughtOracle::Deduction, 3));
        assert!(mem.relations_for(a).iter().any(|r| r.1 == c));

        mem.expire_quarantined_concept(b);
        assert!(
            !mem.relations_for(a).iter().any(|r| r.1 == c),
            "2-hop deduction must retract when its intermediate concept expires"
        );
    }

    #[test]
    fn m125_4_mint_abstraction_concept_and_cbor_v4_roundtrip() {
        let mut mem = AssociativeMemory::new(16);
        let lang = LanguageTag::new("en");
        let a = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(101, 16),
                None,
                1,
            )
            .expect("a");
        let b = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(102, 16),
                None,
                1,
            )
            .expect("b");
        mem.bind_lexeme_hebbian("fetch", lang.clone(), a, 0.9);
        mem.bind_lexeme_hebbian("unlock", lang.clone(), b, 0.9);

        let cid = mem
            .mint_abstraction_concept(&[a, b, a], None, 2)
            .expect("mint");
        assert!(mem.is_nameless(cid));
        let emb = mem.concept_embedding(cid).expect("emb");
        assert!((l2_norm(emb) - 1.0).abs() < 1e-4);

        // Expect compositional average alignment with children.
        let ea = mem.concept_embedding(a).expect("ea");
        let eb = mem.concept_embedding(b).expect("eb");
        let avg = l2_normalize(
            &ea.iter()
                .zip(eb.iter())
                .map(|(x, y)| x + y)
                .collect::<Vec<_>>(),
        );
        let cos: f32 = emb.iter().zip(avg.iter()).map(|(x, y)| x * y).sum();
        assert!(cos > 0.99, "expected compositional avg cos~1 (quantized), got {cos}");

        let rels = mem.all_relations_for(cid);
        for child in [a, b] {
            assert!(rels
                .iter()
                .any(|r| r.subject == cid && r.relation == SemanticRelationKind::DependsOn && r.target == child));
            assert!(rels
                .iter()
                .any(|r| r.subject == cid && r.relation == SemanticRelationKind::Holonym && r.target == child));
        }

        // Reify a procedural skill and verify CBOR v4 snapshot round-trip preserves M125-4 fields.
        let p_in = ConceptId(500);
        let p_mid = ConceptId(501);
        let p_out = ConceptId(502);
        let x = ConceptId(600);
        let sid = mem
            .procedural_skills_mut()
            .compile_trace_to_skill(
                "abs_fetch_unlock",
                &[
                    neuroaxis_core::GroundedActionStep {
                        action_kind: a,
                        args: vec![x],
                        pre: vec![neuroaxis_core::GroundedAtom { predicate: p_in, args: vec![x] }],
                        add: vec![neuroaxis_core::GroundedAtom { predicate: p_mid, args: vec![x] }],
                        del: vec![],
                    },
                    neuroaxis_core::GroundedActionStep {
                        action_kind: b,
                        args: vec![x],
                        pre: vec![neuroaxis_core::GroundedAtom { predicate: p_mid, args: vec![x] }],
                        add: vec![neuroaxis_core::GroundedAtom { predicate: p_out, args: vec![x] }],
                        del: vec![],
                    },
                ],
                2,
            )
            .expect("skill");
        let skill_cid = mem
            .reify_procedural_skill(sid, None, 2)
            .expect("reify")
            .expect("some cid");
        assert!(mem.is_nameless(skill_cid));
        if let Some(sk) = mem.procedural_skills_mut().skill_by_id_mut(sid) {
            sk.mdl_gain = 4.25;
        }
        // Later naming clears nameless flag.
        mem.bind_lexeme_hebbian("prepare_door", lang.clone(), cid, 0.95);
        assert!(!mem.is_nameless(cid));

        let path = std::env::temp_dir().join(format!(
            "neuroaxis_m125_4_cbor_roundtrip_{}_{}.cbor",
            std::process::id(),
            skill_cid.0
        ));
        mem.save_cbor(&path).expect("save_cbor");
        let restored = AssociativeMemory::load_cbor(&path).expect("load_cbor");
        let _ = std::fs::remove_file(&path);
        let r_sk = restored
            .procedural_skills()
            .skill_by_id(sid)
            .expect("restored skill");
        assert_eq!(r_sk.concept_id, Some(skill_cid));
        assert_eq!(r_sk.abstraction_level, 1);
        assert!((r_sk.mdl_gain - 4.25).abs() < 1e-6);
        assert!(restored.is_nameless(skill_cid));
        assert!(!restored.is_nameless(cid));
    }

    #[test]
    fn m125_5_memory_consolidate_procedural_skills_mdl_mints_l1_and_l2_and_roundtrips_cbor() {
        let mut mem = AssociativeMemory::new(16);
        let mut add_act = |seed: u64| -> ConceptId {
            mem.insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(seed, 16),
                None,
                1,
            )
            .expect("act")
        };
        let a1 = add_act(201);
        let a2 = add_act(202);
        let a3 = add_act(203);
        let b1 = add_act(204);
        let b2 = add_act(205);
        let b3 = add_act(206);
        let p = |id: u32, x: ConceptId| neuroaxis_core::GroundedAtom {
            predicate: ConceptId(id),
            args: vec![x],
        };
        let step = |act: ConceptId, x: ConceptId, pre_id: u32, add_id: u32| {
            neuroaxis_core::GroundedActionStep {
                action_kind: act,
                args: vec![x],
                pre: vec![p(pre_id, x)],
                add: vec![p(add_id, x)],
                del: vec![],
            }
        };

        // Wake 1: 3 distinct-entity instances of motif A (3 steps) and motif B (3 steps).
        for e in 0..3u32 {
            let x = ConceptId(800 + e);
            assert!(mem.procedural_skills_mut().record_wake_trace(
                vec![step(a1, x, 10, 11), step(a2, x, 11, 12), step(a3, x, 12, 13)],
                false,
            ));
            assert!(mem.procedural_skills_mut().record_wake_trace(
                vec![step(b1, x, 13, 14), step(b2, x, 14, 15), step(b3, x, 15, 16)],
                false,
            ));
        }
        // Sleep 1: mints L1_A and L1_B with nameless ConceptIds.
        let (admitted_l1, _pruned1) = mem.consolidate_procedural_skills_mdl(1);
        assert_eq!(admitted_l1.len(), 2, "expected 2 L1 skills");
        let l1_a = mem
            .procedural_skills()
            .skills
            .iter()
            .find(|s| s.steps.first().map(|st| st.action_kind) == Some(a1))
            .and_then(|s| s.concept_id)
            .expect("L1_A cid");
        let l1_b = mem
            .procedural_skills()
            .skills
            .iter()
            .find(|s| s.steps.first().map(|st| st.action_kind) == Some(b1))
            .and_then(|s| s.concept_id)
            .expect("L1_B cid");
        assert!(mem.is_nameless(l1_a) && mem.is_nameless(l1_b));

        // Wake 2: 3 distinct-entity non-flattened [L1_A, L1_B] traces.
        for e in 0..3u32 {
            let x = ConceptId(900 + e);
            assert!(mem.procedural_skills_mut().record_wake_trace(
                vec![step(l1_a, x, 10, 13), step(l1_b, x, 13, 16)],
                false,
            ));
        }
        // Sleep 2: mints L2 over L1_A, L1_B.
        let (admitted_l2, _pruned2) = mem.consolidate_procedural_skills_mdl(2);
        assert_eq!(admitted_l2.len(), 1, "expected 1 L2 skill");
        let l2_sk = mem
            .procedural_skills()
            .skill_by_id(admitted_l2[0])
            .expect("L2 skill");
        assert_eq!(l2_sk.abstraction_level, 2);
        assert!(l2_sk.mdl_gain > 0.0);
        let l2_cid = l2_sk.concept_id.expect("L2 cid");
        assert!(mem.is_nameless(l2_cid));
        let rels = mem.all_relations_for(l2_cid);
        assert!(rels.iter().any(|r| r.relation == SemanticRelationKind::DependsOn && r.target == l1_a));
        assert!(rels.iter().any(|r| r.relation == SemanticRelationKind::Holonym && r.target == l1_b));

        // Keep one pending trace to verify wake_trace_buffer CBOR v4 round-trip.
        assert!(mem.procedural_skills_mut().record_wake_trace(
            vec![step(a1, ConceptId(999), 10, 11), step(a2, ConceptId(999), 11, 12)],
            false,
        ));
        let path = std::env::temp_dir().join(format!(
            "neuroaxis_m125_5_cbor_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&path).expect("save");
        let loaded = AssociativeMemory::load_cbor(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.procedural_skills().max_abstraction_level(), 2);
        assert_eq!(loaded.procedural_skills().wake_trace_buffer.len(), 1);
        assert!(
            loaded
                .procedural_skills()
                .skills
                .iter()
                .all(|s| s.effect_delta_vec.len() == loaded.dim()),
            "MDL-invented skills must carry populated effect_delta_vec"
        );
    }

    #[test]
    fn wal_journals_procedural_skills_wake_traces_relational_abstractions_and_agent_known_concepts() {
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_wal_m125_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        let agent = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(11, dim),
                None,
                0,
            )
            .unwrap();
        let target = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(22, dim),
                None,
                0,
            )
            .unwrap();
        IncrementalMemoryStore::save_base(&dir, &mut mem).expect("save base");

        // Mutate procedural_skills (with wake trace), relational_abstractions, and agent_known_concepts.
        let step = |k: u32| neuroaxis_core::GroundedActionStep {
            action_kind: ConceptId(k),
            args: vec![ConceptId(1)],
            pre: vec![neuroaxis_core::GroundedAtom {
                predicate: ConceptId(50),
                args: vec![ConceptId(1)],
            }],
            add: vec![neuroaxis_core::GroundedAtom {
                predicate: ConceptId(51),
                args: vec![ConceptId(1)],
            }],
            del: Vec::new(),
        };
        assert!(mem
            .procedural_skills_mut()
            .record_wake_trace(vec![step(10), step(11)], false));
        let abs_cid = mem.mint_abstraction_concept(&[], None, 3).unwrap();
        assert!(mem.register_relational_abstraction(RelationalAbstraction {
            concept_id: abs_cid,
            motif: neuroaxis_core::RelationalMotif::Chain2Hop {
                rel1: SemanticRelationKind::LocatedIn,
                rel2: SemanticRelationKind::PartOf,
            },
            abstraction_level: 1,
            support: 4,
            mdl_gain: 2.0,
            created_epoch: 3,
        }));
        mem.epistemic_state_mut()
            .record_agent_knows_concept(agent, target);

        let stats = IncrementalMemoryStore::append_delta(
            &dir,
            &mut mem,
            3,
            &WalConfig::default(),
        )
        .expect("append delta");
        assert!(!stats.compacted, "expected incremental WAL append, not compaction");

        let (reloaded, report) = IncrementalMemoryStore::load_with_wal(&dir).expect("load wal");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(report.replayed_frames, 1);
        assert_eq!(reloaded.procedural_skills().wake_trace_buffer.len(), 1);
        assert_eq!(reloaded.relational_abstractions().len(), 1);
        assert_eq!(reloaded.relational_abstractions()[0].concept_id, abs_cid);
        assert_eq!(
            reloaded
                .epistemic_state()
                .agent_knows_concept(agent, target),
            Some(true)
        );
    }

    #[test]
    fn m128_1_concept_program_library_roundtrips_cbor_v4_and_wal() {
        use neuroaxis_core::{AbstractionStatus, ConceptExpr, ConceptType, ConceptValue};

        let mut mem = AssociativeMemory::new(16);
        let op_a = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(1, 16),
                None,
                1,
            )
            .expect("op_a");
        let op_b = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(2, 16),
                None,
                1,
            )
            .expect("op_b");
        let base_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m128_cbor_wal_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base_dir);
        std::fs::create_dir_all(&base_dir).expect("mkdir");
        let base_cbor = base_dir.join("memory.cbor");
        mem.save_cbor(&base_cbor).expect("save base");

        let make_trace = |task_id: u64| ProgramTrace {
            task_id,
            expr: ConceptExpr::Seq(vec![
                ConceptExpr::Call {
                    concept: op_a,
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Call {
                    concept: op_b,
                    args: vec![ConceptExpr::Const(ConceptValue::Int(1))],
                },
            ]),
            io_samples: Vec::new(),
            epoch: 2,
            is_imagination: false,
        };
        assert!(!mem.record_wake_program_trace(make_trace(99), true));
        assert!(mem.record_wake_program_trace(make_trace(1), false));
        assert!(mem.record_wake_program_trace(make_trace(2), false));

        let rep = mem.consolidate_concept_programs_stitch(
            &StitchConfig {
                min_task_support: 2,
                max_arity: 2,
                min_mdl_gain: 0.5,
                max_inventions_per_cycle: 4,
                max_search_expansions: 512,
                min_body_cost: 2,
                eval_budget: neuroaxis_core::EvalBudget::default(),
            },
            None,
            2,
        );
        assert!(!rep.admitted_concepts.is_empty());
        let minted_cid = rep.admitted_concepts[0];
        mem.concept_programs_mut()
            .add_tombstone("fn/1:bad_sig".to_string());
        if let Some(p) = mem.concept_programs_mut().get_mut(minted_cid) {
            p.status = AbstractionStatus::Verified;
            p.return_type = ConceptType::Any;
        }

        // Verify WAL delta round-trip.
        let _ = IncrementalMemoryStore::append_delta(&base_dir, &mut mem, 2, &WalConfig::default())
            .expect("append wal");
        let (wal_reloaded, _) =
            IncrementalMemoryStore::load_with_wal(&base_dir).expect("load wal");
        assert_eq!(wal_reloaded.concept_programs().active_count(), 1);
        assert!(wal_reloaded.concept_programs().is_tombstoned("fn/1:bad_sig"));

        // Verify full CBOR v4 round-trip.
        let full_cbor = base_dir.join("memory_full.cbor");
        mem.save_cbor(&full_cbor).expect("save full cbor");
        let cbor_reloaded = AssociativeMemory::load_cbor(&full_cbor).expect("load full cbor");
        assert_eq!(cbor_reloaded.concept_programs().active_count(), 1);
        assert!(cbor_reloaded.concept_program_by_concept_id(minted_cid).is_some());
        assert!(cbor_reloaded.concept_programs().is_tombstoned("fn/1:bad_sig"));

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn m132_1_corpus_spam_cannot_erode_dictionary_or_human_direct_and_supersede_cascades_tms() {
        use SemanticRelationKind::LocatedIn;
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let mut add = |i: u64, name: &str| {
            let emb = deterministic_unit_vec(i, 16);
            let cid = mem
                .insert_concept(
                    SemanticCategory::Location,
                    PartOfSpeech::Noun,
                    Some(name.to_string()),
                    emb,
                    None,
                    1,
                )
                .expect("insert concept");
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 1.0);
            cid
        };
        let [dict_s, dict_t, human_s, human_t] = [
            add(101, "water_m132"),
            add(102, "liquid_m132"),
            add(103, "alice_m132"),
            add(104, "paris_m132"),
        ];
        let [france, europe, berlin, germany, eu] = [
            add(105, "france_m132"),
            add(106, "europe_m132"),
            add(107, "berlin_m132"),
            add(108, "germany_m132"),
            add(109, "eu_m132"),
        ];
        let q_node = add(110, "quar_m132");
        mem.quarantine_corpus_induced(q_node, 1);

        mem.learn_relation_with_source(
            dict_s,
            SemanticRelationKind::Hypernym,
            dict_t,
            0.95,
            1,
            RelationSource::Dictionary,
        );
        // Build multi-sighting (evidence_count = 5) HumanDirect relation.
        for ep in 1..=5 {
            mem.learn_relation_with_source(
                human_s,
                LocatedIn,
                human_t,
                0.90,
                ep,
                RelationSource::HumanDirect,
            );
        }
        mem.learn_relation_with_source(
            human_t,
            LocatedIn,
            france,
            0.90,
            2,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            france,
            LocatedIn,
            europe,
            0.90,
            2,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            berlin,
            LocatedIn,
            germany,
            0.90,
            2,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            germany,
            LocatedIn,
            eu,
            0.90,
            2,
            RelationSource::HumanDirect,
        );

        let dict_syn_before = mem.synapse_weight(dict_s, dict_t);
        let human_syn_before = mem.synapse_weight(human_s, human_t);
        for ep in 10..30 {
            let _ = mem.contradict_relation_with_source(
                dict_s,
                Some(SemanticRelationKind::Hypernym),
                dict_t,
                ep,
                RelationSource::Corpus,
            );
            let _ = mem.contradict_relation_with_source(
                human_s,
                Some(LocatedIn),
                human_t,
                ep,
                RelationSource::Corpus,
            );
        }
        let dict_rel = mem
            .all_relations_for(dict_s)
            .into_iter()
            .find(|r| r.target == dict_t)
            .expect("dictionary rel survives 20 corpus attacks");
        assert!(dict_rel.is_confirmed());
        assert!(dict_rel.weight >= 0.78);
        assert_eq!(dict_rel.contradictions, 0);
        assert_eq!(mem.synapse_weight(dict_s, dict_t), dict_syn_before);

        let human_rel = mem
            .all_relations_for(human_s)
            .into_iter()
            .find(|r| r.target == human_t)
            .expect("human_direct rel survives 20 corpus attacks");
        assert!(human_rel.is_confirmed());
        assert!(human_rel.weight >= 0.68);
        assert_eq!(human_rel.contradictions, 0);
        assert_eq!(mem.synapse_weight(human_s, human_t), human_syn_before);

        // Noisy corpus supersede against HumanDirect must be rejected.
        let blocked = mem.supersede_relation_with_source(
            human_s,
            LocatedIn,
            berlin,
            0.8,
            31,
            RelationSource::Corpus,
        );
        assert_eq!(blocked.learned_status, RelationLearnStatus::Rejected);
        assert!(blocked.protected_targets.contains(&human_t));

        // Derive 2-hop (alice -> france) and 3-hop (alice -> europe) TMS hypotheses.
        let derived = mem.derive_transitive_hypotheses_for(human_s, LocatedIn, 32);
        assert_eq!(derived, 2);
        assert!(mem.relations_for(human_s).iter().any(|r| r.1 == france));
        assert!(mem.relations_for(human_s).iter().any(|r| r.1 == europe));

        // Supersede multi-sighting paris with berlin -> cascades both TMS deductions.
        let rep = mem.supersede_relation_with_source(
            human_s,
            LocatedIn,
            berlin,
            0.9,
            33,
            RelationSource::HumanDirect,
        );
        assert!(matches!(
            rep.learned_status,
            RelationLearnStatus::Confirmed { .. }
        ));
        assert_eq!(rep.retracted_targets, vec![human_t]);
        assert!(rep.cascaded_thought_retractions >= 2);
        assert!(!mem.relations_for(human_s).iter().any(|r| r.1 == human_t));
        assert!(!mem.relations_for(human_s).iter().any(|r| r.1 == france));
        assert!(!mem.relations_for(human_s).iter().any(|r| r.1 == europe));
        assert!(mem.relations_for(human_s).iter().any(|r| r.1 == berlin));

        // Re-derive new 2-hop (germany) & 3-hop (eu) consequences cleanly.
        let derived2 = mem.derive_transitive_hypotheses_for(human_s, LocatedIn, 34);
        assert_eq!(derived2, 2);
        assert!(mem.relations_for(human_s).iter().any(|r| r.1 == germany));
        assert!(mem.relations_for(human_s).iter().any(|r| r.1 == eu));

        // Spreading reaches 2-hop neighbor and strictly excludes quarantined nodes.
        mem.add_synapse(human_s, q_node, 0.99);
        let spread = mem.spread_associative_concepts(&[(human_s, 1.0)], 2, 0.7, 16);
        assert!(spread.iter().any(|&(c, _)| c == germany));
        assert!(!spread.iter().any(|&(c, _)| c == q_node));
    }

    #[test]
    fn m132b_1_retract_target_fixes_multisighting_and_weighted_hierarchical_search_normalizes_length() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let make_c = |m: &mut AssociativeMemory, name: &str, seed: u64| {
            m.induce_anchor_noun(name, en.clone(), &deterministic_unit_vec(seed, 16), 1)
                .expect("concept")
        };

        let subj = make_c(&mut mem, "serverbox", 1);
        let old_prop = make_c(&mut mem, "brassplate", 2);
        let keep_prop = make_c(&mut mem, "copperwire", 3);
        let new_prop = make_c(&mut mem, "steelplate", 4);
        let dict_tgt = make_c(&mut mem, "machine", 5);

        // Multi-sighting property + sibling property + protected Dictionary relation.
        mem.learn_relation_with_source(subj, SemanticRelationKind::HasProperty, old_prop, 0.85, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(subj, SemanticRelationKind::HasProperty, old_prop, 0.85, 2, RelationSource::HumanDirect);
        mem.learn_relation_with_source(subj, SemanticRelationKind::HasProperty, old_prop, 0.85, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(subj, SemanticRelationKind::HasProperty, keep_prop, 0.85, 4, RelationSource::HumanDirect);
        mem.learn_relation_with_source(subj, SemanticRelationKind::Hypernym, dict_tgt, 0.90, 1, RelationSource::Dictionary);

        // Corpus cannot retract HumanDirect or Dictionary.
        assert!(!mem.retract_relation_target_with_source(
            subj,
            SemanticRelationKind::HasProperty,
            old_prop,
            5,
            RelationSource::Corpus,
        ));
        assert!(!mem.retract_relation_target_with_source(
            subj,
            SemanticRelationKind::Hypernym,
            dict_tgt,
            5,
            RelationSource::HumanDirect,
        ));

        // HumanDirect atomically retracts multi-sighting old_prop while preserving keep_prop sibling.
        assert!(mem.retract_relation_target_with_source(
            subj,
            SemanticRelationKind::HasProperty,
            old_prop,
            6,
            RelationSource::HumanDirect,
        ));
        assert!(!mem.relations_for(subj).iter().any(|r| r.1 == old_prop));
        assert!(mem.relations_for(subj).iter().any(|r| r.1 == keep_prop));
        assert!(mem.relations_for(subj).iter().any(|r| r.1 == dict_tgt));
        mem.learn_relation_with_source(subj, SemanticRelationKind::HasProperty, new_prop, 0.85, 7, RelationSource::HumanDirect);
        assert!(mem.relations_for(subj).iter().any(|r| r.1 == new_prop));

        // Weighted hierarchical search: hot-ring IDF + BM25 length norm prefers concise match.
        mem.set_max_episodes(32);
        let rare = make_c(&mut mem, "zirconium", 10);
        let qv = deterministic_unit_vec(10, 16);
        let mut long_active = vec![(rare, 0.9)];
        for k in 0..20u64 {
            let filler = make_c(&mut mem, &format!("fillerword{}", (b'a' + (k % 26) as u8) as char), 100 + k);
            long_active.push((filler, 0.5));
        }
        mem.store_episodic_trace_with_modalities_and_timestamp(
            qv.clone(),
            long_active,
            0.2,
            10,
            vec![ModalityId::text()],
            1000,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            qv.clone(),
            vec![(rare, 0.95), (subj, 0.85)],
            0.3,
            11,
            vec![ModalityId::text()],
            1060,
        );
        let hits = mem.search_episodes_hierarchical_weighted(&qv, &[(rare, 1.0), (subj, 0.6)], 2, 4);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0.origin_epoch, 11, "concise episode should outrank padded monologue");
    }

    #[test]
    fn m132c_1_search_episodes_hierarchical_weighted_handles_duplicates_and_merges() {
        let mut mem = AssociativeMemory::new(16);
        mem.set_max_episodes(32);
        let qv = deterministic_unit_vec(7, 16);
        let en = LanguageTag::en();
        let make_c = |m: &mut AssociativeMemory, label: &str, seed: u64| {
            m.induce_anchor_noun(label, en.clone(), &deterministic_unit_vec(seed, 16), 1)
                .expect("concept")
        };
        let a = make_c(&mut mem, "alpha", 1);
        let a_dup = make_c(&mut mem, "alpha_alias", 2);
        let b = make_c(&mut mem, "beta", 3);
        let c = make_c(&mut mem, "gamma", 4);

        // Merge a_dup -> a so canonical_id resolution is exercised.
        mem.merged_into.insert(a_dup, a);

        // Episode 1 repeats `a` and `a_dup` (should count `a` once in DF and hit_w, never double-count).
        mem.store_episodic_trace_with_modalities_and_timestamp(
            qv.clone(),
            vec![(a, 0.9), (a_dup, 0.9), (a, 0.8), (c, 0.5)],
            0.3,
            1,
            vec![ModalityId::text()],
            100,
        );
        // Episode 2 has both distinct query concepts `a` and `b`.
        mem.store_episodic_trace_with_modalities_and_timestamp(
            qv.clone(),
            vec![(a, 0.9), (b, 0.9)],
            0.3,
            2,
            vec![ModalityId::text()],
            200,
        );
        let hits = mem.search_episodes_hierarchical_weighted(&qv, &[(a_dup, 1.0), (b, 1.0)], 2, 4);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0.origin_epoch, 2, "distinct (a, b) must outrank duplicated (a, a_dup)");
        assert!(hits[0].1 > hits[1].1);
        assert!(hits[0].1.is_finite() && hits[1].1.is_finite());
        assert!(hits[1].1 <= 1.2, "score must stay bounded");
    }

    #[test]
    fn m137_sleep_unification_remaps_concept_program_and_names_invented_abstraction() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();

        // 1. Invented abstractions mint with SemanticCategory::Abstract and nameless == true.
        let abs_l1 = mem.mint_abstraction_concept(&[], None, 1).expect("mint abs_l1");
        let abs_node = mem.concept(abs_l1).expect("abs node exists");
        assert_eq!(abs_node.category, SemanticCategory::Abstract);
        assert!(abs_node.nameless);

        // Register L1 program + L2 program calling L1 in both body and dependencies.
        let l2_cid = mem.mint_abstraction_concept(&[abs_l1], None, 1).expect("mint l2");
        let l1_prog = neuroaxis_core::ConceptProgram {
            concept_id: abs_l1,
            name_hint: "abs_l1".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Int],
            return_type: neuroaxis_core::ConceptType::Int,
            preconditions: Vec::new(),
            body: neuroaxis_core::ConceptExpr::Var(0),
            abstraction_level: 1,
            status: neuroaxis_core::AbstractionStatus::Verified,
            mdl_gain: 2.0,
            support: 3,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: deterministic_unit_vec(11, 16),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
        };
        let l2_prog = neuroaxis_core::ConceptProgram {
            concept_id: l2_cid,
            name_hint: "abs_l2".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Int],
            return_type: neuroaxis_core::ConceptType::Int,
            preconditions: Vec::new(),
            body: neuroaxis_core::ConceptExpr::Call {
                concept: abs_l1,
                args: vec![neuroaxis_core::ConceptExpr::Var(0)],
            },
            abstraction_level: 2,
            status: neuroaxis_core::AbstractionStatus::Verified,
            mdl_gain: 3.0,
            support: 3,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: deterministic_unit_vec(22, 16),
            dependencies: vec![abs_l1],
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
        };
        mem.register_concept_program(l1_prog);
        mem.register_concept_program(l2_prog);

        // 2. Two arbitrary modality-less non-abstraction concepts must NOT accumulate merge evidence.
        let c1 = mem
            .induce_anchor_noun("alpha_plain", en.clone(), &deterministic_unit_vec(31, 16), 1)
            .expect("c1");
        let c2 = mem
            .induce_anchor_noun("beta_plain", en.clone(), &deterministic_unit_vec(32, 16), 1)
            .expect("c2");
        assert!(!mem.record_cross_modal_coactivation(c1, c2, 0.95, 2));

        // 3. Novel lexical concept co-occurs with active nameless L1 abstraction across episodes.
        let word_cid = mem
            .insert_concept_with_synset(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                None,
                deterministic_unit_vec(40, 16),
                None,
                1,
            )
            .expect("word_cid");
        mem.bind_lexeme_hebbian("bottleneck", en.clone(), word_cid, 0.95);
        assert_eq!(mem.concept(word_cid).expect("word node").category, SemanticCategory::Unknown);
        for ep in 2..=5u64 {
            assert!(
                mem.record_cross_modal_coactivation(abs_l1, word_cid, 0.95, ep),
                "expected abstraction-lexical naming pair to accumulate evidence"
            );
        }

        // 4. Sleep unification merges abs_l1 -> word_cid, promotes Abstract, and remaps L1 & L2 ASTs.
        let merged = mem.unify_concepts_in_sleep(&SleepConfig::default());
        assert!(!merged.is_empty(), "expected abs_l1 -> word_cid unification");
        assert_eq!(mem.canonical_id(abs_l1), mem.canonical_id(word_cid));
        let keep = mem.canonical_id(word_cid);
        assert_eq!(
            mem.concept(keep).expect("keep node").category,
            SemanticCategory::Abstract,
            "named concept absorbing an Abstract node should inherit SemanticCategory::Abstract"
        );
        let migrated_l1 = mem
            .concept_programs()
            .get(keep)
            .expect("L1 program must migrate to keep ConceptId");
        assert_eq!(migrated_l1.concept_id, keep);
        let l2_after = mem
            .concept_programs()
            .get(l2_cid)
            .expect("L2 program still exists");
        assert_eq!(l2_after.dependencies, vec![keep]);
        match &l2_after.body {
            neuroaxis_core::ConceptExpr::Call { concept, .. } => assert_eq!(*concept, keep),
            other => panic!("expected remapped Call body, got {other:?}"),
        }
    }

    #[test]
    fn m138b_resolve_lexeme_prefers_exact_canonical_label() {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let compound_cid = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(101, 16),
                None,
                1,
            )
            .expect("compound_cid");
        mem.set_canonical_label(compound_cid, en.clone(), "dolphinfish");
        mem.bind_lexeme_hebbian("dolphin", en.clone(), compound_cid, 0.90);

        let exact_cid = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(102, 16),
                None,
                1,
            )
            .expect("exact_cid");
        mem.set_canonical_label(exact_cid, en.clone(), "dolphin");
        mem.bind_lexeme_hebbian("dolphin", en.clone(), exact_cid, 0.90);

        let hits = mem.resolve_lexeme(&en, "dolphin");
        assert_eq!(hits.first().map(|&(c, _)| c), Some(exact_cid));
        let hits_hint = mem.resolve_lexeme_with_hint(&en, "dolphin", Some(PartOfSpeech::Noun));
        assert_eq!(hits_hint.first().map(|&(c, _)| c), Some(exact_cid));
    }

    #[test]
    fn m129k_2_csls_suppresses_high_dim_hub_operator() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let rng_vec = |seed: u64, bias: f32| -> Vec<f32> {
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            let mut v = Vec::with_capacity(dim);
            for _ in 0..dim {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                v.push(u + bias);
            }
            l2_normalize(&v)
        };
        let hub_op = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(1, dim),
                None,
                1,
            )
            .expect("hub_op");
        let spec_op = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(2, dim),
                None,
                1,
            )
            .expect("spec_op");

        let hub_vec = l2_normalize(&vec![1.0f32; dim]);
        let mut spec_vec = vec![0.0f32; dim];
        spec_vec[0] = 1.0;
        spec_vec[1] = -1.0;
        let spec_vec = l2_normalize(&spec_vec);
        let mut query = spec_vec.clone();
        for (i, q) in query.iter_mut().enumerate() {
            *q = *q * 0.48 + hub_vec[i] * 0.60;
        }
        let query = l2_normalize(&query);

        mem.set_operator_prototype(hub_op, &hub_vec);
        mem.set_operator_prototype(spec_op, &spec_vec);
        for i in 0..32u64 {
            let bg_q = rng_vec(100 + i, 0.9);
            mem.record_hopfield_step(&bg_q, None, hub_op, 1.0, true);
        }
        mem.rebuild_hopfield_csls_cohorts(10);

        let raw_res = mem.retrieve_hopfield_operators(&query, None, 10.0, false, false, None, 0);
        let csls_res = mem.retrieve_hopfield_operators(&query, None, 10.0, true, false, None, 0);
        let raw_hub = raw_res.slab_scores.get(&hub_op).copied().unwrap_or(0.0);
        let raw_spec = raw_res.slab_scores.get(&spec_op).copied().unwrap_or(0.0);
        let csls_hub = csls_res.slab_scores.get(&hub_op).copied().unwrap_or(0.0);
        let csls_spec = csls_res.slab_scores.get(&spec_op).copied().unwrap_or(0.0);
        assert!(
            raw_hub > raw_spec,
            "raw cosine must rank hub above specific ({raw_hub} <= {raw_spec})"
        );
        assert!(
            csls_spec > csls_hub,
            "CSLS must suppress hub and rank specific #1 ({csls_spec} <= {csls_hub})"
        );
    }

    #[test]
    fn m129k_2_hopfield_preserves_multimodal_opposite_sign_exemplars() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let op_a = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(10, dim),
                None,
                1,
            )
            .expect("op_a");
        let op_b = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(11, dim),
                None,
                1,
            )
            .expect("op_b");

        let mut v_pos = vec![0.0f32; dim];
        v_pos[0] = 1.0;
        let v_neg: Vec<f32> = v_pos.iter().map(|&x| -x).collect();
        let mut w_orth = vec![0.0f32; dim];
        w_orth[1] = 1.0;

        mem.record_hopfield_step(&v_pos, None, op_a, 1.0, false);
        mem.record_hopfield_step(&v_neg, None, op_a, 1.0, false);
        mem.record_hopfield_step(&w_orth, None, op_b, 1.0, false);
        mem.rebuild_hopfield_csls_cohorts(2);

        for (label, q) in [("+v", &v_pos), ("-v", &v_neg)] {
            let res = mem.retrieve_hopfield_operators(q, None, 12.0, true, false, None, 0);
            let sa = res.hopfield_scores.get(&op_a).copied().unwrap_or(0.0);
            let sb = res.hopfield_scores.get(&op_b).copied().unwrap_or(0.0);
            assert!(
                sa > sb + 0.15,
                "Hopfield must retrieve multi-modal op_a on {label} (sa={sa:.3}, sb={sb:.3})"
            );
        }
    }

    #[test]
    fn m129k_2_m67_dream_exemplars_zero_factual_qa_leak_and_cbor_roundtrip() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();
        let op_a = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(20, dim),
                None,
                1,
            )
            .expect("op_a");
        let op_b = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(21, dim),
                None,
                1,
            )
            .expect("op_b");
        mem.bind_lexeme_hebbian("alpha", en.clone(), op_a, 0.95);
        mem.bind_lexeme_hebbian("beta", en.clone(), op_b, 0.95);

        let q = deterministic_unit_vec(30, dim);
        mem.set_operator_prototype(op_a, &q);
        for i in 0..50u64 {
            let qi = deterministic_unit_vec(1000 + i, dim);
            mem.record_hopfield_step(&qi, Some(op_a), op_b, 1.0, true);
            mem.strengthen_operator_transition(op_a, op_b, 1.0, 1, true);
        }
        mem.rebuild_hopfield_csls_cohorts(8);

        assert!(
            mem.episodes.is_empty(),
            "M67: Dream exemplars must not populate episodes"
        );
        assert!(
            mem.relations_for(op_a).is_empty(),
            "M67: Dream transitions must not leak into relations"
        );
        assert!(
            mem.concept_programs().wake_traces.is_empty(),
            "M67: Dream must not leak into wake_traces"
        );

        let before = mem.retrieve_hopfield_operators(&q, Some(op_a), 12.0, true, true, None, 0);
        assert_eq!(
            before.confidence, 0.0,
            "R-342: dream-only bank must yield 0.0 confidence"
        );
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m129k2_cbor_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&tmp).expect("save_cbor");
        let reloaded = AssociativeMemory::load_cbor(&tmp).expect("load_cbor");
        let _ = std::fs::remove_file(&tmp);
        let after = reloaded.retrieve_hopfield_operators(&q, Some(op_a), 12.0, true, true, None, 0);

        assert_eq!(before.scores.len(), after.scores.len());
        for (cid, &s1) in &before.scores {
            let s2 = after.scores.get(cid).copied().unwrap_or(f32::NAN);
            assert!(
                (s1 - s2).abs() == 0.0,
                "CBOR round-trip mismatch for {cid:?}: {s1} vs {s2}"
            );
        }
        assert!(reloaded.episodes.is_empty());
        assert!(reloaded.relations_for(op_a).is_empty());
    }

    #[test]
    fn m129k_fix_wake_only_confidence_and_partitioned_skill_quota() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let mut skill_ids: HashSet<ConceptId> = HashSet::new();
        let mut dream_skills: Vec<ConceptId> = Vec::new();
        let mut wake_skills: Vec<ConceptId> = Vec::new();

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let mut q_ood = vec![0.0f32; dim];
        q_ood[dim - 1] = 1.0;

        // 8 Dream-only skills matching `q` closely (higher raw weight than Wake so unpartitioned
        // top-K = 6 would evict all 3 Wake skills).
        for i in 0..8usize {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    deterministic_unit_vec(200 + i as u64, dim),
                    None,
                    1,
                )
                .expect("dream skill");
            let mut v = q.clone();
            v[1 + i] = 0.05;
            let vn = l2_normalize(&v);
            mem.set_operator_prototype(cid, &vn);
            mem.record_hopfield_step(&vn, None, cid, 1.5, true);
            skill_ids.insert(cid);
            dream_skills.push(cid);
        }
        // Add orthogonal Dream background on a non-skill operator so CSLS cohort radii remain realistic.
        let bg_op = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                deterministic_unit_vec(250, dim),
                None,
                1,
            )
            .expect("bg op");
        for i in 0..16usize {
            let mut bg = vec![0.0f32; dim];
            bg[16 + (i % 32)] = 1.0;
            mem.record_hopfield_step(&bg, None, bg_op, 0.25, true);
        }
        mem.rebuild_hopfield_csls_cohorts(6);

        let dream_only =
            mem.retrieve_hopfield_operators(&q, None, 12.0, true, false, Some(&skill_ids), 6);
        assert_eq!(
            dream_only.confidence, 0.0,
            "R-342: dream-only bank must return 0.0 confidence even on near-exact match"
        );

        // 3 Wake-backed skills slightly further from `q` than the 8 Dream skills.
        for i in 0..3usize {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    deterministic_unit_vec(300 + i as u64, dim),
                    None,
                    1,
                )
                .expect("wake skill");
            let mut v = q.clone();
            v[9 + i] = 0.15;
            let vn = l2_normalize(&v);
            mem.set_operator_prototype(cid, &vn);
            mem.record_hopfield_step(&vn, None, cid, 1.0, false);
            skill_ids.insert(cid);
            wake_skills.push(cid);
        }
        mem.rebuild_hopfield_csls_cohorts(6);

        let id_res =
            mem.retrieve_hopfield_operators(&q, None, 12.0, true, false, Some(&skill_ids), 6);
        assert!(
            id_res.confidence > 0.7,
            "ID Wake query must have confidence > 0.7, got {}",
            id_res.confidence
        );
        assert!(
            id_res.top_skills.len() <= 6,
            "top_skills must respect top_k_skills = 6, got {}",
            id_res.top_skills.len()
        );
        for &ws in &wake_skills {
            assert!(
                id_res.top_skills.iter().any(|&(c, _)| c == ws),
                "Wake-backed skill {ws:?} must survive partitioned top_k_skills = 6 quota alongside 8 Dream skills (got {:?})",
                id_res.top_skills
            );
        }

        let ood_res =
            mem.retrieve_hopfield_operators(&q_ood, None, 12.0, true, false, Some(&skill_ids), 6);
        assert_eq!(
            ood_res.confidence, 0.0,
            "Orthogonal OOD query must return 0.0 confidence, got {}",
            ood_res.confidence
        );
    }

    #[test]
    fn m141_2_hopfield_episode_bank_cbor_roundtrip_and_m67_quarantine() {
        let mut mem = AssociativeMemory::new(64);
        let mut q1 = vec![0.0f32; 64];
        q1[0] = 1.0;
        q1[16] = 0.6;
        let mut q2 = vec![0.0f32; 64];
        q2[32] = 1.0;
        q2[48] = 0.6;

        let e1 = ConceptExpr::Call {
            concept: ConceptId(101),
            args: vec![ConceptExpr::Var(0)],
        };
        let e2 = ConceptExpr::Call {
            concept: ConceptId(202),
            args: vec![ConceptExpr::Var(0)],
        };
        let e_dream = ConceptExpr::Call {
            concept: ConceptId(999),
            args: vec![ConceptExpr::Var(0)],
        };
        mem.record_hopfield_episode(&q1, e1.clone(), 12.0, false);
        mem.record_hopfield_episode(&q2, e2.clone(), 12.0, false);
        // M67: dream episodes must be strictly ignored.
        mem.record_hopfield_episode(&q1, e_dream, 12.0, true);
        assert_eq!(mem.hopfield_step_bank().episode_count(), 2);

        mem.record_hopfield_step(&q1, None, ConceptId(101), 12.0, false);
        mem.rebuild_hopfield_csls_cohorts(4);

        let hits = mem.retrieve_hopfield_episodes(&q1, true, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, e1);
        assert!(hits[0].2 > 0.95, "expected near-exact match, got {}", hits[0].2);
        assert!(mem.hopfield_value_to_go(&q1, true) > 0.6);

        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m141_ep_cbor_{}.cbor",
            std::process::id()
        ));
        mem.save_cbor(&tmp).expect("save_cbor");
        let reloaded = AssociativeMemory::load_cbor(&tmp).expect("load_cbor");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(reloaded.hopfield_step_bank().episode_count(), 2);
        let hits2 = reloaded.retrieve_hopfield_episodes(&q2, true, 1);
        assert_eq!(hits2[0].0, e2);
    }
}
