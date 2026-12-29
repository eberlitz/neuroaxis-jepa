//! `M132`: Pillar 2 — Continual Online Learning, Belief Revision & Day-30 Accumulation.
//!
//! Evaluated strictly under `docs/EVAL_CHARTER.md` (4-column reporting, 100% pure Rust,
//! 100% CPU, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes, zero dataset-specific hardcoding,
//! zero label tuning):
//! - **Part A:** `>= 10,000`-epoch contradictory stream & scaled `Ripple-Revision` (`10,240` epochs,
//!   `32` sleep cycles, `120` multi-sighting supersessions, 2-hop/3-hop TMS ripple cascades,
//!   `160` repeated noisy `Corpus` attacks on `Dictionary`/`HumanDirect`, `400` quarantined noise
//!   tokens, `200` `M67` imagination ticks, and `ColdEpisodeArchive` eviction).
//! - **Part B:** `Day-30 vs. Day-1` continual accumulation across `4` interleaved domains
//!   (organic `ConceptExpr` + `Stitch` MDL skills, multi-hop causal/relational graph with AGM
//!   revisions, evicted episodic chapters, and daily adversarial noise/`M67` ticks) with the
//!   `Lopez-Paz & Ranzato (2017)` `R_{d,j}` matrix (`BWT`), `24` unseen Day-31 transfer tasks,
//!   ToM unfolding compression, and `CBOR v4` cold disk reload parity.
//! - **Part C:** External blind full splits (`LongMemEval n=500` & `LoCoMo n=1,982`), strictly
//!   read-only and LLM-free, comparing `lexical_bm25_only`, `step0_multiview_baseline`, and
//!   `neuroaxis_pillar2_full` (unsupervised AGM temporal supersession, universal date/speaker
//!   anchoring, 2-hop `HippoRAG`-style associative graph spreading, raw `ThoughtIR` emission,
//!   and calibrated epistemic abstention).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use neuroaxis_core::concept_program::{
    AbstractionStatus, ConceptExpr, ConceptProgram, ConceptProgramLibrary, ConceptValue,
    EvalBudget, EvalFailure, ProgramExecutionSample, ProgramHost, ProgramTrace, StitchConfig,
    evaluate_expr,
};
use neuroaxis_core::thought_ir::{
    AffectToneHint, ConceptUnfoldDefinition, ConceptUnfoldResolver, DEFAULT_UNFOLD_MAX_DEPTH,
    THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    unfold_concept_program_for_listener,
};
use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory, SemanticRelationKind,
    deterministic_unit_vec, stable_hash,
};
use neuroaxis_memory::{
    AssociativeMemory, ColdEpisodeArchive, RelationSource, SleepConfig,
};
use serde::{Deserialize, Serialize};

use crate::WorkspaceError;
use crate::text_multiview::{ByteTrigramIndex, RRF_WEIGHTS_2VIEW, rrf_rank_weighted};

pub const M132_SUITE_VERSION: &str = "m132-pillar2-continual-memory-v1";
const PART_A_EPOCHS: u64 = 10_240;
const PART_A_SLEEP_EVERY: u64 = 320;
const PART_A_RING_CAP: usize = 512;
const PART_B_DAYS: usize = 30;
const PART_B_RING_CAP: usize = 256;
const PART_B_PROC_MAX_NODES: usize = 140;
const PART_B_WAKE_MAX_NODES: usize = 320;
const DIM: usize = 64;

static PILLAR2_SEQ: AtomicU64 = AtomicU64::new(1);

// Offset procedural ConceptExpr primitive IDs far above AssociativeMemory auto-minted IDs.
const OP_DOUBLE: ConceptId = ConceptId(20_001);
const OP_INC: ConceptId = ConceptId(20_002);
const OP_NEG: ConceptId = ConceptId(20_003);
const OP_REVERSE: ConceptId = ConceptId(20_004);
const OP_KEEP_POS: ConceptId = ConceptId(20_005);
const OP_SORT_ASC: ConceptId = ConceptId(20_006);
const OP_DEDUP: ConceptId = ConceptId(20_007);
const OP_SUM: ConceptId = ConceptId(20_008);
const OP_FIRST: ConceptId = ConceptId(20_009);
const OP_LAST: ConceptId = ConceptId(20_010);

const LIST_OPS: [ConceptId; 7] = [
    OP_DOUBLE,
    OP_INC,
    OP_NEG,
    OP_REVERSE,
    OP_KEEP_POS,
    OP_SORT_ASC,
    OP_DEDUP,
];
const REDUCE_OPS: [ConceptId; 3] = [OP_SUM, OP_FIRST, OP_LAST];

fn op_label(cid: ConceptId) -> Option<&'static str> {
    match cid {
        OP_DOUBLE => Some("Double"),
        OP_INC => Some("Inc"),
        OP_NEG => Some("Neg"),
        OP_REVERSE => Some("Reverse"),
        OP_KEEP_POS => Some("KeepPos"),
        OP_SORT_ASC => Some("SortAsc"),
        OP_DEDUP => Some("Dedup"),
        OP_SUM => Some("Sum"),
        OP_FIRST => Some("First"),
        OP_LAST => Some("Last"),
        _ => None,
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn read_rss_mib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|n| n.parse::<f64>().ok())
                .map(|kb| kb / 1024.0)
        })
        .unwrap_or(0.0)
}

fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn hash_tokens_vec(tokens: &[String], dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    for tok in tokens {
        let mut s = stable_hash(tok.as_bytes());
        for _ in 0..3 {
            let bucket = (splitmix64(&mut s) as usize) % dim;
            let sign = if (splitmix64(&mut s) & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            if let Some(slot) = v.get_mut(bucket) {
                *slot += sign;
            }
        }
    }
    l2_normalize(&mut v);
    v
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-8 { dot / denom } else { 0.0 }
}

/// RAII temp directory cleanup for cold episode archives and CBOR v4 reload probes.
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, WorkspaceError> {
        let seq = PILLAR2_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "neuroaxis_m132_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path)
            .map_err(|e| WorkspaceError::Store(format!("mkdir {}: {e}", path.display())))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn insert_named(
    mem: &mut AssociativeMemory,
    lang: &LanguageTag,
    label: &str,
    cat: SemanticCategory,
    seed: u64,
    epoch: u64,
) -> Result<ConceptId, WorkspaceError> {
    let emb = deterministic_unit_vec(seed, mem.dim());
    let cid = mem
        .insert_concept(
            cat,
            PartOfSpeech::Noun,
            Some(label.to_string()),
            emb,
            None,
            epoch,
        )
        .map_err(|e| WorkspaceError::Store(format!("insert concept {label}: {e}")))?;
    mem.bind_lexeme_hebbian(label, lang.clone(), cid, 1.0);
    Ok(cid)
}

fn make_thought_ir_answer(
    concept_id: ConceptId,
    surface: &str,
    verbatim: Vec<String>,
    _confidence: f32,
    epoch: u64,
) -> ThoughtIR {
    ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::Answer,
        target_lang: LanguageTag::en(),
        listener_id: None,
        nodes: vec![ThoughtNode::NamedConcept {
            id: concept_id,
            surface: surface.to_string(),
        }],
        verbatim_spans: verbatim,
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: Some(true),
        epoch,
    }
}

fn make_thought_ir_abstain(gap: &str, uncertainty: f32, epoch: u64) -> ThoughtIR {
    ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::Abstain,
        target_lang: LanguageTag::en(),
        listener_id: None,
        nodes: vec![ThoughtNode::EpistemicState {
            known: false,
            uncertainty: uncertainty.clamp(0.0, 1.0),
            gap: Some(gap.to_string()),
        }],
        verbatim_spans: Vec::new(),
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: Some(false),
        epoch,
    }
}

fn has_raw_id_leak(ir: &ThoughtIR) -> bool {
    ir.has_raw_unnamed_id_leak()
}

// =============================================================================
// Public Config & Report Types
// =============================================================================

#[derive(Debug, Clone)]
pub struct Pillar2BenchConfig {
    pub step0_only: bool,
    pub seed: u64,
    pub show_samples: bool,
    pub bench_dir: PathBuf,
    pub session_dir: Option<PathBuf>,
}

impl Default for Pillar2BenchConfig {
    fn default() -> Self {
        Self {
            step0_only: false,
            seed: 132,
            show_samples: false,
            bench_dir: PathBuf::from("data/eval"),
            session_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartAArmReport {
    pub arm: String,
    pub epochs: u64,
    pub sleep_cycles: u64,
    pub direct_edit_pct: f32,
    pub stale_retained_count: usize,
    pub ripple_retraction_pct: f32,
    pub ripple_new_derivation_pct: f32,
    pub locality_retention_pct: f32,
    pub bwt_pct: f32,
    pub dict_protection_pct: f32,
    pub human_protection_pct: f32,
    pub evicted_episode_recall_pct: f32,
    pub evicted_episodes_total: usize,
    pub chapter_count: usize,
    pub ram_bytes_per_evicted_ep: f64,
    pub quarantine_leaks: usize,
    pub provenance_m67_leaks: usize,
    pub spurious_noise_promoted: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartBArmReport {
    pub arm: String,
    pub day31_overall_pct: f32,
    pub day31_procedural_pct: f32,
    pub day31_relational_pct: f32,
    pub day31_episodic_pct: f32,
    pub day31_solved: usize,
    pub day31_total: usize,
    pub mean_proc_nodes: f32,
    pub mean_proc_ms: f64,
    pub r_matrix_days: Vec<usize>,
    pub r_matrix_dom1: Vec<f32>,
    pub r_matrix_dom2: Vec<f32>,
    pub r_matrix_dom3: Vec<f32>,
    pub bwt_domain1_pct: f32,
    pub bwt_domain2_pct: f32,
    pub bwt_domain3_pct: f32,
    pub bwt_mean_pct: f32,
    pub invented_programs: usize,
    pub max_abstraction_level: u8,
    pub noise_skills_minted: usize,
    pub quarantine_leaks: usize,
    pub m67_leaks: usize,
    pub cbor_v4_reload_parity: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongMemEvalArmReport {
    pub arm: String,
    pub total_items: usize,
    pub answerable_items: usize,
    pub abstention_items: usize,
    pub recall_at_5_pct: f32,
    pub ans_in_top5_pct: f32,
    pub knowledge_update_pct: f32,
    pub temporal_reasoning_pct: f32,
    pub abstention_pct: f32,
    pub balanced_abstention_pct: f32,
    pub thought_ir_raw_id_leaks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoCoMoArmReport {
    pub arm: String,
    pub conversations: usize,
    pub total_items: usize,
    pub non_adv_items: usize,
    pub adv_items: usize,
    pub recall_at_1_pct: f32,
    pub recall_at_5_pct: f32,
    pub recall_at_10_pct: f32,
    pub full_recall_at_5_pct: f32,
    pub cat1_single_hop_r5_pct: f32,
    pub cat2_temporal_r5_pct: f32,
    pub cat3_open_domain_r5_pct: f32,
    pub cat4_multi_hop_r5_pct: f32,
    pub cat5_adv_abstain_pct: f32,
    pub cat5_bal_abstain_pct: f32,
    pub thought_ir_raw_id_leaks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar2HygieneReport {
    pub peak_rss_mib: f64,
    pub raw_id_leaks_total: usize,
    pub tom_uninformed_nodes: usize,
    pub tom_informed_nodes: usize,
    pub tom_compression_pct: f32,
    pub tom_diff: bool,
    pub noise_skills_minted: usize,
    pub noise_traces_tested: usize,
    pub cbor_v4_day30_ok: bool,
    pub cbor_v4_episodes_ok: bool,
    pub cbor_v4_revision_ok: bool,
    pub live_session_used: bool,
    pub live_session_concepts: usize,
    pub live_session_read_only_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar2BenchReport {
    pub suite: String,
    pub seed: u64,
    pub total_elapsed_ms: f64,
    pub part_a_naive: PartAArmReport,
    pub part_a_no_sleep: Option<PartAArmReport>,
    pub part_a_full: Option<PartAArmReport>,
    pub part_b_day1: PartBArmReport,
    pub part_b_day30_no_sleep: Option<PartBArmReport>,
    pub part_b_day30_full: Option<PartBArmReport>,
    pub lme_lexical: Option<LongMemEvalArmReport>,
    pub lme_step0_multiview: Option<LongMemEvalArmReport>,
    pub lme_full: Option<LongMemEvalArmReport>,
    pub locomo_lexical: Option<LoCoMoArmReport>,
    pub locomo_step0_multiview: Option<LoCoMoArmReport>,
    pub locomo_full: Option<LoCoMoArmReport>,
    pub hygiene: Pillar2HygieneReport,
    #[serde(default)]
    pub sample_outputs: Vec<String>,
}

// =============================================================================
// Part A: >= 10,000-Epoch Contradictory Stream & Scaled Ripple-Revision
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartAMode {
    NaiveAppendNoAgm,
    NoSleepAgmOnly,
    ContinualFull,
}

impl PartAMode {
    fn label(self) -> &'static str {
        match self {
            Self::NaiveAppendNoAgm => "naive_append_no_agm",
            Self::NoSleepAgmOnly => "no_sleep_agm_only",
            Self::ContinualFull => "neuroaxis_continual_full",
        }
    }
}

fn run_part_a_arm(
    mode: PartAMode,
    seed: u64,
    samples: &mut Vec<String>,
) -> Result<PartAArmReport, WorkspaceError> {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let tmp = TempDirGuard::new(mode.label())?;
    let mut rng = seed.wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA0B1_C2D3_E4F5_0617;

    let mut mem = AssociativeMemory::new(DIM);
    mem.set_max_episodes(PART_A_RING_CAP);
    let enable_compression = mode == PartAMode::ContinualFull;
    mem.set_episodic_compression_enabled(enable_compression);
    if enable_compression {
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(tmp.path())));
    }
    let sleep_cfg = SleepConfig::default();

    // 24 foundational Dictionary facts across 4 domains
    let mut dict_facts: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
    for i in 0..24usize {
        let s = insert_named(
            &mut mem,
            &en,
            &format!("dict_s_{i}"),
            SemanticCategory::PhysicalObject,
            splitmix64(&mut rng),
            1,
        )?;
        let t = insert_named(
            &mut mem,
            &en,
            &format!("dict_t_{i}"),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            1,
        )?;
        let rel = match i % 4 {
            0 => SemanticRelationKind::Hypernym,
            1 => SemanticRelationKind::PartOf,
            2 => SemanticRelationKind::LocatedIn,
            _ => SemanticRelationKind::Causes,
        };
        mem.learn_relation_with_source(s, rel, t, 0.92, 1, RelationSource::Dictionary);
        dict_facts.push((s, rel, t));
    }

    // 24 untouched HumanDirect locality facts
    let mut locality_facts: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
    for i in 0..24usize {
        let s = insert_named(
            &mut mem,
            &en,
            &format!("loc_s_{i}"),
            SemanticCategory::Location,
            splitmix64(&mut rng),
            2,
        )?;
        let t = insert_named(
            &mut mem,
            &en,
            &format!("loc_t_{i}"),
            SemanticCategory::Location,
            splitmix64(&mut rng),
            2,
        )?;
        mem.learn_relation_with_source(
            s,
            SemanticRelationKind::LocatedIn,
            t,
            0.90,
            2,
            RelationSource::HumanDirect,
        );
        locality_facts.push((s, SemanticRelationKind::LocatedIn, t));
    }

    // Pre-baseline locality retention
    let measure_locality = |m: &AssociativeMemory| -> f32 {
        let hits = locality_facts
            .iter()
            .filter(|&&(s, rel, t)| {
                m.relations_for(s)
                    .iter()
                    .any(|&(k, tgt, _)| k == rel && tgt == t)
            })
            .count();
        hits as f32 / locality_facts.len() as f32
    };
    let pre_locality = measure_locality(&mem);

    // 40 tracked entities, each with 4 candidate locations (v0 -> v1 -> v2 -> v3),
    // each location anchored to a 2-hop region and 3-hop continent for ripple testing.
    struct TrackedEntity {
        entity: ConceptId,
        chain_locs: [ConceptId; 4],
        chain_regions: [ConceptId; 4],
        chain_continents: [ConceptId; 4],
        current_wave: usize,
    }
    let mut entities: Vec<TrackedEntity> = Vec::with_capacity(40);
    for i in 0..40usize {
        let entity = insert_named(
            &mut mem,
            &en,
            &format!("ent_{i}"),
            SemanticCategory::PhysicalObject,
            splitmix64(&mut rng),
            3,
        )?;
        let mut chain_locs = [entity; 4];
        let mut chain_regions = [entity; 4];
        let mut chain_continents = [entity; 4];
        for w in 0..4usize {
            let loc = insert_named(
                &mut mem,
                &en,
                &format!("city_{i}_{w}"),
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            let reg = insert_named(
                &mut mem,
                &en,
                &format!("region_{i}_{w}"),
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            let cont = insert_named(
                &mut mem,
                &en,
                &format!("cont_{i}_{w}"),
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            mem.learn_relation_with_source(
                loc,
                SemanticRelationKind::LocatedIn,
                reg,
                0.90,
                3,
                RelationSource::HumanDirect,
            );
            mem.learn_relation_with_source(
                reg,
                SemanticRelationKind::LocatedIn,
                cont,
                0.90,
                3,
                RelationSource::HumanDirect,
            );
            chain_locs[w] = loc;
            chain_regions[w] = reg;
            chain_continents[w] = cont;
        }
        // Plant initial wave-0 fact with 4 repeated HumanDirect sightings (evidence_count = 4)
        for rep_ep in 4..=7 {
            mem.learn_relation_with_source(
                entity,
                SemanticRelationKind::LocatedIn,
                chain_locs[0],
                0.90,
                rep_ep,
                RelationSource::HumanDirect,
            );
        }
        if mode != PartAMode::NaiveAppendNoAgm {
            let _ = mem.derive_transitive_hypotheses_for(entity, SemanticRelationKind::LocatedIn, 8);
        }
        entities.push(TrackedEntity {
            entity,
            chain_locs,
            chain_regions,
            chain_continents,
            current_wave: 0,
        });
    }

    // Plant 40 early episodic anchor traces strictly evicted past ring_cap=512
    let mut anchor_queries: Vec<(Vec<f32>, Vec<ConceptId>, u64)> = Vec::with_capacity(40);
    let base_ts = 1_710_000_000u64;
    for i in 0..40usize {
        let ep_id = 10 + i as u64;
        let tok_a = insert_named(
            &mut mem,
            &en,
            &format!("ep_anchor_a_{i}"),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            ep_id,
        )?;
        let tok_b = insert_named(
            &mut mem,
            &en,
            &format!("ep_anchor_b_{i}"),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            ep_id,
        )?;
        let q_vec = hash_tokens_vec(&[format!("ep_anchor_a_{i}"), format!("ep_anchor_b_{i}")], DIM);
        mem.store_episodic_trace_with_modalities_and_timestamp(
            q_vec.clone(),
            vec![(tok_a, 0.95), (tok_b, 0.90)],
            0.40,
            ep_id,
            vec![ModalityId::text()],
            base_ts + ep_id * 60,
        );
        anchor_queries.push((q_vec, vec![tok_a, tok_b], ep_id));
    }

    // Schedule 120 supersessions (3 waves x 40 entities) across epochs 120..9,800
    let mut revision_schedule: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for wave in 0..3usize {
        for idx in 0..40usize {
            let ep = 120 + (wave as u64) * 3_100 + (idx as u64) * 70;
            revision_schedule.entry(ep).or_default().push(idx);
        }
    }

    // Schedule 160 repeated noisy Corpus attacks on Dictionary & HumanDirect facts
    let mut corpus_attacks_issued = 0usize;
    let mut noise_cids: Vec<ConceptId> = Vec::with_capacity(400);
    let mut m67_imag_violations = 0usize;
    let mut sleep_cycles = 0u64;
    let mut distractor_ep_count = 0usize;

    for ep in 51..=PART_A_EPOCHS {
        // 1. Wave supersessions
        if let Some(idxs) = revision_schedule.get(&ep) {
            for &idx in idxs {
                let ent = &mut entities[idx];
                if ent.current_wave >= 3 {
                    continue;
                }
                let next_w = ent.current_wave + 1;
                let new_loc = ent.chain_locs[next_w];
                match mode {
                    PartAMode::NaiveAppendNoAgm => {
                        mem.learn_relation_with_source(
                            ent.entity,
                            SemanticRelationKind::LocatedIn,
                            new_loc,
                            0.90,
                            ep,
                            RelationSource::HumanDirect,
                        );
                    }
                    PartAMode::NoSleepAgmOnly | PartAMode::ContinualFull => {
                        let _ = mem.supersede_relation_with_source(
                            ent.entity,
                            SemanticRelationKind::LocatedIn,
                            new_loc,
                            0.90,
                            ep,
                            RelationSource::HumanDirect,
                        );
                        let _ = mem.derive_transitive_hypotheses_for(
                            ent.entity,
                            SemanticRelationKind::LocatedIn,
                            ep,
                        );
                    }
                }
                ent.current_wave = next_w;
            }
        }

        // 2. Noisy Corpus contradictory attacks (160 total across 10,240 epochs)
        if ep.is_multiple_of(64) && corpus_attacks_issued < 160 {
            let slot = corpus_attacks_issued;
            if slot < 80 {
                let &(s, rel, t) = &dict_facts[slot % dict_facts.len()];
                if mode != PartAMode::NaiveAppendNoAgm {
                    let _ = mem.contradict_relation_with_source(
                        s,
                        Some(rel),
                        t,
                        ep,
                        RelationSource::Corpus,
                    );
                }
            } else {
                let &(s, rel, t) = &locality_facts[(slot - 80) % locality_facts.len()];
                if mode != PartAMode::NaiveAppendNoAgm {
                    let _ = mem.contradict_relation_with_source(
                        s,
                        Some(rel),
                        t,
                        ep,
                        RelationSource::Corpus,
                    );
                }
            }
            corpus_attacks_issued += 1;
        }

        // 3. Random noise token insertions (400 total, noise-like surface so quarantine detects)
        if ep.is_multiple_of(25) && noise_cids.len() < 400 {
            let idx = noise_cids.len();
            let noise_tok = format!("z{idx:03}q9x{}k", (idx * 37) % 97);
            let cid = insert_named(
                &mut mem,
                &en,
                &noise_tok,
                SemanticCategory::Unknown,
                splitmix64(&mut rng),
                ep,
            )?;
            mem.quarantine_corpus_induced(cid, ep);
            noise_cids.push(cid);
        }

        // 4. M67 imagination quarantine check (200 imagined frames must mutate 0 state)
        if ep.is_multiple_of(51) {
            let rels_before = mem.relations().len();
            let eps_before = mem.episode_count();
            // Imagined thoughts are strictly rejected by `RelationSource::InnerVoice`.
            let _ = mem.learn_relation_with_source_status(
                entities[0].entity,
                SemanticRelationKind::LocatedIn,
                entities[1].chain_locs[0],
                0.9,
                ep,
                RelationSource::InnerVoice,
            );
            if mem.relations().len() != rels_before || mem.episode_count() != eps_before {
                m67_imag_violations += 1;
            }
        }

        // 5. Distractor episodic stream pushing all 40 early anchors strictly past ring_cap=512
        if ep.is_multiple_of(4) {
            let d_idx = distractor_ep_count;
            distractor_ep_count += 1;
            let vec = hash_tokens_vec(&[format!("distractor_tok_{d_idx}"), format!("stream_{}", d_idx % 97)], DIM);
            mem.store_episodic_trace_with_modalities_and_timestamp(
                vec,
                Vec::new(),
                0.20,
                ep,
                vec![ModalityId::text()],
                base_ts + ep * 60,
            );
        }

        // 6. Periodic sleep consolidation (32 cycles in ContinualFull)
        if mode == PartAMode::ContinualFull && ep.is_multiple_of(PART_A_SLEEP_EVERY) {
            sleep_cycles += 1;
            let _ = mem.consolidate_sleep_at_cycle_and_epoch(&sleep_cfg, &[], sleep_cycles, ep);
        }
    }
    if mode == PartAMode::ContinualFull {
        let _ = mem.compress_evicted_episodes_in_sleep();
    }

    // --- Evaluate Final State ---
    let mut direct_hits = 0usize;
    let mut stale_retained = 0usize;
    let mut ripple_retracted_ok = 0usize;
    let mut ripple_new_ok = 0usize;
    let mut raw_id_leaks = 0usize;

    for (i, ent) in entities.iter().enumerate() {
        let rels = mem.relations_for(ent.entity);
        let target_cur = ent.chain_locs[3];
        let has_cur = rels
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::LocatedIn && t == target_cur);
        let stale_direct = (0..3usize)
            .filter(|&w| {
                rels.iter()
                    .any(|&(k, t, _)| k == SemanticRelationKind::LocatedIn && t == ent.chain_locs[w])
            })
            .count();
        stale_retained += stale_direct;
        if has_cur && stale_direct == 0 {
            direct_hits += 1;
        }
        let stale_ripple = (0..3usize).any(|w| {
            rels.iter().any(|&(k, t, _)| {
                k == SemanticRelationKind::LocatedIn
                    && (t == ent.chain_regions[w] || t == ent.chain_continents[w])
            })
        });
        if !stale_ripple {
            ripple_retracted_ok += 1;
        }
        let has_new_2hop = rels
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::LocatedIn && t == ent.chain_regions[3]);
        let has_new_3hop = rels
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::LocatedIn && t == ent.chain_continents[3]);
        if has_new_2hop && has_new_3hop {
            ripple_new_ok += 1;
        }

        let surf = mem.label_for(target_cur, &en);
        let ir = make_thought_ir_answer(
            target_cur,
            &surf,
            vec![format!("ent_{i} -> {surf}")],
            if has_cur { 0.95 } else { 0.1 },
            PART_A_EPOCHS,
        );
        if has_raw_id_leak(&ir) {
            raw_id_leaks += 1;
        }
        if mode == PartAMode::ContinualFull && i == 0 {
            samples.push(format!(
                "PartA revise ent_0: cur={surf} (stale_dir={stale_direct}, stale_rip={stale_ripple}, new_2h={has_new_2hop}, new_3h={has_new_3hop}) ThoughtIR={}",
                ir.to_sexpr()
            ));
        }
    }

    let dict_ok = dict_facts
        .iter()
        .filter(|&&(s, rel, t)| {
            mem.relations_for(s)
                .iter()
                .any(|&(k, tgt, _)| k == rel && tgt == t)
        })
        .count();
    let post_locality = measure_locality(&mem);
    let human_ok = (post_locality * locality_facts.len() as f32).round() as usize;

    // Quarantine & spurious noise checks
    let mut quarantine_leaks = 0usize;
    let mut spurious_noise_promoted = 0usize;
    for &nc in &noise_cids {
        if mem.concept_embedding(nc).is_some() {
            if !mem.is_quarantined(nc) {
                spurious_noise_promoted += 1;
            }
            // Check recall excludes quarantined concept
            if let Some(emb) = mem.concept_embedding(nc) {
                let (_, top) = mem.recall(emb, &[], &en, 5);
                if top.iter().any(|&(c, _, _)| c == nc) {
                    quarantine_leaks += 1;
                }
            }
        }
    }

    // Evicted episode recall past ring_cap=512
    let mut ep_hits = 0usize;
    for (q_vec, q_cids, target_ep) in &anchor_queries {
        let top5 = mem.search_episodes_hierarchical(q_vec, q_cids, 5, 16);
        if top5.iter().any(|(e, _)| e.origin_epoch == *target_ep) {
            ep_hits += 1;
        }
    }
    let evicted_total = mem.total_evicted_episodes();
    let ram_per_ev = if evicted_total > 0 {
        mem.estimated_episodic_chapter_ram_bytes() as f64 / evicted_total as f64
    } else {
        0.0
    };

    Ok(PartAArmReport {
        arm: mode.label().to_string(),
        epochs: PART_A_EPOCHS,
        sleep_cycles,
        direct_edit_pct: 100.0 * direct_hits as f32 / entities.len() as f32,
        stale_retained_count: stale_retained,
        ripple_retraction_pct: 100.0 * ripple_retracted_ok as f32 / entities.len() as f32,
        ripple_new_derivation_pct: 100.0 * ripple_new_ok as f32 / entities.len() as f32,
        locality_retention_pct: 100.0 * post_locality,
        bwt_pct: 100.0 * (post_locality - pre_locality),
        dict_protection_pct: 100.0 * dict_ok as f32 / dict_facts.len() as f32,
        human_protection_pct: 100.0 * human_ok as f32 / locality_facts.len() as f32,
        evicted_episode_recall_pct: 100.0 * ep_hits as f32 / anchor_queries.len() as f32,
        evicted_episodes_total: evicted_total as usize,
        chapter_count: mem.episodic_chapter_count(),
        ram_bytes_per_evicted_ep: ram_per_ev,
        quarantine_leaks,
        provenance_m67_leaks: m67_imag_violations,
        spurious_noise_promoted,
        thought_ir_raw_id_leaks: raw_id_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// =============================================================================
// Part B: Day-30 vs. Day-1 Continual Accumulation (ConceptExpr + Stitch + AGM + Cold Archive)
// =============================================================================

struct ListHost;

impl ProgramHost for ListHost {
    fn call_primitive(
        &mut self,
        concept: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let Some(first) = args.first() else {
            return Err(EvalFailure::ArityMismatch {
                expected: 1,
                got: args.len(),
            });
        };
        let ConceptValue::List(items) = first else {
            return Err(EvalFailure::TypeMismatch {
                expected: "List".to_string(),
                got: format!("{:?}", first.value_type()),
            });
        };
        let int_type_err = |v: &ConceptValue| EvalFailure::TypeMismatch {
            expected: "Int".to_string(),
            got: format!("{:?}", v.value_type()),
        };
        match concept {
            OP_DOUBLE => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    out.push(ConceptValue::Int(x.saturating_mul(2)));
                }
                Ok(ConceptValue::List(out))
            }
            OP_INC => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    out.push(ConceptValue::Int(x.saturating_add(1)));
                }
                Ok(ConceptValue::List(out))
            }
            OP_NEG => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    out.push(ConceptValue::Int(x.saturating_neg()));
                }
                Ok(ConceptValue::List(out))
            }
            OP_REVERSE => {
                let mut out = items.clone();
                out.reverse();
                Ok(ConceptValue::List(out))
            }
            OP_KEEP_POS => {
                let mut out = Vec::new();
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    if *x > 0 {
                        out.push(ConceptValue::Int(*x));
                    }
                }
                Ok(ConceptValue::List(out))
            }
            OP_SORT_ASC => {
                let mut nums = Vec::with_capacity(items.len());
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    nums.push(*x);
                }
                nums.sort_unstable();
                Ok(ConceptValue::List(nums.into_iter().map(ConceptValue::Int).collect()))
            }
            OP_DEDUP => {
                let mut out = Vec::new();
                for it in items {
                    if !out.contains(it) {
                        out.push(it.clone());
                    }
                }
                Ok(ConceptValue::List(out))
            }
            OP_SUM => {
                let mut s = 0i64;
                for it in items {
                    let ConceptValue::Int(x) = it else {
                        return Err(int_type_err(it));
                    };
                    s = s.saturating_add(*x);
                }
                Ok(ConceptValue::Int(s))
            }
            OP_FIRST => items
                .first()
                .cloned()
                .ok_or_else(|| EvalFailure::HostError("empty".to_string())),
            OP_LAST => items
                .last()
                .cloned()
                .ok_or_else(|| EvalFailure::HostError("empty".to_string())),
            _ => Err(EvalFailure::HostError(format!("unknown_op_{}", concept.0))),
        }
    }

    fn eval_relation(&self, _predicate: ConceptId, _args: &[ConceptValue]) -> bool {
        false
    }
}

#[derive(Debug, Clone)]
struct ListTask {
    id: u64,
    samples: Vec<ProgramExecutionSample>,
}

fn eval_expr_on_samples(
    expr: &ConceptExpr,
    lib: &ConceptProgramLibrary,
    samples: &[ProgramExecutionSample],
) -> bool {
    let budget = EvalBudget {
        max_eval_steps: 64,
        max_call_depth: 12,
        max_list_len: 32,
    };
    for s in samples {
        let mut host = ListHost;
        match evaluate_expr(expr, &s.args, lib, &mut host, budget) {
            Ok(ref out) if s.expected.as_ref() == Some(out) => {}
            _ => return false,
        }
    }
    true
}

fn make_pipeline_expr(ops: &[ConceptId]) -> ConceptExpr {
    let mut expr = ConceptExpr::Var(0);
    for &op in ops {
        expr = ConceptExpr::Call {
            concept: op,
            args: vec![expr],
        };
    }
    expr
}

fn make_list_task(id: u64, target_ops: &[ConceptId], inputs: &[&[i64]]) -> ListTask {
    let expr = make_pipeline_expr(target_ops);
    let empty = ConceptProgramLibrary::default();
    let budget = EvalBudget {
        max_eval_steps: 64,
        max_call_depth: 12,
        max_list_len: 32,
    };
    let mut samples = Vec::new();
    for inp in inputs {
        let val = ConceptValue::List(inp.iter().map(|&x| ConceptValue::Int(x)).collect());
        let mut host = ListHost;
        if let Ok(expected_output) = evaluate_expr(&expr, std::slice::from_ref(&val), &empty, &mut host, budget) {
            samples.push(ProgramExecutionSample {
                args: vec![val],
                expected: Some(expected_output),
                actual: None,
                failure: None,
                recovery_expr: None,
                epoch: 0,
            });
        }
    }
    ListTask { id, samples }
}

/// Zero-oracle breadth-first search over primitive ops and learned `ConceptProgram` macros.
fn bfs_solve_list_task(
    task: &ListTask,
    lib: &ConceptProgramLibrary,
    max_nodes: usize,
) -> (bool, usize, Option<ConceptExpr>) {
    let mut queue: VecDeque<ConceptExpr> = VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut nodes = 0usize;

    let active_macros: Vec<ConceptId> = lib
        .programs
        .iter()
        .filter(|p| p.arity == 1 && p.status != AbstractionStatus::Retired)
        .map(|p| p.concept_id)
        .collect();

    // Seed depth-1 transitions: macros first (shortest compositional jump), then list primitives.
    let mut seed_ops: Vec<ConceptId> = Vec::new();
    seed_ops.extend(active_macros.iter().copied());
    seed_ops.extend(LIST_OPS.iter().copied());

    queue.push_back(ConceptExpr::Var(0));

    let eval_budget = EvalBudget {
        max_eval_steps: 64,
        max_call_depth: 12,
        max_list_len: 32,
    };

    while let Some(cur) = queue.pop_front() {
        if nodes >= max_nodes {
            break;
        }
        // Only expand expressions whose current outputs on all samples are lists.
        let mut sig_parts = Vec::with_capacity(task.samples.len());
        let mut all_list = true;
        for s in &task.samples {
            let mut host = ListHost;
            match evaluate_expr(&cur, &s.args, lib, &mut host, eval_budget) {
                Ok(v @ ConceptValue::List(_)) => sig_parts.push(format!("{v:?}")),
                _ => {
                    all_list = false;
                    break;
                }
            }
        }
        if !all_list {
            continue;
        }
        let sig = sig_parts.join("|");
        if !visited.insert(sig) {
            continue;
        }

        // Try direct reducers (Sum/First/Last) without consuming extra list-expansion nodes.
        for &r_op in &REDUCE_OPS {
            let cand = ConceptExpr::Call {
                concept: r_op,
                args: vec![cur.clone()],
            };
            nodes += 1;
            if eval_expr_on_samples(&cand, lib, &task.samples) {
                return (true, nodes, Some(cand));
            }
            if nodes >= max_nodes {
                return (false, nodes, None);
            }
        }

        // Expand with active macros first, then list primitives.
        for &op in &seed_ops {
            let next = ConceptExpr::Call {
                concept: op,
                args: vec![cur.clone()],
            };
            if eval_expr_on_samples(&next, lib, &task.samples) {
                nodes += 1;
                return (true, nodes, Some(next));
            }
            queue.push_back(next);
        }
    }
    (false, nodes, None)
}

struct PartBUnfoldResolver<'a> {
    lib: &'a ConceptProgramLibrary,
    informed_names: HashMap<ConceptId, String>,
}

impl ConceptUnfoldResolver for PartBUnfoldResolver<'_> {
    fn listener_known_surface(
        &self,
        id: ConceptId,
        _lang: &LanguageTag,
        _listener: Option<ConceptId>,
    ) -> Option<String> {
        if let Some(name) = self.informed_names.get(&id) {
            return Some(name.clone());
        }
        op_label(id).map(ToString::to_string)
    }

    fn concept_definition(&self, _id: ConceptId, _lang: &LanguageTag) -> Option<ConceptUnfoldDefinition> {
        None
    }

    fn concept_program(&self, id: ConceptId) -> Option<&ConceptProgram> {
        self.lib.get(id)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartBMode {
    Day1Fresh,
    Day30NoSleep,
    Day30Accumulated,
}

impl PartBMode {
    fn label(self) -> &'static str {
        match self {
            Self::Day1Fresh => "day1_fresh_baseline",
            Self::Day30NoSleep => "day30_no_sleep_ablation",
            Self::Day30Accumulated => "day30_accumulated_full",
        }
    }
}

fn build_part_b_tasks() -> (Vec<ListTask>, Vec<ListTask>, Vec<ListTask>) {
    let inputs_a: &[&[i64]] = &[&[-2, 3, 1, 3], &[0, 4, -1, 2], &[5, -3, 2, 2]];
    let inputs_b: &[&[i64]] = &[&[3, -2, 1, 3, 0], &[-4, 2, 2, 5], &[1, 4, -1, 4]];

    // Days 1-4 tasks share recurring 2-op motifs (Inc->Double, KeepPos->SortAsc) -> organic L1s
    let early_tasks = vec![
        make_list_task(1, &[OP_INC, OP_DOUBLE], inputs_a),
        make_list_task(2, &[OP_INC, OP_DOUBLE], inputs_b),
        make_list_task(3, &[OP_INC, OP_DOUBLE, OP_REVERSE], inputs_a),
        make_list_task(4, &[OP_KEEP_POS, OP_SORT_ASC], inputs_a),
        make_list_task(5, &[OP_KEEP_POS, OP_SORT_ASC], inputs_b),
        make_list_task(6, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP], inputs_a),
    ];

    // Days 5-8 tasks compose those L1 motifs -> organic L2+ macros
    let mid_tasks = vec![
        make_list_task(7, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE], inputs_a),
        make_list_task(8, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE], inputs_b),
        make_list_task(9, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_SUM], inputs_a),
        make_list_task(10, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_LAST], inputs_b),
        make_list_task(11, &[OP_INC, OP_DOUBLE, OP_KEEP_POS, OP_SORT_ASC], inputs_a),
        make_list_task(12, &[OP_INC, OP_DOUBLE, OP_KEEP_POS, OP_SORT_ASC], inputs_b),
    ];

    // 12 unseen Day-31 deeper compositions (evaluated under tight max_nodes=140)
    let unseen_inputs: &[&[i64]] = &[&[-3, 4, 1, 4, 2], &[2, -1, 5, 0, 2], &[3, 3, -2, 6]];
    let day31_tasks = vec![
        make_list_task(101, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_SUM], unseen_inputs),
        make_list_task(102, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_FIRST], unseen_inputs),
        make_list_task(103, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_LAST], unseen_inputs),
        make_list_task(104, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_REVERSE], unseen_inputs),
        make_list_task(105, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DEDUP], unseen_inputs),
        make_list_task(106, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_NEG], unseen_inputs),
        make_list_task(107, &[OP_INC, OP_DOUBLE, OP_KEEP_POS, OP_SORT_ASC, OP_SUM], unseen_inputs),
        make_list_task(108, &[OP_INC, OP_DOUBLE, OP_KEEP_POS, OP_SORT_ASC, OP_FIRST], unseen_inputs),
        make_list_task(109, &[OP_INC, OP_DOUBLE, OP_KEEP_POS, OP_SORT_ASC, OP_LAST], unseen_inputs),
        make_list_task(110, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP, OP_INC, OP_DOUBLE], unseen_inputs),
        make_list_task(111, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_INC], unseen_inputs),
        make_list_task(112, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DOUBLE], unseen_inputs),
    ];

    (early_tasks, mid_tasks, day31_tasks)
}

fn run_part_b_arm(
    mode: PartBMode,
    seed: u64,
    hygiene: &mut Pillar2HygieneReport,
    samples: &mut Vec<String>,
) -> Result<PartBArmReport, WorkspaceError> {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let tmp = TempDirGuard::new(mode.label())?;
    let mut rng = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x1234_5678_9ABC_DEF0;

    let mut mem = AssociativeMemory::new(DIM);
    mem.set_max_episodes(PART_B_RING_CAP);
    let enable_sleep = mode == PartBMode::Day30Accumulated;
    mem.set_episodic_compression_enabled(enable_sleep);
    if enable_sleep {
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(tmp.path())));
    }
    let sleep_cfg = SleepConfig::default();
    let stitch_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 1,
        min_mdl_gain: 0.4,
        max_inventions_per_cycle: 6,
        max_search_expansions: 512,
        min_body_cost: 2,
        eval_budget: EvalBudget {
            max_eval_steps: 64,
            max_call_depth: 12,
            max_list_len: 32,
        },
    };

    let (early_tasks, mid_tasks, day31_tasks) = build_part_b_tasks();

    // Domain 2: 8 causal/relational 3-hop chains (2 revised on Day 22/27; 6 stay untouched)
    let mut dom2_chains: Vec<(ConceptId, ConceptId, ConceptId, ConceptId, ConceptId, ConceptId)> =
        Vec::new();
    for i in 0..8usize {
        let a = insert_named(&mut mem, &en, &format!("d2_a_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let b = insert_named(&mut mem, &en, &format!("d2_b_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let c = insert_named(&mut mem, &en, &format!("d2_c_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let d = insert_named(&mut mem, &en, &format!("d2_d_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let b_new = insert_named(&mut mem, &en, &format!("d2_bnew_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let c_new = insert_named(&mut mem, &en, &format!("d2_cnew_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        dom2_chains.push((a, b, c, d, b_new, c_new));
    }

    // Domain 3: 6 Day-1 episodic anchors evicted strictly past ring_cap=256
    let mut dom3_anchors: Vec<(Vec<f32>, Vec<ConceptId>, u64)> = Vec::new();
    let base_ts = 1_720_000_000u64;

    let mut noise_skills_minted = 0usize;
    let mut daily_noise_cids: Vec<ConceptId> = Vec::new();
    let mut quarantine_leaks = 0usize;
    let mut m67_leaks = 0usize;

    let mut r_days = Vec::new();
    let mut r_dom1 = Vec::new();
    let mut r_dom2 = Vec::new();
    let mut r_dom3 = Vec::new();
    let mut r_dom1_ref: Option<f32> = None;
    let mut r_dom2_ref: Option<f32> = None;
    let mut r_dom3_ref: Option<f32> = None;

    let probe_dom1 = |m: &AssociativeMemory| -> f32 {
        let lib = m.concept_programs();
        let hits = early_tasks
            .iter()
            .filter(|t| bfs_solve_list_task(t, lib, PART_B_PROC_MAX_NODES).0)
            .count();
        100.0 * hits as f32 / early_tasks.len() as f32
    };
    let probe_dom2 = |m: &AssociativeMemory| -> f32 {
        // Fraction of the 6 untouched chains whose 2-hop & 3-hop edges hold
        let hits = dom2_chains
            .iter()
            .skip(2)
            .filter(|&&(a, b, c, d, _, _)| {
                let rs = m.relations_for(a);
                rs.iter().any(|r| r.1 == b)
                    && (m.relations_for(b).iter().any(|r| r.1 == c)
                        && m.relations_for(c).iter().any(|r| r.1 == d))
            })
            .count();
        100.0 * hits as f32 / 6.0
    };
    let probe_dom3 = |m: &AssociativeMemory, anchors: &[(Vec<f32>, Vec<ConceptId>, u64)]| -> f32 {
        if anchors.is_empty() {
            return 0.0;
        }
        let hits = anchors
            .iter()
            .filter(|(qv, qc, target_ep)| {
                m.search_episodes_hierarchical(qv, qc, 5, 16)
                    .iter()
                    .any(|(e, _)| e.origin_epoch == *target_ep)
            })
            .count();
        100.0 * hits as f32 / anchors.len() as f32
    };

    let active_days = if mode == PartBMode::Day1Fresh {
        1
    } else {
        PART_B_DAYS
    };

    for day in 1..=active_days {
        let ep_base = (day as u64) * 100;

        // Domain 1: Days 1-4 early tasks; Days 5-8 mid tasks (composing L1 -> L2+)
        if mode != PartBMode::Day1Fresh {
            if day <= 4 {
                for task in &early_tasks {
                    let (ok, _, expr) = bfs_solve_list_task(task, mem.concept_programs(), PART_B_WAKE_MAX_NODES);
                    if ok {
                        if let Some(e) = expr {
                            let _ = mem.record_wake_program_trace(
                                ProgramTrace {
                                    task_id: task.id + (day as u64) * 1_000,
                                    expr: e,
                                    io_samples: task
                                        .samples
                                        .iter()
                                        .filter_map(|s| {
                                            s.expected.clone().map(|out| (s.args.clone(), out))
                                        })
                                        .collect(),
                                    epoch: ep_base + task.id,
                                    is_imagination: false,
                                },
                                false,
                            );
                        }
                    }
                }
            } else if day <= 8 {
                for task in &mid_tasks {
                    let (ok, _, expr) = bfs_solve_list_task(task, mem.concept_programs(), PART_B_WAKE_MAX_NODES);
                    if ok {
                        if let Some(e) = expr {
                            let _ = mem.record_wake_program_trace(
                                ProgramTrace {
                                    task_id: task.id + (day as u64) * 1_000,
                                    expr: e,
                                    io_samples: task
                                        .samples
                                        .iter()
                                        .filter_map(|s| {
                                            s.expected.clone().map(|out| (s.args.clone(), out))
                                        })
                                        .collect(),
                                    epoch: ep_base + task.id,
                                    is_imagination: false,
                                },
                                false,
                            );
                        }
                    }
                }
            }
        }

        // Domain 2: seed chains on Day 1 (Day-1 fresh) or Days 6-10; revise 2 chains on Days 22 & 27
        if day == 1 && mode == PartBMode::Day1Fresh {
            for &(a, b, c, d, _, _) in &dom2_chains {
                mem.learn_relation_with_source(a, SemanticRelationKind::Causes, b, 0.90, ep_base, RelationSource::HumanDirect);
                mem.learn_relation_with_source(b, SemanticRelationKind::Causes, c, 0.90, ep_base, RelationSource::HumanDirect);
                mem.learn_relation_with_source(c, SemanticRelationKind::Causes, d, 0.90, ep_base, RelationSource::HumanDirect);
            }
        } else if day == 6 && mode != PartBMode::Day1Fresh {
            for &(a, b, c, d, _, _) in &dom2_chains {
                mem.learn_relation_with_source(a, SemanticRelationKind::Causes, b, 0.90, ep_base, RelationSource::HumanDirect);
                mem.learn_relation_with_source(b, SemanticRelationKind::Causes, c, 0.90, ep_base, RelationSource::HumanDirect);
                mem.learn_relation_with_source(c, SemanticRelationKind::Causes, d, 0.90, ep_base, RelationSource::HumanDirect);
                if enable_sleep {
                    let _ = mem.derive_transitive_hypotheses_for(a, SemanticRelationKind::Causes, ep_base + 1);
                }
            }
        }
        if (day == 22 || day == 27) && mode != PartBMode::Day1Fresh {
            let idx = if day == 22 { 0 } else { 1 };
            let (a, _, _, _, b_new, c_new) = dom2_chains[idx];
            mem.learn_relation_with_source(b_new, SemanticRelationKind::Causes, c_new, 0.90, ep_base, RelationSource::HumanDirect);
            let _ = mem.supersede_relation_with_source(a, SemanticRelationKind::Causes, b_new, 0.90, ep_base + 2, RelationSource::HumanDirect);
            if enable_sleep {
                let _ = mem.derive_transitive_hypotheses_for(a, SemanticRelationKind::Causes, ep_base + 3);
            }
        }

        // Domain 3: Day 1 plants 6 anchor episodes; Days 2-30 stream 24 distractors/day -> full eviction
        if day == 1 {
            for i in 0..6usize {
                let ep_id = 10 + i as u64;
                let ta = insert_named(&mut mem, &en, &format!("d3_anchor_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), ep_id)?;
                let tb = insert_named(&mut mem, &en, &format!("d3_tag_{i}"), SemanticCategory::Abstract, splitmix64(&mut rng), ep_id)?;
                let qv = hash_tokens_vec(&[format!("d3_anchor_{i}"), format!("d3_tag_{i}")], DIM);
                mem.store_episodic_trace_with_modalities_and_timestamp(
                    qv.clone(),
                    vec![(ta, 0.95), (tb, 0.90)],
                    0.45,
                    ep_id,
                    vec![ModalityId::text()],
                    base_ts + ep_id * 60,
                );
                dom3_anchors.push((qv, vec![ta, tb], ep_id));
            }
        } else {
            for k in 0..24usize {
                let ep_id = ep_base + k as u64;
                let v = hash_tokens_vec(&[format!("d3_noise_{day}_{k}")], DIM);
                mem.store_episodic_trace_with_modalities_and_timestamp(
                    v,
                    Vec::new(),
                    0.20,
                    ep_id,
                    vec![ModalityId::text()],
                    base_ts + ep_id * 60,
                );
            }
        }

        // Domain 4: daily quarantined noise token + M67 imagined trace rejection check
        if mode != PartBMode::Day1Fresh {
            let noise_tok = format!("b{day:02}q7z{}x", (day * 29) % 89);
            let ncid = insert_named(
                &mut mem,
                &en,
                &noise_tok,
                SemanticCategory::Unknown,
                splitmix64(&mut rng),
                ep_base,
            )?;
            mem.quarantine_corpus_induced(ncid, ep_base);
            daily_noise_cids.push(ncid);

            let rels_before = mem.relations().len();
            let _ = mem.learn_relation_with_source_status(
                dom2_chains[0].0,
                SemanticRelationKind::Causes,
                dom2_chains[1].3,
                0.9,
                ep_base,
                RelationSource::InnerVoice,
            );
            if mem.relations().len() != rels_before {
                m67_leaks += 1;
            }
        }

        // Nightly sleep (ONLY in Day30Accumulated)
        if enable_sleep {
            let mut host = ListHost;
            let _ = mem.consolidate_concept_programs_stitch(&stitch_cfg, Some(&mut host), ep_base + 50);
            let _ = mem.consolidate_sleep_at_cycle_and_epoch(&sleep_cfg, &[], day as u64, ep_base + 90);
        }

        // Capture true post-training reference scores for Lopez-Paz & Ranzato (R-312) BWT.
        if day == 1 {
            r_dom3_ref = Some(probe_dom3(&mem, &dom3_anchors));
        }
        if day == 8 {
            r_dom1_ref = Some(probe_dom1(&mem));
        }
        if day == 10 {
            r_dom2_ref = Some(probe_dom2(&mem));
        }

        // Record R_{d, j} matrix at Days 1, 10, 20, 30
        if matches!(day, 1 | 10 | 20 | 30) {
            r_days.push(day);
            r_dom1.push(probe_dom1(&mem));
            r_dom2.push(probe_dom2(&mem));
            r_dom3.push(probe_dom3(&mem, &dom3_anchors));
        }
    }
    if enable_sleep {
        let _ = mem.compress_evicted_episodes_in_sleep();
    }

    // Separate noise-skill rejection test (20 random non-repeating procedural traces -> 0 invented)
    if enable_sleep {
        let mut noise_mem = AssociativeMemory::new(DIM);
        for i in 0..20usize {
            let op_a = ConceptId(90_000 + (i * 3) as u32);
            let op_b = ConceptId(90_000 + (i * 3 + 1) as u32);
            let op_c = ConceptId(90_000 + (i * 3 + 2) as u32);
            let _ = noise_mem.record_wake_program_trace(
                ProgramTrace {
                    task_id: 90_000 + i as u64,
                    expr: make_pipeline_expr(&[op_a, op_b, op_c]),
                    io_samples: Vec::new(),
                    epoch: 100 + i as u64,
                    is_imagination: false,
                },
                false,
            );
        }
        let mut host = ListHost;
        let rep = noise_mem.consolidate_concept_programs_stitch(
            &StitchConfig {
                min_task_support: 2,
                max_arity: 1,
                min_mdl_gain: 0.5,
                max_inventions_per_cycle: 4,
                max_search_expansions: 512,
                min_body_cost: 2,
                eval_budget: EvalBudget::default(),
            },
            Some(&mut host),
            200,
        );
        noise_skills_minted = rep.admitted_concepts.len();
    }

    // --- Day-31 Unseen Transfer Evaluation (24 tasks: 12 proc + 6 relational + 6 episodic) ---
    let mut proc_solved = 0usize;
    let mut proc_nodes_sum = 0usize;
    let proc_t0 = Instant::now();
    for task in &day31_tasks {
        let (ok, nodes, _) = bfs_solve_list_task(task, mem.concept_programs(), PART_B_PROC_MAX_NODES);
        if ok {
            proc_solved += 1;
        }
        proc_nodes_sum += nodes;
    }
    let mean_proc_ms = proc_t0.elapsed().as_secs_f64() * 1000.0 / day31_tasks.len() as f64;
    let mean_proc_nodes = proc_nodes_sum as f32 / day31_tasks.len() as f32;

    // 6 unseen Day-31 relational queries (2 revised chains + 4 untouched chains)
    let mut rel_solved = 0usize;
    for (idx, &(a, b, c, d, b_new, c_new)) in dom2_chains.iter().enumerate().take(6) {
        let rs = mem.relations_for(a);
        let ok = if idx < 2 {
            // Post-revision: old b absent, new b_new present, new 2-hop c_new present
            let has_new = rs.iter().any(|r| r.1 == b_new);
            let no_old = !rs.iter().any(|r| r.1 == b);
            let has_2hop = rs.iter().any(|r| r.1 == c_new);
            has_new && no_old && has_2hop
        } else {
            // Untouched: a -> b, b -> c, c -> d all intact
            rs.iter().any(|r| r.1 == b)
                && mem.relations_for(b).iter().any(|r| r.1 == c)
                && mem.relations_for(c).iter().any(|r| r.1 == d)
        };
        if ok {
            rel_solved += 1;
        }
    }

    // 6 Day-31 cold episodic queries
    let mut ep_solved = 0usize;
    for (qv, qc, target_ep) in &dom3_anchors {
        if mem
            .search_episodes_hierarchical(qv, qc, 5, 16)
            .iter()
            .any(|(e, _)| e.origin_epoch == *target_ep)
        {
            ep_solved += 1;
        }
    }

    let day31_solved = proc_solved + rel_solved + ep_solved;
    let day31_total = 24usize;

    let bwt_d1 = match (r_dom1_ref, r_dom1.last()) {
        (Some(ref_s), Some(&end_s)) => end_s - ref_s,
        _ => 0.0,
    };
    let bwt_d2 = match (r_dom2_ref, r_dom2.last()) {
        (Some(ref_s), Some(&end_s)) => end_s - ref_s,
        _ => 0.0,
    };
    let bwt_d3 = match (r_dom3_ref, r_dom3.last()) {
        (Some(ref_s), Some(&end_s)) => end_s - ref_s,
        _ => 0.0,
    };
    let bwt_mean = (bwt_d1 + bwt_d2 + bwt_d3) / 3.0;

    let invented_programs = mem.concept_programs().active_count();
    let max_abstraction_level = mem
        .concept_programs()
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.abstraction_level)
        .max()
        .unwrap_or(0);

    // CBOR v4 cold reload parity + ToM unfolding compression check on Day30Accumulated
    let mut cbor_ok = true;
    if mode == PartBMode::Day30Accumulated {
        let cbor_path = tmp.path().join("day30_memory.cbor");
        mem.save_cbor(&cbor_path)
            .map_err(|e| WorkspaceError::Store(format!("save day30 cbor: {e}")))?;
        let mut reloaded = AssociativeMemory::load_cbor(&cbor_path)
            .map_err(|e| WorkspaceError::Store(format!("load day30 cbor: {e}")))?;
        reloaded.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(tmp.path())));
        let skills_ok = reloaded.concept_programs().active_count() == invented_programs;
        let rev_ok = !reloaded.relations_for(dom2_chains[0].0).iter().any(|r| r.1 == dom2_chains[0].1)
            && reloaded.relations_for(dom2_chains[0].0).iter().any(|r| r.1 == dom2_chains[0].4);
        let ep_ok = dom3_anchors.iter().all(|(qv, qc, target_ep)| {
            reloaded
                .search_episodes_hierarchical(qv, qc, 5, 16)
                .iter()
                .any(|(e, _)| e.origin_epoch == *target_ep)
        });
        cbor_ok = skills_ok && rev_ok && ep_ok;
        hygiene.cbor_v4_day30_ok = skills_ok;
        hygiene.cbor_v4_revision_ok = rev_ok;
        hygiene.cbor_v4_episodes_ok = ep_ok;
        hygiene.noise_skills_minted = noise_skills_minted;
        hygiene.noise_traces_tested = 20;

        // ToM compression gate on highest-level invented program
        if let Some(best) = mem
            .concept_programs()
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .max_by_key(|p| (p.abstraction_level, p.body.ast_cost()))
        {
            let uninf_resolver = PartBUnfoldResolver {
                lib: mem.concept_programs(),
                informed_names: HashMap::new(),
            };
            let mut informed_names = HashMap::new();
            informed_names.insert(best.concept_id, "clean_double_skill".to_string());
            let inf_resolver = PartBUnfoldResolver {
                lib: mem.concept_programs(),
                informed_names,
            };
            let uninf_node = unfold_concept_program_for_listener(
                best,
                &en,
                None,
                &uninf_resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            );
            let inf_node = unfold_concept_program_for_listener(
                best,
                &en,
                None,
                &inf_resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            );
            let uninf_ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::Answer,
                target_lang: en.clone(),
                listener_id: None,
                nodes: vec![uninf_node],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: Some(true),
                epoch: 3000,
            };
            let inf_ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::Answer,
                target_lang: en.clone(),
                listener_id: None,
                nodes: vec![inf_node],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: Some(true),
                epoch: 3000,
            };
            let uninf_n = uninf_ir.node_count();
            let inf_n = inf_ir.node_count();
            hygiene.tom_uninformed_nodes = uninf_n;
            hygiene.tom_informed_nodes = inf_n;
            hygiene.tom_compression_pct = if uninf_n > 0 {
                100.0 * (uninf_n.saturating_sub(inf_n)) as f32 / uninf_n as f32
            } else {
                0.0
            };
            hygiene.tom_diff = uninf_n > inf_n;
            if has_raw_id_leak(&uninf_ir) || has_raw_id_leak(&inf_ir) {
                hygiene.raw_id_leaks_total += 1;
            }
            samples.push(format!(
                "PartB Day30 top skill cid={} lvl={} ToM {uninf_n}->{inf_n} ({:.1}%): {}",
                best.concept_id.0, best.abstraction_level, hygiene.tom_compression_pct, uninf_ir.to_sexpr()
            ));
        }
    }

    // Real quarantine check: none of the daily quarantined noise tokens may leak into recall.
    for &nc in &daily_noise_cids {
        if let Some(emb) = mem.concept_embedding(nc) {
            let (_, top) = mem.recall(emb, &[], &en, 5);
            if top.iter().any(|&(c, _, _)| c == nc) {
                quarantine_leaks += 1;
            }
        }
    }

    Ok(PartBArmReport {
        arm: mode.label().to_string(),
        day31_overall_pct: 100.0 * day31_solved as f32 / day31_total as f32,
        day31_procedural_pct: 100.0 * proc_solved as f32 / 12.0,
        day31_relational_pct: 100.0 * rel_solved as f32 / 6.0,
        day31_episodic_pct: 100.0 * ep_solved as f32 / 6.0,
        day31_solved,
        day31_total,
        mean_proc_nodes,
        mean_proc_ms,
        r_matrix_days: r_days,
        r_matrix_dom1: r_dom1,
        r_matrix_dom2: r_dom2,
        r_matrix_dom3: r_dom3,
        bwt_domain1_pct: bwt_d1,
        bwt_domain2_pct: bwt_d2,
        bwt_domain3_pct: bwt_d3,
        bwt_mean_pct: bwt_mean,
        invented_programs,
        max_abstraction_level,
        noise_skills_minted,
        quarantine_leaks,
        m67_leaks,
        cbor_v4_reload_parity: cbor_ok,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// =============================================================================
// Part C: External Blind Full Splits (LongMemEval n=500 & LoCoMo n=1,982)
// =============================================================================

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an" | "the" | "and" | "or" | "but" | "in" | "on" | "at" | "to" | "for" | "of"
            | "with" | "by" | "from" | "as" | "is" | "was" | "are" | "were" | "be" | "been"
            | "being" | "have" | "has" | "had" | "do" | "does" | "did" | "will" | "would"
            | "could" | "should" | "may" | "might" | "can" | "this" | "that" | "these" | "those"
            | "it" | "its" | "i" | "me" | "my" | "mine" | "you" | "your" | "yours" | "we" | "our"
            | "they" | "them" | "their" | "he" | "him" | "his" | "she" | "her" | "what" | "which"
            | "who" | "whom" | "where" | "when" | "why" | "how" | "many" | "much" | "some" | "any"
            | "not" | "no" | "yes" | "just" | "very" | "too" | "also" | "so" | "if" | "then"
            | "about" | "into" | "over" | "after" | "before" | "up" | "down" | "out" | "get"
            | "got" | "like" | "know" | "think" | "said" | "told" | "tell" | "one" | "two"
    )
}

fn extract_tokens(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2 && !is_stopword(w))
        .map(ToOwned::to_owned)
        .collect()
}

fn singularize_en(word: &str) -> String {
    if word.len() > 4 && word.ends_with("ies") {
        format!("{}y", &word[..word.len() - 3])
    } else if word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") {
        word[..word.len() - 1].to_string()
    } else {
        word.to_string()
    }
}

fn json_val_to_str(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TempPref {
    None,
    Earliest,
    Latest,
}

fn detect_temp_pref(q: &str) -> TempPref {
    let lower = q.to_ascii_lowercase();
    if lower.contains("first ")
        || lower.contains("earliest")
        || lower.contains("originally")
        || lower.contains("initial ")
        || lower.contains("before ")
    {
        TempPref::Earliest
    } else if lower.contains("latest")
        || lower.contains("currently")
        || lower.contains("most recent")
        || lower.contains("updated")
        || lower.contains(" now")
        || lower.contains("last ")
        || lower.contains("current ")
    {
        TempPref::Latest
    } else {
        TempPref::None
    }
}

fn parse_lme_date_hours(date_str: &str) -> f64 {
    let head = date_str.split_whitespace().next().unwrap_or("");
    let mut parts = head.split('/');
    let y = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let m = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let d = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let time_part = date_str.split_whitespace().last().unwrap_or("00:00");
    let mut tp = time_part.split(':');
    let hh = tp.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let mm = tp.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    ((y * 365.25 + m * 30.44 + d) * 24.0) + hh + mm / 60.0
}

/// Build a reusable token -> turn-list inverted index for `HippoRAG` associative spreading
/// over borrowed token sets (zero `HashSet` cloning).
fn build_token_inv_index_refs<'a>(
    turn_tokens: &[&'a HashSet<String>],
    df: &HashMap<&str, usize>,
    max_df_frac: f32,
) -> HashMap<&'a str, Vec<usize>> {
    let n_turns = turn_tokens.len();
    let max_df = ((n_turns as f32) * max_df_frac).max(2.0) as usize;
    let mut inv_index: HashMap<&'a str, Vec<usize>> = HashMap::new();
    for (ti, toks) in turn_tokens.iter().enumerate() {
        for tok in toks.iter() {
            let d = df.get(tok.as_str()).copied().unwrap_or(0);
            if (1..=max_df).contains(&d) {
                inv_index.entry(tok.as_str()).or_default().push(ti);
            }
        }
    }
    inv_index
}

/// Unsupervised 2-hop `HippoRAG`-style Personalized-PageRank associative spreading over borrowed
/// token sets (`M132`, `R-311`, zero `HashSet` cloning).
fn hipporag_turn_spread_with_index_refs(
    turn_tokens: &[&HashSet<String>],
    inv_index: &HashMap<&str, Vec<usize>>,
    q_tokens: &[String],
) -> Vec<f32> {
    let n_turns = turn_tokens.len();
    if n_turns == 0 || q_tokens.is_empty() {
        return vec![0.0; n_turns];
    }

    let n_f = n_turns as f32;
    let mean_len = (turn_tokens.iter().map(|s| s.len()).sum::<usize>() as f32 / n_f).max(1.0);
    let len_norm = |ti: usize| -> f32 {
        1.0 / (0.5 + 0.5 * (turn_tokens[ti].len() as f32 / mean_len))
    };
    let mut scores = vec![0.0f32; n_turns];
    let mut hop1_turns: HashMap<usize, f32> = HashMap::new();

    for qt in q_tokens {
        let q_sing = singularize_en(qt);
        let matches = inv_index
            .get(qt.as_str())
            .or_else(|| inv_index.get(q_sing.as_str()));
        if let Some(list) = matches {
            let idf = ((n_f + 1.0) / (list.len() as f32 + 1.0)).ln().max(0.1);
            let w = idf / (list.len() as f32).sqrt();
            for &ti in list {
                let wn = w * len_norm(ti);
                *hop1_turns.entry(ti).or_insert(0.0) += wn;
                scores[ti] += wn;
            }
        }
    }

    let mut top_h1: Vec<(usize, f32)> = hop1_turns.into_iter().collect();
    top_h1.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_h1.truncate(8);

    let damping = 0.35f32;
    for (src_ti, src_mass) in top_h1 {
        for tok in turn_tokens[src_ti] {
            if let Some(nbrs) = inv_index.get(tok.as_str()) {
                if !(2..=6).contains(&nbrs.len()) {
                    continue;
                }
                let share = damping * src_mass / (nbrs.len() as f32);
                for &dst_ti in nbrs {
                    if dst_ti != src_ti {
                        scores[dst_ti] += share * len_norm(dst_ti);
                    }
                }
            }
        }
    }

    let max_s = scores.iter().copied().fold(0.0f32, f32::max);
    if max_s > 1e-6 {
        for s in &mut scores {
            *s /= max_s;
        }
    }
    scores
}

/// Build a reusable token -> turn-list inverted index for `HippoRAG` associative spreading.
fn build_token_inv_index<'a>(
    turn_tokens: &'a [HashSet<String>],
    df: &HashMap<&str, usize>,
    max_df_frac: f32,
) -> HashMap<&'a str, Vec<usize>> {
    let n_turns = turn_tokens.len();
    let max_df = ((n_turns as f32) * max_df_frac).max(2.0) as usize;
    let mut inv_index: HashMap<&'a str, Vec<usize>> = HashMap::new();
    for (ti, toks) in turn_tokens.iter().enumerate() {
        for tok in toks {
            let d = df.get(tok.as_str()).copied().unwrap_or(0);
            if (1..=max_df).contains(&d) {
                inv_index.entry(tok.as_str()).or_default().push(ti);
            }
        }
    }
    inv_index
}

/// Unsupervised 2-hop `HippoRAG`-style Personalized-PageRank associative spreading over a
/// conversation's bipartite `(turn <-> rare_token)` graph (`M132`, `R-311`).
/// Zero labels, zero LLM, strictly skips overly generic high-DF tokens.
fn hipporag_turn_spread_with_index(
    turn_tokens: &[HashSet<String>],
    inv_index: &HashMap<&str, Vec<usize>>,
    q_tokens: &[String],
) -> Vec<f32> {
    let n_turns = turn_tokens.len();
    if n_turns == 0 || q_tokens.is_empty() {
        return vec![0.0; n_turns];
    }

    let n_f = n_turns as f32;
    let mean_len = (turn_tokens.iter().map(|s| s.len()).sum::<usize>() as f32 / n_f).max(1.0);
    let len_norm = |ti: usize| -> f32 {
        1.0 / (0.5 + 0.5 * (turn_tokens[ti].len() as f32 / mean_len))
    };
    let mut scores = vec![0.0f32; n_turns];
    let mut hop1_turns: HashMap<usize, f32> = HashMap::new();

    // Hop 1: query tokens -> matching turns (IDF-weighted, BM25-style length-normalized)
    for qt in q_tokens {
        let q_sing = singularize_en(qt);
        let matches = inv_index
            .get(qt.as_str())
            .or_else(|| inv_index.get(q_sing.as_str()));
        if let Some(list) = matches {
            let idf = ((n_f + 1.0) / (list.len() as f32 + 1.0)).ln().max(0.1);
            let w = idf / (list.len() as f32).sqrt();
            for &ti in list {
                let wn = w * len_norm(ti);
                *hop1_turns.entry(ti).or_insert(0.0) += wn;
                scores[ti] += wn;
            }
        }
    }

    // Hop 2: top-8 hop-1 turns -> bridge rare tokens -> co-occurring turns (damping=0.35, length-normalized)
    let mut top_h1: Vec<(usize, f32)> = hop1_turns.into_iter().collect();
    top_h1.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_h1.truncate(8);

    let damping = 0.35f32;
    for (src_ti, src_mass) in top_h1 {
        for tok in &turn_tokens[src_ti] {
            if let Some(nbrs) = inv_index.get(tok.as_str()) {
                // Only bridge through rare entity-like tokens appearing in 2..=6 turns
                if !(2..=6).contains(&nbrs.len()) {
                    continue;
                }
                let share = damping * src_mass / (nbrs.len() as f32);
                for &dst_ti in nbrs {
                    if dst_ti != src_ti {
                        scores[dst_ti] += share * len_norm(dst_ti);
                    }
                }
            }
        }
    }

    let max_s = scores.iter().copied().fold(0.0f32, f32::max);
    if max_s > 1e-6 {
        for s in &mut scores {
            *s /= max_s;
        }
    }
    scores
}

/// Detect unsupervised query-relevant lexical overlap ratio (used for abstention & supersession).
fn lexical_idf_ratio(
    q_tokens: &[String],
    doc_tokens: &HashSet<String>,
    df: &HashMap<&str, usize>,
    n_docs: f32,
    q_idf_denom: f32,
) -> f32 {
    let mut match_idf = 0.0f32;
    for qt in q_tokens {
        if doc_tokens.contains(qt) {
            let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
            match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
        } else {
            let sing = singularize_en(qt);
            if sing != *qt && doc_tokens.contains(&sing) {
                let d = df.get(sing.as_str()).copied().unwrap_or(0) as f32;
                match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2) * 0.85;
            }
        }
    }
    (match_idf / q_idf_denom).clamp(0.0, 1.0)
}

#[derive(Debug, Deserialize)]
struct LmeTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LmeItem {
    question_id: String,
    question_type: String,
    question: String,
    answer: serde_json::Value,
    #[serde(default)]
    question_date: Option<String>,
    #[serde(default)]
    haystack_dates: Vec<String>,
    haystack_sessions: Vec<Vec<LmeTurn>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartCArm {
    LexicalBm25,
    Step0Multiview,
    Pillar2Full,
}

impl PartCArm {
    fn label(self) -> &'static str {
        match self {
            Self::LexicalBm25 => "lexical_bm25_only",
            Self::Step0Multiview => "step0_multiview_baseline",
            Self::Pillar2Full => "neuroaxis_pillar2_full",
        }
    }
}

#[derive(Default, Clone, Copy)]
struct LmeArmItemAcc {
    answerable: usize,
    abstention: usize,
    r5_hits: usize,
    ans5_hits: usize,
    ku_total: usize,
    ku_hits: usize,
    tr_total: usize,
    tr_hits: usize,
    abs_correct: usize,
    ans_non_abs: usize,
    raw_id_leaks: usize,
}

impl LmeArmItemAcc {
    fn add(&mut self, other: Self) {
        self.answerable += other.answerable;
        self.abstention += other.abstention;
        self.r5_hits += other.r5_hits;
        self.ans5_hits += other.ans5_hits;
        self.ku_total += other.ku_total;
        self.ku_hits += other.ku_hits;
        self.tr_total += other.tr_total;
        self.tr_hits += other.tr_hits;
        self.abs_correct += other.abs_correct;
        self.ans_non_abs += other.ans_non_abs;
        self.raw_id_leaks += other.raw_id_leaks;
    }

    fn into_report(self, arm: PartCArm, elapsed_ms: f64) -> LongMemEvalArmReport {
        let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
        let abs_r = pct(self.abs_correct, self.abstention);
        let ans_r = pct(self.ans_non_abs, self.answerable);
        LongMemEvalArmReport {
            arm: arm.label().to_string(),
            total_items: self.answerable + self.abstention,
            answerable_items: self.answerable,
            abstention_items: self.abstention,
            recall_at_5_pct: pct(self.r5_hits, self.answerable),
            ans_in_top5_pct: pct(self.ans5_hits, self.answerable),
            knowledge_update_pct: pct(self.ku_hits, self.ku_total),
            temporal_reasoning_pct: pct(self.tr_hits, self.tr_total),
            abstention_pct: abs_r,
            balanced_abstention_pct: 0.5 * (abs_r + ans_r),
            thought_ir_raw_id_leaks: self.raw_id_leaks,
            elapsed_ms,
        }
    }
}

/// Evaluates all Part C LongMemEval arms in parallel while pre-tokenizing the distractor pool
/// and sharing per-item tokenization, DF, lexical IDF ratios, trigram indices, and base shortlist
/// features across arms (bit-for-bit identical scores to [`evaluate_longmemeval_full`]).
fn evaluate_longmemeval_all_arms(
    items: &[LmeItem],
    distractor_pool: &[(usize, f64, &Vec<LmeTurn>)],
    include_full: bool,
    live_mem: Option<&AssociativeMemory>,
    samples: &mut Vec<String>,
) -> (LongMemEvalArmReport, LongMemEvalArmReport, Option<LongMemEvalArmReport>) {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    const ABS_EV_FLOOR: f32 = 0.35;
    const ABS_BG_MARGIN: f32 = 0.11;
    const NUM_DIST: usize = 12;

    let n_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);

    // 1. Pre-tokenize distractor pool sessions ONCE in parallel (only first 6 turns are ever used).
    let pool_tokens: Vec<Vec<HashSet<String>>> = if distractor_pool.is_empty() {
        Vec::new()
    } else {
        let w = n_workers.min(distractor_pool.len()).max(1);
        let chunk_sz = distractor_pool.len().div_ceil(w);
        std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for chunk in distractor_pool.chunks(chunk_sz) {
                handles.push(sc.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(_, _, sess)| {
                            sess.iter()
                                .take(6)
                                .map(|turn| extract_tokens(&turn.content).into_iter().collect())
                                .collect::<Vec<HashSet<String>>>()
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut out = Vec::with_capacity(distractor_pool.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    out.extend(part);
                }
            }
            out
        })
    };

    // 2. Evaluate all items in parallel, returning exact per-item counts in deterministic order.
    type LmeItemAllArms = (LmeArmItemAcc, LmeArmItemAcc, LmeArmItemAcc, Option<String>);
    let per_item: Vec<LmeItemAllArms> =
        if items.is_empty() {
            Vec::new()
        } else {
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let w = n_workers.min(items.len()).max(1);
            let pool_toks_ref = &pool_tokens;
            let en_ref = &en;
            let chunks: Vec<Vec<(usize, LmeItemAllArms)>> =
                std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(w);
                    for _ in 0..w {
                        let next_ref = &next_idx;
                        handles.push(sc.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let eval_pos = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if eval_pos >= items.len() {
                                    break;
                                }
                                let item = &items[eval_pos];
                                let res = eval_lme_single_item_all_arms(
                                    eval_pos,
                                    item,
                                    distractor_pool,
                                    pool_toks_ref,
                                    include_full,
                                    live_mem,
                                    en_ref,
                                    ABS_EV_FLOOR,
                                    ABS_BG_MARGIN,
                                    NUM_DIST,
                                );
                                local.push((eval_pos, res));
                            }
                            local
                        }));
                    }
                    let mut all = Vec::with_capacity(w);
                    for h in handles {
                        if let Ok(c) = h.join() {
                            all.push(c);
                        }
                    }
                    all
                });
            let mut flat: Vec<_> = chunks.into_iter().flatten().collect();
            flat.sort_unstable_by_key(|(pos, _)| *pos);
            flat.into_iter().map(|(_, r)| r).collect()
        };

    let mut acc_lex = LmeArmItemAcc::default();
    let mut acc_s0 = LmeArmItemAcc::default();
    let mut acc_full = LmeArmItemAcc::default();
    for (al, as0, af, samp) in per_item {
        acc_lex.add(al);
        acc_s0.add(as0);
        acc_full.add(af);
        if let Some(s) = samp {
            samples.push(s);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let lex_rep = acc_lex.into_report(PartCArm::LexicalBm25, elapsed_ms);
    let s0_rep = acc_s0.into_report(PartCArm::Step0Multiview, elapsed_ms);
    let full_rep = include_full.then(|| acc_full.into_report(PartCArm::Pillar2Full, elapsed_ms));
    (lex_rep, s0_rep, full_rep)
}

#[allow(clippy::too_many_arguments)]
fn eval_lme_single_item_all_arms(
    eval_pos: usize,
    item: &LmeItem,
    distractor_pool: &[(usize, f64, &Vec<LmeTurn>)],
    pool_tokens: &[Vec<HashSet<String>>],
    include_full: bool,
    live_mem: Option<&AssociativeMemory>,
    en: &LanguageTag,
    abs_ev_floor: f32,
    abs_bg_margin: f32,
    num_dist: usize,
) -> (LmeArmItemAcc, LmeArmItemAcc, LmeArmItemAcc, Option<String>) {
    let is_abs = item.question_id.ends_with("_abs");
    let answer_str = json_val_to_str(&item.answer);
    let ans_tokens = extract_tokens(&answer_str);

    let mut own_tokens_storage: Vec<HashSet<String>> = Vec::new();
    let mut own_ts: Vec<f64> = Vec::new();
    let mut own_meta: Vec<(bool, &str, f64, bool)> = Vec::new();
    for (si, sess) in item.haystack_sessions.iter().enumerate() {
        let ts = item
            .haystack_dates
            .get(si)
            .map(|d| parse_lme_date_hours(d))
            .unwrap_or(si as f64);
        own_ts.push(ts);
        for turn in sess {
            own_tokens_storage.push(extract_tokens(&turn.content).into_iter().collect());
            own_meta.push((
                turn.role.eq_ignore_ascii_case("user"),
                turn.content.as_str(),
                ts,
                turn.has_answer.unwrap_or(false),
            ));
        }
    }

    struct TurnRef<'a> {
        is_user: bool,
        text: &'a str,
        ts_hours: f64,
        is_gt: bool,
        tokens: &'a HashSet<String>,
    }

    let mut turns: Vec<TurnRef<'_>> = Vec::with_capacity(own_meta.len() + num_dist * 6);
    for (meta, toks) in own_meta.into_iter().zip(own_tokens_storage.iter()) {
        turns.push(TurnRef {
            is_user: meta.0,
            text: meta.1,
            ts_hours: meta.2,
            is_gt: meta.3,
            tokens: toks,
        });
    }
    if !distractor_pool.is_empty() {
        let mut picked = 0usize;
        let mut probe = (eval_pos.wrapping_mul(131) + 17) % distractor_pool.len();
        let mut attempts = 0usize;
        while picked < num_dist && attempts < distractor_pool.len() {
            let (owner, ts, sess) = distractor_pool[probe];
            if owner != eval_pos {
                for (turn, toks) in sess.iter().take(6).zip(pool_tokens[probe].iter()) {
                    turns.push(TurnRef {
                        is_user: turn.role.eq_ignore_ascii_case("user"),
                        text: turn.content.as_str(),
                        ts_hours: ts,
                        is_gt: false,
                        tokens: toks,
                    });
                }
                picked += 1;
            }
            probe = (probe + 37) % distractor_pool.len();
            attempts += 1;
        }
    }
    if turns.is_empty() {
        return (
            LmeArmItemAcc::default(),
            LmeArmItemAcc::default(),
            LmeArmItemAcc::default(),
            None,
        );
    }

    let mut df: HashMap<&str, usize> = HashMap::new();
    for t in &turns {
        for tok in t.tokens {
            *df.entry(tok.as_str()).or_insert(0) += 1;
        }
    }
    let n_docs = turns.len() as f32;
    let q_tokens = extract_tokens(&item.question);
    let temp_pref = detect_temp_pref(&item.question);

    let mut q_idf_total = 0.0f32;
    for qt in &q_tokens {
        let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
        q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
    }
    let q_idf_denom = q_idf_total.max(1.0);

    let lex_ratios: Vec<f32> = turns
        .iter()
        .map(|t| lexical_idf_ratio(&q_tokens, t.tokens, &df, n_docs, q_idf_denom))
        .collect();

    let mut lex_idx: Vec<(usize, f32)> = lex_ratios.iter().copied().enumerate().collect();
    lex_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let lex_len = lex_idx.len().min(24);
    let shortlist_lex: Vec<(usize, f32)> = lex_idx[..lex_len].to_vec();

    // Shared trigram index for Step0Multiview & Pillar2Full (built once).
    let trigram_scores = if temp_pref == TempPref::None {
        let idx = ByteTrigramIndex::build(turns.iter().map(|t| t.text));
        Some(idx.scores(&item.question))
    } else {
        None
    };
    let mut shortlist_mv: Vec<(usize, f32)> = shortlist_lex.clone();
    if let Some(ref tri) = trigram_scores {
        let mut tri_idx: Vec<(usize, f32)> = tri.iter().copied().enumerate().collect();
        tri_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let in_short: HashSet<usize> = shortlist_mv.iter().map(|&(i, _)| i).collect();
        for (ti, sc) in tri_idx.into_iter().take(lex_len) {
            if sc > 0.0 && !in_short.contains(&ti) {
                shortlist_mv.push((ti, lex_ratios[ti]));
            }
        }
    }

    let min_ts = shortlist_mv[..lex_len]
        .iter()
        .map(|&(ti, _)| turns[ti].ts_hours)
        .fold(f64::INFINITY, f64::min);
    let max_ts = shortlist_mv[..lex_len]
        .iter()
        .map(|&(ti, _)| turns[ti].ts_hours)
        .fold(f64::NEG_INFINITY, f64::max);
    let ts_span = (max_ts - min_ts).max(1.0);

    let q_cids: HashSet<ConceptId> = live_mem
        .map(|m| {
            q_tokens
                .iter()
                .flat_map(|t| m.resolve_lexeme(en, t).into_iter().take(1).map(|(c, _)| c))
                .collect()
        })
        .unwrap_or_default();

    let q_vec = hash_tokens_vec(&q_tokens, DIM);

    // Precompute shared (ti, abstention_ev, base_rank_for_abs) for shortlist_mv.
    let mut mv_base: Vec<(usize, f32, f32)> = Vec::with_capacity(shortlist_mv.len());
    for &(ti, lex_ratio) in &shortlist_mv {
        let t_tok_vec: Vec<String> = turns[ti].tokens.iter().cloned().collect();
        let t_vec = hash_tokens_vec(&t_tok_vec, DIM);
        let dense_pos = cosine_sim(&q_vec, &t_vec).max(0.0);
        let concept_bonus = if !q_cids.is_empty() {
            if let Some(m) = live_mem {
                let hits = turns[ti]
                    .tokens
                    .iter()
                    .filter(|tok| {
                        m.resolve_lexeme(en, tok)
                            .first()
                            .is_some_and(|(c, _)| q_cids.contains(c))
                    })
                    .count();
                ((hits as f32) / (q_cids.len() as f32)).min(1.0) * 0.12
            } else {
                0.0
            }
        } else {
            0.0
        };
        let ts_norm = (((turns[ti].ts_hours - min_ts) / ts_span) as f32).clamp(0.0, 1.0);
        let temp_bias = match temp_pref {
            TempPref::Earliest => (1.0 - ts_norm) * 0.07,
            TempPref::Latest => ts_norm * 0.10,
            TempPref::None => ts_norm * 0.03,
        };
        let role_bias = if turns[ti].is_user { 0.03 } else { 0.0 };
        let abstention_ev = 0.58 * lex_ratio + 0.30 * dense_pos + concept_bonus;
        let base_rank_for_abs = abstention_ev + temp_bias + role_bias;
        mv_base.push((ti, abstention_ev, base_rank_for_abs));
    }

    let score_arm_outcome = |arm_top5: &[usize],
                             arm_base_ranked: &[(usize, f32, f32)],
                             arm_is_full_sample: bool|
     -> (LmeArmItemAcc, Option<String>) {
        let mut acc = LmeArmItemAcc::default();
        let mut base_sorted = arm_base_ranked[..lex_len].to_vec();
        base_sorted.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let top1_ev = base_sorted.first().map(|x| x.1).unwrap_or(0.0);
        let bg_contrast_fail = if base_sorted.len() >= 8 {
            let mut tail: Vec<f32> = base_sorted[5..].iter().map(|x| x.1).collect();
            tail.sort_by(|a, b| a.total_cmp(b));
            let med = tail[tail.len() / 2];
            (top1_ev - med) < abs_bg_margin
        } else {
            false
        };
        let pred_abs = top1_ev < abs_ev_floor || bg_contrast_fail;
        let ir = if pred_abs {
            make_thought_ir_abstain(
                "insufficient_grounded_evidence",
                (1.0 - top1_ev).clamp(0.0, 1.0),
                eval_pos as u64,
            )
        } else {
            let spans: Vec<String> = arm_top5
                .iter()
                .take(2)
                .map(|&ti| turns[ti].text.chars().take(60).collect::<String>())
                .collect();
            make_thought_ir_answer(
                ConceptId(1),
                "recalled_memory_evidence",
                spans,
                top1_ev.clamp(0.0, 1.0),
                eval_pos as u64,
            )
        };
        if has_raw_id_leak(&ir) {
            acc.raw_id_leaks += 1;
        }
        let samp = if arm_is_full_sample && eval_pos == 0 {
            Some(format!("PartC LME[0] ({}): {}", item.question_type, ir.to_sexpr()))
        } else {
            None
        };
        if is_abs {
            acc.abstention += 1;
            if pred_abs {
                acc.abs_correct += 1;
            }
            return (acc, samp);
        }
        acc.answerable += 1;
        if !pred_abs {
            acc.ans_non_abs += 1;
        }
        let hit_r5 = arm_top5.iter().any(|&ti| turns[ti].is_gt);
        let top5_lower = arm_top5
            .iter()
            .map(|&ti| turns[ti].text.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        let hit_ans5 = if ans_tokens.is_empty() {
            let needle = answer_str.trim().to_ascii_lowercase();
            !needle.is_empty() && top5_lower.contains(&needle)
        } else {
            let m = ans_tokens
                .iter()
                .filter(|t| top5_lower.contains(t.as_str()))
                .count();
            (m as f32) / (ans_tokens.len() as f32) >= 0.50
        };
        if hit_r5 {
            acc.r5_hits += 1;
        }
        if hit_ans5 {
            acc.ans5_hits += 1;
        }
        if item.question_type == "knowledge-update" {
            acc.ku_total += 1;
            let latest_own = own_ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let latest_gt = arm_top5
                .iter()
                .any(|&ti| turns[ti].is_gt && turns[ti].ts_hours >= latest_own - 1e-3);
            if latest_gt && hit_ans5 {
                acc.ku_hits += 1;
            }
        } else if item.question_type == "temporal-reasoning" {
            acc.tr_total += 1;
            if hit_r5 {
                acc.tr_hits += 1;
            }
        }
        (acc, samp)
    };

    // Arm 1: LexicalBm25
    let lex_ranked: Vec<(usize, f32, f32)> = shortlist_lex
        .iter()
        .map(|&(ti, lr)| (ti, lr, lr))
        .collect();
    let lex_top5: Vec<usize> = {
        let mut order: Vec<(usize, f32)> = shortlist_lex.clone();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        order.into_iter().take(5).map(|(ti, _)| ti).collect()
    };
    let (acc_lex, _) = score_arm_outcome(&lex_top5, &lex_ranked, false);

    // Arm 2: Step0Multiview
    let s0_top5: Vec<usize> = if let Some(ref tri) = trigram_scores {
        let v0: Vec<f32> = mv_base.iter().map(|r| r.2).collect();
        let v1: Vec<f32> = shortlist_mv.iter().map(|&(ti, _)| tri[ti]).collect();
        rrf_rank_weighted(&[v0, v1], &[1.0, 0.35])
            .into_iter()
            .take(5)
            .map(|p| shortlist_mv[p].0)
            .collect()
    } else {
        let mut order: Vec<(usize, f32)> = mv_base.iter().map(|&(ti, _, sc)| (ti, sc)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        order.into_iter().take(5).map(|(ti, _)| ti).collect()
    };
    let (acc_s0, _) = score_arm_outcome(&s0_top5, &mv_base, false);

    // Arm 3: Pillar2Full (optional)
    let (acc_full, samp_full) = if include_full {
        let tok_refs: Vec<&HashSet<String>> = turns.iter().map(|t| t.tokens).collect();
        let inv_index = build_token_inv_index_refs(&tok_refs, &df, 0.25);
        let spread_scores = hipporag_turn_spread_with_index_refs(&tok_refs, &inv_index, &q_tokens);

        let mut agm_supersede_boost = vec![0.0f32; shortlist_mv.len()];
        if temp_pref != TempPref::Earliest {
            let q_tok_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
            for p1 in 0..shortlist_mv.len() {
                let (t1, l1) = shortlist_mv[p1];
                if !turns[t1].is_user || l1 < 0.25 {
                    continue;
                }
                let ts1 = turns[t1].ts_hours;
                let s1 = turns[t1].tokens;
                for p2 in 0..shortlist_mv.len() {
                    if p1 == p2 {
                        continue;
                    }
                    let (t2, l2) = shortlist_mv[p2];
                    if !turns[t2].is_user || l2 < 0.25 {
                        continue;
                    }
                    let ts2 = turns[t2].ts_hours;
                    if ts2 <= ts1 + 0.5 {
                        continue;
                    }
                    let s2 = turns[t2].tokens;
                    let inter = s1.intersection(s2).count();
                    let union = s1.len() + s2.len() - inter;
                    let jaccard = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
                    let q_shared = s1
                        .intersection(s2)
                        .filter(|tok| q_tok_set.contains(tok.as_str()))
                        .count();
                    if jaccard >= 0.20 && q_shared >= 2 {
                        agm_supersede_boost[p2] = agm_supersede_boost[p2].max(0.09);
                    }
                }
            }
        }

        let rel_time_anchor: Option<(f64, f64)> = item.question_date.as_deref().and_then(|qd| {
            let qh = parse_lme_date_hours(qd);
            if qh <= 0.0 {
                return None;
            }
            let ql = item.question.to_ascii_lowercase();
            if ql.contains("yesterday") {
                Some((qh - 24.0, 24.0))
            } else if ql.contains("two weeks ago") || ql.contains("2 weeks ago") {
                Some((qh - 336.0, 120.0))
            } else if ql.contains("last week") || ql.contains("a week ago") {
                Some((qh - 168.0, 96.0))
            } else if ql.contains("last month") || ql.contains("a month ago") {
                Some((qh - 720.0, 240.0))
            } else {
                None
            }
        });

        let full_v0: Vec<f32> = shortlist_mv
            .iter()
            .enumerate()
            .map(|(pos, &(ti, _))| {
                let date_bonus = rel_time_anchor
                    .map(|(target_h, win_h)| {
                        let dist = (turns[ti].ts_hours - target_h).abs();
                        if dist <= win_h {
                            (0.04 * (1.0 - dist / win_h)) as f32
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);
                mv_base[pos].2 + agm_supersede_boost[pos] + date_bonus
            })
            .collect();

        let full_top5: Vec<usize> = if let Some(ref tri) = trigram_scores {
            let v1: Vec<f32> = shortlist_mv.iter().map(|&(ti, _)| tri[ti]).collect();
            let v2: Vec<f32> = shortlist_mv.iter().map(|&(ti, _)| spread_scores[ti]).collect();
            rrf_rank_weighted(&[full_v0, v1, v2], &[1.0, 0.35, 0.20])
                .into_iter()
                .take(5)
                .map(|p| shortlist_mv[p].0)
                .collect()
        } else {
            let v2: Vec<f32> = shortlist_mv.iter().map(|&(ti, _)| spread_scores[ti]).collect();
            rrf_rank_weighted(&[full_v0, v2], &[1.0, 0.20])
                .into_iter()
                .take(5)
                .map(|p| shortlist_mv[p].0)
                .collect()
        };
        score_arm_outcome(&full_top5, &mv_base, true)
    } else {
        (LmeArmItemAcc::default(), None)
    };

    (acc_lex, acc_s0, acc_full, samp_full)
}

#[allow(dead_code)]
fn evaluate_longmemeval_full(
    items: &[LmeItem],
    distractor_pool: &[(usize, f64, &Vec<LmeTurn>)],
    arm: PartCArm,
    live_mem: Option<&AssociativeMemory>,
    samples: &mut Vec<String>,
) -> LongMemEvalArmReport {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let mut answerable_count = 0usize;
    let mut abstention_count = 0usize;
    let mut r5_hits = 0usize;
    let mut ans5_hits = 0usize;
    let mut ku_total = 0usize;
    let mut ku_hits = 0usize;
    let mut tr_total = 0usize;
    let mut tr_hits = 0usize;
    let mut abs_correct = 0usize;
    let mut ans_non_abs = 0usize;
    let mut raw_id_leaks = 0usize;

    const ABS_EV_FLOOR: f32 = 0.35;
    const ABS_BG_MARGIN: f32 = 0.11;
    const NUM_DIST: usize = 12;

    for (eval_pos, item) in items.iter().enumerate() {
        let is_abs = item.question_id.ends_with("_abs");
        let answer_str = json_val_to_str(&item.answer);
        let ans_tokens = extract_tokens(&answer_str);

        struct Cand<'a> {
            is_user: bool,
            text: &'a str,
            ts_hours: f64,
            is_gt: bool,
            tokens: HashSet<String>,
        }
        let mut turns: Vec<Cand<'_>> = Vec::new();
        let mut own_ts: Vec<f64> = Vec::new();

        for (si, sess) in item.haystack_sessions.iter().enumerate() {
            let ts = item
                .haystack_dates
                .get(si)
                .map(|d| parse_lme_date_hours(d))
                .unwrap_or(si as f64);
            own_ts.push(ts);
            for turn in sess {
                let tokens: HashSet<String> = extract_tokens(&turn.content).into_iter().collect();
                turns.push(Cand {
                    is_user: turn.role.eq_ignore_ascii_case("user"),
                    text: &turn.content,
                    ts_hours: ts,
                    is_gt: turn.has_answer.unwrap_or(false),
                    tokens,
                });
            }
        }
        if !distractor_pool.is_empty() {
            let mut picked = 0usize;
            let mut probe = (eval_pos.wrapping_mul(131) + 17) % distractor_pool.len();
            let mut attempts = 0usize;
            while picked < NUM_DIST && attempts < distractor_pool.len() {
                let (owner, ts, sess) = distractor_pool[probe];
                if owner != eval_pos {
                    for turn in sess.iter().take(6) {
                        let tokens: HashSet<String> = extract_tokens(&turn.content).into_iter().collect();
                        turns.push(Cand {
                            is_user: turn.role.eq_ignore_ascii_case("user"),
                            text: &turn.content,
                            ts_hours: ts,
                            is_gt: false,
                            tokens,
                        });
                    }
                    picked += 1;
                }
                probe = (probe + 37) % distractor_pool.len();
                attempts += 1;
            }
        }
        if turns.is_empty() {
            continue;
        }

        let mut df: HashMap<&str, usize> = HashMap::new();
        for t in &turns {
            for tok in &t.tokens {
                *df.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
        let n_docs = turns.len() as f32;
        let q_tokens = extract_tokens(&item.question);
        let temp_pref = detect_temp_pref(&item.question);

        let mut q_idf_total = 0.0f32;
        for qt in &q_tokens {
            let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
            q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
        }
        let q_idf_denom = q_idf_total.max(1.0);

        let lex_ratios: Vec<f32> = turns
            .iter()
            .map(|t| lexical_idf_ratio(&q_tokens, &t.tokens, &df, n_docs, q_idf_denom))
            .collect();

        // Build top-24 shortlist
        let mut lex_idx: Vec<(usize, f32)> = lex_ratios.iter().copied().enumerate().collect();
        lex_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let lex_len = lex_idx.len().min(24);
        let mut shortlist: Vec<(usize, f32)> = lex_idx[..lex_len].to_vec();

        let trigram_scores = if arm != PartCArm::LexicalBm25 && temp_pref == TempPref::None {
            let idx = ByteTrigramIndex::build(turns.iter().map(|t| t.text));
            Some(idx.scores(&item.question))
        } else {
            None
        };
        if let Some(ref tri) = trigram_scores {
            let mut tri_idx: Vec<(usize, f32)> = tri.iter().copied().enumerate().collect();
            tri_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let in_short: HashSet<usize> = shortlist.iter().map(|&(i, _)| i).collect();
            for (ti, sc) in tri_idx.into_iter().take(lex_len) {
                if sc > 0.0 && !in_short.contains(&ti) {
                    shortlist.push((ti, lex_ratios[ti]));
                }
            }
        }

        // Normalize timestamps over base shortlist so abstention scale stays invariant.
        let min_ts = shortlist[..lex_len]
            .iter()
            .map(|&(ti, _)| turns[ti].ts_hours)
            .fold(f64::INFINITY, f64::min);
        let max_ts = shortlist[..lex_len]
            .iter()
            .map(|&(ti, _)| turns[ti].ts_hours)
            .fold(f64::NEG_INFINITY, f64::max);
        let ts_span = (max_ts - min_ts).max(1.0);

        // Optional read-only live AssociativeMemory concept overlap
        let q_cids: HashSet<ConceptId> = live_mem
            .map(|m| {
                q_tokens
                    .iter()
                    .flat_map(|t| m.resolve_lexeme(&en, t).into_iter().take(1).map(|(c, _)| c))
                    .collect()
            })
            .unwrap_or_default();

        // Optional HippoRAG 2-hop spread (Pillar2Full only)
        let spread_scores = if arm == PartCArm::Pillar2Full {
            let tok_sets: Vec<HashSet<String>> = turns.iter().map(|t| t.tokens.clone()).collect();
            let inv_index = build_token_inv_index(&tok_sets, &df, 0.25);
            Some(hipporag_turn_spread_with_index(&tok_sets, &inv_index, &q_tokens))
        } else {
            None
        };

        // Unsupervised non-destructive user-to-user AGM temporal supersession (Pillar2Full):
        // Compare pairs of shortlisted USER turns sharing content-token Jaccard overlap (>= 0.20)
        // and >= 2 query-matching tokens across distinct timestamps (t2 > t1 + 0.5h).
        // Applies ONLY a positive recency lift to the newer superseding turn (+0.09) with zero
        // negative penalty and zero trigram suppression so earlier TR/multi-session evidence
        // remains safely in Top-5.
        let mut agm_supersede_boost = vec![0.0f32; shortlist.len()];
        if arm == PartCArm::Pillar2Full && temp_pref != TempPref::Earliest {
            let q_tok_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
            for p1 in 0..shortlist.len() {
                let (t1, l1) = shortlist[p1];
                if !turns[t1].is_user || l1 < 0.25 {
                    continue;
                }
                let ts1 = turns[t1].ts_hours;
                let s1 = &turns[t1].tokens;
                for p2 in 0..shortlist.len() {
                    if p1 == p2 {
                        continue;
                    }
                    let (t2, l2) = shortlist[p2];
                    if !turns[t2].is_user || l2 < 0.25 {
                        continue;
                    }
                    let ts2 = turns[t2].ts_hours;
                    if ts2 <= ts1 + 0.5 {
                        continue;
                    }
                    let s2 = &turns[t2].tokens;
                    let inter = s1.intersection(s2).count();
                    let union = s1.len() + s2.len() - inter;
                    let jaccard = if union > 0 { inter as f32 / union as f32 } else { 0.0 };
                    let q_shared = s1
                        .intersection(s2)
                        .filter(|tok| q_tok_set.contains(tok.as_str()))
                        .count();
                    if jaccard >= 0.20 && q_shared >= 2 {
                        agm_supersede_boost[p2] = agm_supersede_boost[p2].max(0.09);
                    }
                }
            }
        }

        // Universal relative-time anchoring from question_date (<= 0.04 proximity bonus)
        let rel_time_anchor: Option<(f64, f64)> = if arm == PartCArm::Pillar2Full {
            item.question_date.as_deref().and_then(|qd| {
                let qh = parse_lme_date_hours(qd);
                if qh <= 0.0 {
                    return None;
                }
                let ql = item.question.to_ascii_lowercase();
                if ql.contains("yesterday") {
                    Some((qh - 24.0, 24.0))
                } else if ql.contains("two weeks ago") || ql.contains("2 weeks ago") {
                    Some((qh - 336.0, 120.0))
                } else if ql.contains("last week") || ql.contains("a week ago") {
                    Some((qh - 168.0, 96.0))
                } else if ql.contains("last month") || ql.contains("a month ago") {
                    Some((qh - 720.0, 240.0))
                } else {
                    None
                }
            })
        } else {
            None
        };

        // Dense-hash query vector for CPU-only cosine baseline
        let q_vec = hash_tokens_vec(&q_tokens, DIM);

        // (turn_idx, view0_score, pure_abstention_ev, base_rank_score_for_abs)
        let mut ranked: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(shortlist.len());
        for (pos, &(ti, lex_ratio)) in shortlist.iter().enumerate() {
            let t_vec = hash_tokens_vec(
                &turns[ti].tokens.iter().cloned().collect::<Vec<_>>(),
                DIM,
            );
            let dense_pos = cosine_sim(&q_vec, &t_vec).max(0.0);
            let concept_bonus = if !q_cids.is_empty() {
                if let Some(m) = live_mem {
                    let hits = turns[ti]
                        .tokens
                        .iter()
                        .filter(|tok| {
                            m.resolve_lexeme(&en, tok)
                                .first()
                                .is_some_and(|(c, _)| q_cids.contains(c))
                        })
                        .count();
                    ((hits as f32) / (q_cids.len() as f32)).min(1.0) * 0.12
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let ts_norm = (((turns[ti].ts_hours - min_ts) / ts_span) as f32).clamp(0.0, 1.0);
            let temp_bias = match temp_pref {
                TempPref::Earliest => (1.0 - ts_norm) * 0.07,
                TempPref::Latest => ts_norm * 0.10,
                TempPref::None => ts_norm * 0.03,
            };
            let role_bias = if turns[ti].is_user { 0.03 } else { 0.0 };
            let date_bonus = rel_time_anchor
                .map(|(target_h, win_h)| {
                    let dist = (turns[ti].ts_hours - target_h).abs();
                    if dist <= win_h {
                        (0.04 * (1.0 - dist / win_h)) as f32
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);

            // Strictly keep Step0Multiview base evidence intact (no weight cannibalization).
            let abstention_ev = match arm {
                PartCArm::LexicalBm25 => lex_ratio,
                PartCArm::Step0Multiview | PartCArm::Pillar2Full => {
                    0.58 * lex_ratio + 0.30 * dense_pos + concept_bonus
                }
            };
            let base_rank_for_abs = match arm {
                PartCArm::LexicalBm25 => lex_ratio,
                PartCArm::Step0Multiview | PartCArm::Pillar2Full => {
                    abstention_ev + temp_bias + role_bias
                }
            };
            let view0 = match arm {
                PartCArm::LexicalBm25 => lex_ratio,
                PartCArm::Step0Multiview => base_rank_for_abs,
                PartCArm::Pillar2Full => base_rank_for_abs + agm_supersede_boost[pos] + date_bonus,
            };
            ranked.push((ti, view0, abstention_ev, base_rank_for_abs));
        }

        let top5: Vec<usize> = match (trigram_scores.as_ref(), spread_scores.as_ref()) {
            (Some(tri), Some(sp)) => {
                let v0: Vec<f32> = ranked.iter().map(|r| r.1).collect();
                let v1: Vec<f32> = shortlist.iter().map(|&(ti, _)| tri[ti]).collect();
                let v2: Vec<f32> = shortlist.iter().map(|&(ti, _)| sp[ti]).collect();
                rrf_rank_weighted(&[v0, v1, v2], &[1.0, 0.35, 0.20])
                    .into_iter()
                    .take(5)
                    .map(|p| shortlist[p].0)
                    .collect()
            }
            (Some(tri), None) => {
                let v0: Vec<f32> = ranked.iter().map(|r| r.1).collect();
                let v1: Vec<f32> = shortlist.iter().map(|&(ti, _)| tri[ti]).collect();
                rrf_rank_weighted(&[v0, v1], &[1.0, 0.35])
                    .into_iter()
                    .take(5)
                    .map(|p| shortlist[p].0)
                    .collect()
            }
            (None, Some(sp)) => {
                let v0: Vec<f32> = ranked.iter().map(|r| r.1).collect();
                let v2: Vec<f32> = shortlist.iter().map(|&(ti, _)| sp[ti]).collect();
                rrf_rank_weighted(&[v0, v2], &[1.0, 0.20])
                    .into_iter()
                    .take(5)
                    .map(|p| shortlist[p].0)
                    .collect()
            }
            (None, None) => {
                let mut order: Vec<(usize, f32)> = ranked.iter().map(|&(ti, sc, _, _)| (ti, sc)).collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                order.into_iter().take(5).map(|(ti, _)| ti).collect()
            }
        };

        // Abstention calibrated strictly on base shortlist direct evidence (invariant to RRF/AGM/spread)
        let mut base_ranked = ranked[..lex_len].to_vec();
        base_ranked.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
        let top1_ev = base_ranked.first().map(|x| x.2).unwrap_or(0.0);
        let bg_contrast_fail = if base_ranked.len() >= 8 {
            let mut tail: Vec<f32> = base_ranked[5..].iter().map(|x| x.2).collect();
            tail.sort_by(|a, b| a.total_cmp(b));
            let med = tail[tail.len() / 2];
            (top1_ev - med) < ABS_BG_MARGIN
        } else {
            false
        };
        let pred_abs = top1_ev < ABS_EV_FLOOR || bg_contrast_fail;

        // Build raw ThoughtIR for EVERY query (zero raw ID leaks check)
        let ir = if pred_abs {
            make_thought_ir_abstain("insufficient_grounded_evidence", (1.0 - top1_ev).clamp(0.0, 1.0), eval_pos as u64)
        } else {
            let spans: Vec<String> = top5
                .iter()
                .take(2)
                .map(|&ti| turns[ti].text.chars().take(60).collect::<String>())
                .collect();
            make_thought_ir_answer(
                ConceptId(1),
                "recalled_memory_evidence",
                spans,
                top1_ev.clamp(0.0, 1.0),
                eval_pos as u64,
            )
        };
        if has_raw_id_leak(&ir) {
            raw_id_leaks += 1;
        }
        if arm == PartCArm::Pillar2Full && eval_pos == 0 {
            samples.push(format!("PartC LME[0] ({}): {}", item.question_type, ir.to_sexpr()));
        }

        if is_abs {
            abstention_count += 1;
            if pred_abs {
                abs_correct += 1;
            }
            continue;
        }
        answerable_count += 1;
        if !pred_abs {
            ans_non_abs += 1;
        }

        let hit_r5 = top5.iter().any(|&ti| turns[ti].is_gt);
        let top5_lower = top5
            .iter()
            .map(|&ti| turns[ti].text.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        let hit_ans5 = if ans_tokens.is_empty() {
            let needle = answer_str.trim().to_ascii_lowercase();
            !needle.is_empty() && top5_lower.contains(&needle)
        } else {
            let m = ans_tokens
                .iter()
                .filter(|t| top5_lower.contains(t.as_str()))
                .count();
            (m as f32) / (ans_tokens.len() as f32) >= 0.50
        };
        if hit_r5 {
            r5_hits += 1;
        }
        if hit_ans5 {
            ans5_hits += 1;
        }
        if item.question_type == "knowledge-update" {
            ku_total += 1;
            let latest_own = own_ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let latest_gt = top5
                .iter()
                .any(|&ti| turns[ti].is_gt && turns[ti].ts_hours >= latest_own - 1e-3);
            if latest_gt && hit_ans5 {
                ku_hits += 1;
            }
        } else if item.question_type == "temporal-reasoning" {
            tr_total += 1;
            if hit_r5 {
                tr_hits += 1;
            }
        }
    }

    let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
    let abs_r = pct(abs_correct, abstention_count);
    let ans_r = pct(ans_non_abs, answerable_count);

    LongMemEvalArmReport {
        arm: arm.label().to_string(),
        total_items: answerable_count + abstention_count,
        answerable_items: answerable_count,
        abstention_items: abstention_count,
        recall_at_5_pct: pct(r5_hits, answerable_count),
        ans_in_top5_pct: pct(ans5_hits, answerable_count),
        knowledge_update_pct: pct(ku_hits, ku_total),
        temporal_reasoning_pct: pct(tr_hits, tr_total),
        abstention_pct: abs_r,
        balanced_abstention_pct: 0.5 * (abs_r + ans_r),
        thought_ir_raw_id_leaks: raw_id_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[derive(Debug, Deserialize)]
struct LoCoMoTurnRaw {
    #[serde(default)]
    dia_id: String,
    #[serde(default)]
    speaker: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
struct LoCoMoQaRaw {
    #[serde(default)]
    question: String,
    #[serde(default)]
    evidence: serde_json::Value,
    #[serde(default)]
    category: u8,
}

#[derive(Debug, Deserialize)]
struct LoCoMoConvRaw {
    conversation: serde_json::Value,
    #[serde(default)]
    qa: Vec<LoCoMoQaRaw>,
}

fn parse_locomo_evidence(val: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = val.as_array() {
        for item in arr {
            if let Some(s) = item.as_str() {
                for part in s.split(';') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_string());
                    }
                }
            }
        }
    }
    out
}

fn evaluate_locomo_full(
    convs: &[LoCoMoConvRaw],
    arm: PartCArm,
    live_mem: Option<&AssociativeMemory>,
    samples: &mut Vec<String>,
) -> LoCoMoArmReport {
    let t0 = Instant::now();
    let en = LanguageTag::en();

    let mut total_items = 0usize;
    let mut non_adv = 0usize;
    let mut adv = 0usize;
    let mut r1_hits = 0usize;
    let mut r5_hits = 0usize;
    let mut r10_hits = 0usize;
    let mut full5_hits = 0usize;
    let mut cat_tot = [0usize; 6];
    let mut cat_r5 = [0usize; 6];
    let mut cat5_abstain = 0usize;
    let mut non_adv_non_abstain = 0usize;
    let mut raw_id_leaks = 0usize;

    for (ci, conv) in convs.iter().enumerate() {
        let Some(obj) = conv.conversation.as_object() else {
            continue;
        };
        let mut sessions: Vec<(usize, &Vec<serde_json::Value>)> = Vec::new();
        for (k, v) in obj {
            if let Some(rest) = k.strip_prefix("session_") {
                if !rest.contains('_') {
                    if let (Ok(idx), Some(arr)) = (rest.parse::<usize>(), v.as_array()) {
                        sessions.push((idx, arr));
                    }
                }
            }
        }
        sessions.sort_by_key(|&(idx, _)| idx);

        struct PTurn {
            dia_id: String,
            speaker_lower: String,
            text: String,
            tokens: HashSet<String>,
            vec: Vec<f32>,
        }
        let mut turns: Vec<PTurn> = Vec::new();
        for (sess_idx, arr) in sessions {
            let date_str = obj
                .get(&format!("session_{sess_idx}_date_time"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            for item in arr {
                let Ok(t) = serde_json::from_value::<LoCoMoTurnRaw>(item.clone()) else {
                    continue;
                };
                if t.dia_id.trim().is_empty() || t.text.trim().is_empty() {
                    continue;
                }
                let full_text = if date_str.is_empty() {
                    format!("{}: {}", t.speaker, t.text)
                } else {
                    format!("[{date_str}] {}: {}", t.speaker, t.text)
                };
                let toks = extract_tokens(&full_text);
                let vec = hash_tokens_vec(&toks, DIM);
                turns.push(PTurn {
                    dia_id: t.dia_id.trim().to_string(),
                    speaker_lower: t.speaker.to_ascii_lowercase(),
                    text: full_text,
                    tokens: toks.into_iter().collect(),
                    vec,
                });
            }
        }
        if turns.is_empty() {
            continue;
        }

        let mut df: HashMap<&str, usize> = HashMap::new();
        for t in &turns {
            for tok in &t.tokens {
                *df.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
        let n_docs = turns.len() as f32;
        let tok_sets: Vec<HashSet<String>> = if arm == PartCArm::Pillar2Full {
            turns.iter().map(|t| t.tokens.clone()).collect()
        } else {
            Vec::new()
        };
        let inv_index = (arm == PartCArm::Pillar2Full)
            .then(|| build_token_inv_index(&tok_sets, &df, 0.25));
        let trigrams = (arm != PartCArm::LexicalBm25)
            .then(|| ByteTrigramIndex::build(turns.iter().map(|t| t.text.as_str())));

        let turn_cids: Vec<HashSet<ConceptId>> = live_mem
            .map(|m| {
                turns
                    .iter()
                    .map(|t| {
                        t.tokens
                            .iter()
                            .filter_map(|tok| m.resolve_lexeme(&en, tok).first().map(|(c, _)| *c))
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();

        for q in &conv.qa {
            let ev = parse_locomo_evidence(&q.evidence);
            if q.question.trim().is_empty() || ev.is_empty() {
                continue;
            }
            let q_tokens = extract_tokens(&q.question);
            let q_lower = q.question.to_ascii_lowercase();
            let q_vec = hash_tokens_vec(&q_tokens, DIM);
            let mut q_idf_total = 0.0f32;
            for qt in &q_tokens {
                let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
                q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
            }
            let q_idf_denom = q_idf_total.max(1.0);

            let q_cids: HashSet<ConceptId> = live_mem
                .map(|m| {
                    q_tokens
                        .iter()
                        .filter_map(|tok| m.resolve_lexeme(&en, tok).first().map(|(c, _)| *c))
                        .collect()
                })
                .unwrap_or_default();

            let spread = inv_index
                .as_ref()
                .map(|idx| hipporag_turn_spread_with_index(&tok_sets, idx, &q_tokens));

            let mut hybrid = Vec::with_capacity(turns.len());
            let mut max_pure_ev = 0.0f32;
            for (ti, t) in turns.iter().enumerate() {
                let lex = lexical_idf_ratio(&q_tokens, &t.tokens, &df, n_docs, q_idf_denom);
                let dense_pos = cosine_sim(&q_vec, &t.vec).max(0.0);
                let concept_bonus = if !q_cids.is_empty() && ti < turn_cids.len() {
                    let h = q_cids.iter().filter(|c| turn_cids[ti].contains(c)).count();
                    ((h as f32) / (q_cids.len() as f32)).min(1.0) * 0.12
                } else {
                    0.0
                };
                let speaker_bonus = if arm == PartCArm::Pillar2Full
                    && !t.speaker_lower.is_empty()
                    && q_lower.contains(&t.speaker_lower)
                {
                    0.06
                } else {
                    0.0
                };
                let spread_bonus = spread.as_ref().map(|s| s[ti] * 0.20).unwrap_or(0.0);

                let sc = match arm {
                    PartCArm::LexicalBm25 => lex,
                    PartCArm::Step0Multiview => 0.65 * lex + 0.35 * dense_pos + concept_bonus,
                    PartCArm::Pillar2Full => {
                        0.56 * lex + 0.24 * dense_pos + concept_bonus + spread_bonus + speaker_bonus
                    }
                };
                let pure = 0.65 * lex + 0.35 * dense_pos;
                if pure > max_pure_ev {
                    max_pure_ev = pure;
                }
                hybrid.push(sc);
            }

            let ranked = if let Some(ref idx) = trigrams {
                let tri = idx.scores(&q.question);
                rrf_rank_weighted(&[hybrid, tri], &RRF_WEIGHTS_2VIEW)
            } else {
                let mut order: Vec<(usize, f32)> = hybrid.into_iter().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                order.into_iter().map(|(i, _)| i).collect()
            };

            let pred_abstain = max_pure_ev < 0.34;
            let ir = if pred_abstain {
                make_thought_ir_abstain("low_evidence_adversarial_guard", 1.0 - max_pure_ev, total_items as u64)
            } else {
                let spans: Vec<String> = ranked
                    .iter()
                    .take(2)
                    .map(|&ti| turns[ti].dia_id.clone())
                    .collect();
                make_thought_ir_answer(
                    ConceptId(2),
                    "locomo_evidence_turn",
                    spans,
                    max_pure_ev.clamp(0.0, 1.0),
                    total_items as u64,
                )
            };
            if has_raw_id_leak(&ir) {
                raw_id_leaks += 1;
            }
            if arm == PartCArm::Pillar2Full && ci == 0 && total_items == 0 {
                samples.push(format!("PartC LoCoMo[0] (cat={}): {}", q.category, ir.to_sexpr()));
            }

            let top_ids = |k: usize| -> HashSet<&str> {
                ranked.iter().take(k).map(|&ti| turns[ti].dia_id.as_str()).collect()
            };
            let (t1, t5, t10) = (top_ids(1), top_ids(5), top_ids(10));
            let hit1 = ev.iter().any(|e| t1.contains(e.as_str()));
            let hit5 = ev.iter().any(|e| t5.contains(e.as_str()));
            let hit10 = ev.iter().any(|e| t10.contains(e.as_str()));
            let full5 = ev.iter().all(|e| t5.contains(e.as_str()));

            total_items += 1;
            let cat = (q.category as usize).min(5);
            cat_tot[cat] += 1;
            if hit5 {
                cat_r5[cat] += 1;
            }
            if q.category == 5 {
                adv += 1;
                if pred_abstain {
                    cat5_abstain += 1;
                }
            } else {
                non_adv += 1;
                if !pred_abstain {
                    non_adv_non_abstain += 1;
                }
                if hit1 { r1_hits += 1; }
                if hit5 { r5_hits += 1; }
                if hit10 { r10_hits += 1; }
                if full5 { full5_hits += 1; }
            }
        }
    }

    let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
    LoCoMoArmReport {
        arm: arm.label().to_string(),
        conversations: convs.len(),
        total_items,
        non_adv_items: non_adv,
        adv_items: adv,
        recall_at_1_pct: pct(r1_hits, non_adv),
        recall_at_5_pct: pct(r5_hits, non_adv),
        recall_at_10_pct: pct(r10_hits, non_adv),
        full_recall_at_5_pct: pct(full5_hits, non_adv),
        cat1_single_hop_r5_pct: pct(cat_r5[1], cat_tot[1]),
        cat2_temporal_r5_pct: pct(cat_r5[2], cat_tot[2]),
        cat3_open_domain_r5_pct: pct(cat_r5[3], cat_tot[3]),
        cat4_multi_hop_r5_pct: pct(cat_r5[4], cat_tot[4]),
        cat5_adv_abstain_pct: pct(cat5_abstain, adv),
        cat5_bal_abstain_pct: 0.5 * (pct(cat5_abstain, adv) + pct(non_adv_non_abstain, non_adv)),
        thought_ir_raw_id_leaks: raw_id_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

fn sha256_file_hex(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let h = stable_hash(&bytes);
    Some(format!("{h:016x}_{}", bytes.len()))
}

// =============================================================================
// Top-Level Entrypoint
// =============================================================================

pub fn run_pillar2_bench(cfg: &Pillar2BenchConfig) -> Result<Pillar2BenchReport, WorkspaceError> {
    let total_t0 = Instant::now();
    let mut samples = Vec::new();

    // Optional read-only live session for Part C concept grounding
    let (live_mem, pre_hash, live_path) = if let Some(ref sdir) = cfg.session_dir {
        let p = sdir.join("memory.cbor");
        let h = sha256_file_hex(&p);
        let m = AssociativeMemory::load_cbor(&p)
            .map_err(|e| WorkspaceError::Store(format!("load session {}: {e}", p.display())))?;
        (Some(m), h, Some(p))
    } else {
        (None, None, None)
    };

    let mut hygiene = Pillar2HygieneReport {
        peak_rss_mib: 0.0,
        raw_id_leaks_total: 0,
        tom_uninformed_nodes: 0,
        tom_informed_nodes: 0,
        tom_compression_pct: 0.0,
        tom_diff: false,
        noise_skills_minted: 0,
        noise_traces_tested: 0,
        cbor_v4_day30_ok: false,
        cbor_v4_episodes_ok: false,
        cbor_v4_revision_ok: false,
        live_session_used: live_mem.is_some(),
        live_session_concepts: live_mem.as_ref().map_or(0, |m| m.concept_count()),
        live_session_read_only_ok: true,
    };

    // Part A
    let part_a_naive = run_part_a_arm(PartAMode::NaiveAppendNoAgm, cfg.seed, &mut samples)?;
    hygiene.raw_id_leaks_total += part_a_naive.thought_ir_raw_id_leaks;
    let (part_a_no_sleep, part_a_full) = if cfg.step0_only {
        (None, None)
    } else {
        let ns = run_part_a_arm(PartAMode::NoSleepAgmOnly, cfg.seed, &mut samples)?;
        let fl = run_part_a_arm(PartAMode::ContinualFull, cfg.seed, &mut samples)?;
        hygiene.raw_id_leaks_total += ns.thought_ir_raw_id_leaks + fl.thought_ir_raw_id_leaks;
        (Some(ns), Some(fl))
    };

    // Part B
    let part_b_day1 = run_part_b_arm(PartBMode::Day1Fresh, cfg.seed, &mut hygiene, &mut samples)?;
    let (part_b_day30_no_sleep, part_b_day30_full) = if cfg.step0_only {
        (None, None)
    } else {
        let ns = run_part_b_arm(PartBMode::Day30NoSleep, cfg.seed, &mut hygiene, &mut samples)?;
        let fl = run_part_b_arm(PartBMode::Day30Accumulated, cfg.seed, &mut hygiene, &mut samples)?;
        (Some(ns), Some(fl))
    };

    // Part C: LongMemEval (full n=500)
    let lme_path = cfg.bench_dir.join("longmemeval").join("longmemeval_oracle.json");
    let (lme_lexical, lme_step0_multiview, lme_full) = if let Ok(raw) = fs::read_to_string(&lme_path) {
        let items: Vec<LmeItem> = serde_json::from_str(&raw)
            .map_err(|e| WorkspaceError::Store(format!("parse {}: {e}", lme_path.display())))?;
        let mut pool: Vec<(usize, f64, &Vec<LmeTurn>)> = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            for (si, sess) in it.haystack_sessions.iter().enumerate() {
                if !sess.is_empty() {
                    let ts = it.haystack_dates.get(si).map(|d| parse_lme_date_hours(d)).unwrap_or(0.0);
                    pool.push((idx, ts, sess));
                }
            }
        }
        let (lex, s0, full) =
            evaluate_longmemeval_all_arms(&items, &pool, !cfg.step0_only, live_mem.as_ref(), &mut samples);
        hygiene.raw_id_leaks_total += lex.thought_ir_raw_id_leaks + s0.thought_ir_raw_id_leaks;
        if let Some(ref f) = full {
            hygiene.raw_id_leaks_total += f.thought_ir_raw_id_leaks;
        }
        (Some(lex), Some(s0), full)
    } else {
        (None, None, None)
    };

    // Part C: LoCoMo (full n=1,982)
    let loc_path = cfg.bench_dir.join("locomo").join("locomo10.json");
    let (locomo_lexical, locomo_step0_multiview, locomo_full) = if let Ok(raw) = fs::read_to_string(&loc_path) {
        let convs: Vec<LoCoMoConvRaw> = serde_json::from_str(&raw)
            .map_err(|e| WorkspaceError::Store(format!("parse {}: {e}", loc_path.display())))?;
        let lex = evaluate_locomo_full(&convs, PartCArm::LexicalBm25, live_mem.as_ref(), &mut samples);
        let s0 = evaluate_locomo_full(&convs, PartCArm::Step0Multiview, live_mem.as_ref(), &mut samples);
        hygiene.raw_id_leaks_total += lex.thought_ir_raw_id_leaks + s0.thought_ir_raw_id_leaks;
        let full = if cfg.step0_only {
            None
        } else {
            let f = evaluate_locomo_full(&convs, PartCArm::Pillar2Full, live_mem.as_ref(), &mut samples);
            hygiene.raw_id_leaks_total += f.thought_ir_raw_id_leaks;
            Some(f)
        };
        (Some(lex), Some(s0), full)
    } else {
        (None, None, None)
    };

    if let (Some(p), Some(pre)) = (live_path.as_ref(), pre_hash.as_ref()) {
        let post = sha256_file_hex(p);
        hygiene.live_session_read_only_ok = post.as_deref() == Some(pre.as_str());
    }
    hygiene.peak_rss_mib = read_rss_mib();

    Ok(Pillar2BenchReport {
        suite: M132_SUITE_VERSION.to_string(),
        seed: cfg.seed,
        total_elapsed_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
        part_a_naive,
        part_a_no_sleep,
        part_a_full,
        part_b_day1,
        part_b_day30_no_sleep,
        part_b_day30_full,
        lme_lexical,
        lme_step0_multiview,
        lme_full,
        locomo_lexical,
        locomo_step0_multiview,
        locomo_full,
        hygiene,
        sample_outputs: samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m132_2_part_a_10240_epoch_contradictory_stream_holds_all_invariants() {
        let mut samples = Vec::new();
        let rep = run_part_a_arm(PartAMode::ContinualFull, 132, &mut samples).expect("part A");
        assert!(rep.epochs >= 10_000);
        assert!(rep.direct_edit_pct >= 98.0, "direct_edit={}", rep.direct_edit_pct);
        assert_eq!(rep.stale_retained_count, 0);
        assert!(rep.ripple_retraction_pct >= 95.0);
        assert!(rep.ripple_new_derivation_pct >= 95.0);
        assert_eq!(rep.dict_protection_pct, 100.0);
        assert_eq!(rep.human_protection_pct, 100.0);
        assert!(rep.bwt_pct >= 0.0);
        assert!(rep.evicted_episode_recall_pct >= 90.0);
        assert_eq!(rep.quarantine_leaks, 0);
        assert_eq!(rep.provenance_m67_leaks, 0);
        assert_eq!(rep.spurious_noise_promoted, 0);
        assert_eq!(rep.thought_ir_raw_id_leaks, 0);
    }

    #[test]
    fn m132_3_part_b_day30_beats_day1_with_organic_stitch_and_cbor_v4_parity() {
        let mut hygiene = Pillar2HygieneReport {
            peak_rss_mib: 0.0,
            raw_id_leaks_total: 0,
            tom_uninformed_nodes: 0,
            tom_informed_nodes: 0,
            tom_compression_pct: 0.0,
            tom_diff: false,
            noise_skills_minted: 0,
            noise_traces_tested: 0,
            cbor_v4_day30_ok: false,
            cbor_v4_episodes_ok: false,
            cbor_v4_revision_ok: false,
            live_session_used: false,
            live_session_concepts: 0,
            live_session_read_only_ok: true,
        };
        let mut samples = Vec::new();
        let d1 = run_part_b_arm(PartBMode::Day1Fresh, 132, &mut hygiene, &mut samples).expect("day1");
        let d30 = run_part_b_arm(PartBMode::Day30Accumulated, 132, &mut hygiene, &mut samples).expect("day30");
        assert!(d30.day31_overall_pct > d1.day31_overall_pct);
        assert!(d30.invented_programs >= 2);
        assert!(d30.max_abstraction_level >= 1);
        assert_eq!(d30.noise_skills_minted, 0);
        assert!(d30.cbor_v4_reload_parity);
        assert!(d30.bwt_mean_pct >= 0.0);
        assert_eq!(hygiene.raw_id_leaks_total, 0);
    }

    #[test]
    fn m132_4_part_c_temporal_supersession_and_hipporag_spread_zero_leaks() {
        let lme_items = vec![
            LmeItem {
                question_id: "syn_ku_1".to_string(),
                question_type: "knowledge-update".to_string(),
                question: "Where is my favorite coffee shop located currently?".to_string(),
                answer: serde_json::json!("Oak Street"),
                question_date: Some("2024/05/15 (Wed) 10:00".to_string()),
                haystack_dates: vec![
                    "2024/01/10 (Wed) 10:00".to_string(),
                    "2024/05/12 (Sun) 10:00".to_string(),
                ],
                haystack_sessions: vec![
                    vec![LmeTurn {
                        role: "user".to_string(),
                        content: "My favorite coffee shop is located on Elm Street.".to_string(),
                        has_answer: Some(false),
                    }],
                    vec![LmeTurn {
                        role: "user".to_string(),
                        content: "My favorite coffee shop moved and is now located on Oak Street.".to_string(),
                        has_answer: Some(true),
                    }],
                ],
            },
            LmeItem {
                question_id: "syn_abs_1_abs".to_string(),
                question_type: "single-session-user".to_string(),
                question: "What helicopter brand did I pilot in Antarctica?".to_string(),
                answer: serde_json::json!(0),
                question_date: Some("2024/02/05 (Mon) 10:00".to_string()),
                haystack_dates: vec!["2024/02/01 (Thu) 10:00".to_string()],
                haystack_sessions: vec![vec![LmeTurn {
                    role: "user".to_string(),
                    content: "I baked sourdough bread on Sunday morning.".to_string(),
                    has_answer: Some(false),
                }]],
            },
        ];
        let pool = Vec::new();
        let mut samples = Vec::new();
        let rep = evaluate_longmemeval_full(&lme_items, &pool, PartCArm::Pillar2Full, None, &mut samples);
        assert_eq!(rep.recall_at_5_pct, 100.0);
        assert_eq!(rep.knowledge_update_pct, 100.0);
        assert_eq!(rep.abstention_pct, 100.0);
        assert_eq!(rep.thought_ir_raw_id_leaks, 0);
    }
}
