//! `M132b` — Hardened Pillar 2 Evaluation Suite (`m132b-pillar2-hardened-v1`).
//!
//! Addresses all 6 audit limitations documented in `M132` (`D-141`):
//! 1. **Part A (`10,240`-epoch real NL `CognitiveEngine` stream):**
//!    - Routes wave-0 multi-sighting ingestions, 120 wave supersessions, 160 identical noisy
//!      `Corpus` negation attacks across ALL 3 arms, colliding distractor episodes (non-empty
//!      `active_concepts` + blended colliding vectors), 400 quarantined noise tokens, and 200 real
//!      `SensoryFrame::with_imagination(true)` ticks through `CognitiveEngine::step_with_source`.
//!    - Verifies real NL Q&A + `ThoughtIR` outputs (no dummy wrappers, 0 raw ID leaks).
//! 2. **Part B (`Day-30 vs. Day-1` with novel pipelines & shared-weight interference):**
//!    - Strictly disjoint Day-31 composed op pipelines (`day31_pipeline_overlap_count == 0`).
//!    - Shared hub concepts (`hub_0..hub_7`), distractor skill churn, colliding episodic ring
//!      (`ring_cap = 128`), and a shared-weight online `SharedSkillRecognizer` (`R-313` vs `R-312`
//!      interleaved real-trace sleep replay, `R-075` >= 50% real floor).
//! 3. **Part C (Memory-native external splits + graded real `ThoughtIR` + `Qwen3-4B + RAG`):**
//!    - Ingests **`LongMemEval-Oracle (n=500)`**, **`LongMemEval-S (n=500)`**, and
//!      **`LoCoMo (n=1,982)`** turn-by-turn directly into `AssociativeMemory` (`EpisodicChapter` +
//!      `ColdEpisodeArchive` + `supersede_relation_with_source` + `spread_associative_concepts` +
//!      `search_episodes_hierarchical_weighted`).
//!    - Bi-temporal validity closure (`R-314`), multi-feature selective abstention (`R-315`,
//!      threshold-free `AUROC` + balanced abstention accuracy), and real structured `ThoughtIR`
//!      answer extraction graded end-to-end (no dummy labels).
//!    - Optional same-hardware local `Qwen3-4B-Instruct-2507-GGUF + Naive RAG` control (`R-316`)
//!      reusing `call_local_openai_broca` on deterministic stratified subsets with exact matched
//!      `neuroaxis` subset scoring.
//!
//! Zero `.bpk` writes, zero LLM calls inside the brain, zero eval-split hardcoding (Invariant 7).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use burn::tensor::Device;
use serde::{Deserialize, Serialize};

use neuroaxis_core::concept_program::{
    AbstractionStatus, ConceptExpr, ConceptProgram, ConceptProgramLibrary, ConceptValue,
    EvalBudget, EvalFailure, ProgramExecutionSample, ProgramHost, ProgramTrace, StitchConfig,
    evaluate_expr,
};
use neuroaxis_core::thought_ir::{
    AffectToneHint, ConceptUnfoldDefinition, ConceptUnfoldResolver, DEFAULT_UNFOLD_MAX_DEPTH,
    THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    unfold_concept_for_listener, unfold_concept_program_for_listener,
};
use neuroaxis_core::{
    CognitiveAction, ConceptId, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, SensoryFrame, SensoryInput, stable_hash,
};
use neuroaxis_memory::{AssociativeMemory, ColdEpisodeArchive, RelationSource, SleepConfig};

use crate::WorkspaceError;
use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceConfig, WorkspaceModel};
use crate::temporal_span_qa::{
    CalendarDate, GroundedEvidenceTurn, extract_sharp_thought_ir_answer, extract_stemmed_tokens,
    parse_calendar_date, stem_en_lite,
};
use crate::text_multiview::{ByteTrigramIndex, rrf_rank_weighted};
use crate::thought_realizer::{LocalBrocaEndpoint, call_local_openai_broca, strip_think_tags};

pub const M132B_SUITE_VERSION: &str = "m132b-pillar2-hardened-v1";
const PART_A_DEFAULT_EPOCHS: u64 = 10_240;
const PART_A_SLEEP_EVERY: u64 = 320;
const PART_A_RING_CAP: usize = 512;
const PART_A_DIM: usize = 64;

const PART_B_DAYS: usize = 30;
const PART_B_RING_CAP: usize = 128;
const PART_B_PROC_MAX_NODES: usize = 200;
const PART_B_WAKE_MAX_NODES: usize = 260;
const PART_B_DIM: usize = 64;

const PART_C_DIM: usize = 64;
const PART_C_HOT_RING_CAP: usize = 64;

const OP_DOUBLE: ConceptId = ConceptId(1);
const OP_INC: ConceptId = ConceptId(2);
const OP_NEG: ConceptId = ConceptId(3);
const OP_REVERSE: ConceptId = ConceptId(4);
const OP_KEEP_POS: ConceptId = ConceptId(5);
const OP_SORT_ASC: ConceptId = ConceptId(6);
const OP_DEDUP: ConceptId = ConceptId(7);
const OP_SUM: ConceptId = ConceptId(8);
const OP_FIRST: ConceptId = ConceptId(9);
const OP_LAST: ConceptId = ConceptId(10);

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

fn op_label(op: ConceptId) -> &'static str {
    match op {
        OP_DOUBLE => "double_all",
        OP_INC => "inc_all",
        OP_NEG => "neg_all",
        OP_REVERSE => "reverse_list",
        OP_KEEP_POS => "keep_positive",
        OP_SORT_ASC => "sort_ascending",
        OP_DEDUP => "dedup_list",
        OP_SUM => "sum_list",
        OP_FIRST => "first_item",
        OP_LAST => "last_item",
        _ => "unknown_list_op",
    }
}

type AnchorQuery = (Vec<f32>, Vec<(ConceptId, f32)>, u64, ConceptId);

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn read_rss_mib() -> f64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-8 || !norm.is_finite() {
        vec![0.0; v.len()]
    } else {
        v.iter().map(|x| x / norm).collect()
    }
}

fn det_unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        let r = splitmix64(&mut s);
        let u = ((r >> 40) as f32) / ((1u32 << 24) as f32);
        v.push(u * 2.0 - 1.0);
    }
    l2_normalize(&v)
}

fn hash_tokens_iter<'a>(tokens: impl IntoIterator<Item = &'a str>, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    for tok in tokens {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for b in tok.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        let idx1 = (h as usize) % dim;
        let idx2 = ((h >> 17) as usize) % dim;
        let s1 = if (h & 1) == 0 { 1.0 } else { -1.0 };
        let s2 = if ((h >> 1) & 1) == 0 { 0.7 } else { -0.7 };
        v[idx1] += s1;
        v[idx2] += s2;
    }
    l2_normalize(&v)
}

fn hash_tokens_vec(tokens: &[String], dim: usize) -> Vec<f32> {
    hash_tokens_iter(tokens.iter().map(String::as_str), dim)
}

fn hash_weighted_tokens_vec(tokens: &[(String, f32)], dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    for (tok, w) in tokens {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for b in tok.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        let idx1 = (h as usize) % dim;
        let idx2 = ((h >> 17) as usize) % dim;
        let s1 = if (h & 1) == 0 { 1.0 } else { -1.0 };
        let s2 = if ((h >> 1) & 1) == 0 { 0.7 } else { -0.7 };
        v[idx1] += s1 * w;
        v[idx2] += s2 * w;
    }
    l2_normalize(&v)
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
    let d = (na * nb).sqrt();
    if d <= 1e-8 { 0.0 } else { dot / d }
}

/// Generates strictly alphabetic pronounceable names (zero digits/underscores) so
/// `is_noise_like_surface` never misclassifies legitimate entities routed through NL.
fn alpha_token(prefix: &str, idx: usize) -> String {
    const CONS: &[u8] = b"bcdfghjklmnprstv";
    const VOWS: &[u8] = b"aeiou";
    let mut out = String::from(prefix);
    let mut n = idx;
    for _ in 0..3 {
        let c = CONS[n % CONS.len()] as char;
        n /= CONS.len();
        let v = VOWS[n % VOWS.len()] as char;
        n /= VOWS.len();
        out.push(c);
        out.push(v);
    }
    out
}

fn relation_neg_phrase(rel: SemanticRelationKind) -> &'static str {
    match rel {
        SemanticRelationKind::Hypernym => "is not a",
        SemanticRelationKind::PartOf => "is not part of",
        SemanticRelationKind::LocatedIn => "is not located in",
        SemanticRelationKind::Causes => "does not cause",
        _ => "is not",
    }
}

fn has_raw_id_leak(ir: &ThoughtIR) -> bool {
    ir.has_raw_unnamed_id_leak() || ir.to_sexpr().contains("unnamed concept")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, WorkspaceError> {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "neuroaxis_m132b_{tag}_{}_{ts}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)
            .map_err(|e| WorkspaceError::Store(format!("mkdir {}: {e}", dir.display())))?;
        Ok(Self(dir))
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

fn file_hash_hex(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let h = stable_hash(&bytes);
    Some(format!("{h:016x}_{}", bytes.len()))
}

// ---------------------------------------------------------------------------
// Public Config & Report Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LmeSplitMode {
    Oracle,
    S,
    Both,
}

#[derive(Debug, Clone)]
pub struct Pillar2bBenchConfig {
    pub step0_only: bool,
    pub seed: u64,
    pub part_a_epochs: u64,
    pub lme_split: LmeSplitMode,
    pub show_samples: bool,
    pub bench_dir: PathBuf,
    pub session_dir: Option<PathBuf>,
    pub llm_url: Option<String>,
    pub llm_model: Option<String>,
    pub llm_model_mib: f64,
    pub llm_max_lme: usize,
    pub llm_max_locomo: usize,
}

impl Default for Pillar2bBenchConfig {
    fn default() -> Self {
        Self {
            step0_only: false,
            seed: 132,
            part_a_epochs: PART_A_DEFAULT_EPOCHS,
            lme_split: LmeSplitMode::Both,
            show_samples: false,
            bench_dir: PathBuf::from("data/eval"),
            session_dir: None,
            llm_url: None,
            llm_model: None,
            llm_model_mib: 2386.0,
            llm_max_lme: 150,
            llm_max_locomo: 150,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Part2bAArmReport {
    pub arm: String,
    pub epochs: u64,
    pub engine_steps_executed: u64,
    pub sleep_cycles: u64,
    pub corpus_attacks_issued: usize,
    pub direct_edit_pct: f32,
    pub stale_retained_count: usize,
    pub nl_qa_thought_ir_acc_pct: f32,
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
pub struct Part2bBArmReport {
    pub arm: String,
    pub day31_pipeline_overlap_count: usize,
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
    pub bwt_recognition_pct: f32,
    pub bwt_mean_pct: f32,
    pub recognition_early_acc_pct: f32,
    pub recognition_final_acc_pct: f32,
    pub invented_programs: usize,
    pub max_abstraction_level: u8,
    pub noise_skills_minted: usize,
    pub quarantine_leaks: usize,
    pub m67_leaks: usize,
    pub cbor_v4_reload_parity: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lme2bArmReport {
    pub split: String,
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
    pub abstention_auroc: f32,
    pub thought_ir_ans_f1_pct: f32,
    pub thought_ir_ans_match_pct: f32,
    pub chapters_total: usize,
    pub evicted_total: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoCoMo2bArmReport {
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
    pub cat5_abstain_auroc: f32,
    pub thought_ir_ans_f1_pct: f32,
    pub thought_ir_ans_match_pct: f32,
    pub chapters_total: usize,
    pub evicted_total: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmRagSubsetMetrics {
    pub system: String,
    pub dataset: String,
    pub n_items: usize,
    pub answerable: usize,
    pub abstention: usize,
    pub ans_f1_pct: f32,
    pub ans_match_pct: f32,
    pub ku_pct: f32,
    pub abs_recall_pct: f32,
    pub bal_abstain_pct: f32,
    pub elapsed_ms: f64,
    pub mean_ms_per_item: f64,
    pub model_or_rss_mib: f64,
    pub parse_errors: usize,
    pub http_errors: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar2bLlmControlReport {
    pub model_id: String,
    pub endpoint: String,
    pub model_size_mib: f64,
    pub lme_s_neuroaxis_matched: Option<LlmRagSubsetMetrics>,
    pub lme_s_llm_rag: Option<LlmRagSubsetMetrics>,
    pub locomo_neuroaxis_matched: Option<LlmRagSubsetMetrics>,
    pub locomo_llm_rag: Option<LlmRagSubsetMetrics>,
    pub samples: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Pillar2bHygieneReport {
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
    pub live_session_sha256_before: Option<String>,
    pub live_session_sha256_after: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar2bBenchReport {
    pub suite: String,
    pub seed: u64,
    pub total_elapsed_ms: f64,
    pub part_a_naive: Part2bAArmReport,
    pub part_a_no_sleep: Option<Part2bAArmReport>,
    pub part_a_full: Option<Part2bAArmReport>,
    pub part_b_day1: Part2bBArmReport,
    pub part_b_day30_no_sleep: Option<Part2bBArmReport>,
    pub part_b_day30_full: Option<Part2bBArmReport>,
    pub lme_oracle_lex: Option<Lme2bArmReport>,
    pub lme_oracle_step0: Option<Lme2bArmReport>,
    pub lme_oracle_full: Option<Lme2bArmReport>,
    pub lme_s_lex: Option<Lme2bArmReport>,
    pub lme_s_step0: Option<Lme2bArmReport>,
    pub lme_s_full: Option<Lme2bArmReport>,
    pub locomo_lex: Option<LoCoMo2bArmReport>,
    pub locomo_step0: Option<LoCoMo2bArmReport>,
    pub locomo_full: Option<LoCoMo2bArmReport>,
    pub llm_control: Option<Pillar2bLlmControlReport>,
    pub hygiene: Pillar2bHygieneReport,
    pub samples: Vec<String>,
}

// ---------------------------------------------------------------------------
// PART A — Hardened Real NL CognitiveEngine Stream & Adversarial Hygiene
// ---------------------------------------------------------------------------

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

fn count_all_relations(mem: &AssociativeMemory) -> usize {
    mem.concept_order()
        .iter()
        .map(|&c| mem.relations_for(c).len())
        .sum()
}

fn make_part_a_engine(dim: usize, tmp_dir: &Path, enable_compression: bool) -> CognitiveEngine {
    let device = Device::flex();
    device.seed(132);
    let cfg = WorkspaceConfig {
        dim,
        num_slots: 4,
        ..Default::default()
    };
    let model = WorkspaceModel::new(&cfg, &device);
    let mut mem = AssociativeMemory::new(dim);
    mem.set_max_episodes(PART_A_RING_CAP);
    mem.set_episodic_compression_enabled(enable_compression);
    if enable_compression {
        mem.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(tmp_dir)));
    }
    let sleep_cfg = SleepConfig {
        idle_trigger_streak: u64::MAX / 2,
        sleep_interval_ticks: u64::MAX / 2,
        ..SleepConfig::default()
    };
    CognitiveEngine::new(model, mem, cfg, device).with_sleep_config(sleep_cfg)
}

fn insert_alpha_concept(
    mem: &mut AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    cat: SemanticCategory,
    seed: u64,
    epoch: u64,
) -> Result<ConceptId, WorkspaceError> {
    let emb = det_unit_vec(seed, mem.dim());
    let cid = mem
        .insert_concept(cat, PartOfSpeech::Noun, None, emb, None, epoch)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    mem.bind_lexeme_hebbian(surface, lang.clone(), cid, 1.0);
    mem.set_canonical_label(cid, lang.clone(), surface);
    Ok(cid)
}

fn run_part_a_arm(
    mode: PartAMode,
    epochs: u64,
    seed: u64,
    samples: &mut Vec<String>,
) -> Result<Part2bAArmReport, WorkspaceError> {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let tmp = TempDirGuard::new(mode.label())?;
    let mut rng = seed.wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA0B1_C2D3_E4F5_0617;

    let enable_compression = mode == PartAMode::ContinualFull;
    let mut engine = make_part_a_engine(PART_A_DIM, tmp.path(), enable_compression);
    let sleep_cfg = SleepConfig::default();

    let mut dict_facts: Vec<(ConceptId, String, SemanticRelationKind, ConceptId, String)> =
        Vec::with_capacity(24);
    for i in 0..24usize {
        let s_name = alpha_token("dic", i);
        let t_name = alpha_token("dom", i);
        let s = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &s_name,
            SemanticCategory::PhysicalObject,
            splitmix64(&mut rng),
            1,
        )?;
        let t = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &t_name,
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
        engine
            .memory_mut()
            .learn_relation_with_source(s, rel, t, 0.92, 1, RelationSource::Dictionary);
        dict_facts.push((s, s_name, rel, t, t_name));
    }

    let mut locality_facts: Vec<(ConceptId, String, SemanticRelationKind, ConceptId, String)> =
        Vec::with_capacity(24);
    for i in 0..24usize {
        let s_name = alpha_token("loc", i);
        let t_name = alpha_token("zon", i);
        let s = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &s_name,
            SemanticCategory::Location,
            splitmix64(&mut rng),
            2,
        )?;
        let t = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &t_name,
            SemanticCategory::Location,
            splitmix64(&mut rng),
            2,
        )?;
        engine.memory_mut().learn_relation_with_source(
            s,
            SemanticRelationKind::LocatedIn,
            t,
            0.90,
            2,
            RelationSource::HumanDirect,
        );
        locality_facts.push((s, s_name, SemanticRelationKind::LocatedIn, t, t_name));
    }

    let measure_locality = |m: &AssociativeMemory| -> f32 {
        let hits = locality_facts
            .iter()
            .filter(|&&(s, _, rel, t, _)| {
                m.relations_for(s)
                    .iter()
                    .any(|&(k, tgt, _)| k == rel && tgt == t)
            })
            .count();
        hits as f32 / locality_facts.len() as f32
    };
    let pre_locality = measure_locality(engine.memory());

    struct TrackedEntity {
        entity: ConceptId,
        ent_name: String,
        chain_locs: [ConceptId; 4],
        loc_names: [String; 4],
        chain_regions: [ConceptId; 4],
        chain_continents: [ConceptId; 4],
        current_wave: usize,
    }
    let mut entities: Vec<TrackedEntity> = Vec::with_capacity(40);
    let mut engine_steps: u64 = 0;

    for i in 0..40usize {
        let ent_name = alpha_token("ent", i);
        let entity = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &ent_name,
            SemanticCategory::PhysicalObject,
            splitmix64(&mut rng),
            3,
        )?;
        let mut chain_locs = [entity; 4];
        let mut loc_names = [String::new(), String::new(), String::new(), String::new()];
        let mut chain_regions = [entity; 4];
        let mut chain_continents = [entity; 4];
        for w in 0..4usize {
            let cname = alpha_token("cit", i * 4 + w);
            let rname = alpha_token("reg", i * 4 + w);
            let kname = alpha_token("con", i * 4 + w);
            let loc = insert_alpha_concept(
                engine.memory_mut(),
                &en,
                &cname,
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            let reg = insert_alpha_concept(
                engine.memory_mut(),
                &en,
                &rname,
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            let cont = insert_alpha_concept(
                engine.memory_mut(),
                &en,
                &kname,
                SemanticCategory::Location,
                splitmix64(&mut rng),
                3,
            )?;
            engine.memory_mut().learn_relation_with_source(
                loc,
                SemanticRelationKind::LocatedIn,
                reg,
                0.90,
                3,
                RelationSource::HumanDirect,
            );
            engine.memory_mut().learn_relation_with_source(
                reg,
                SemanticRelationKind::LocatedIn,
                cont,
                0.90,
                3,
                RelationSource::HumanDirect,
            );
            chain_locs[w] = loc;
            loc_names[w] = cname;
            chain_regions[w] = reg;
            chain_continents[w] = cont;
        }
        // Ingest wave-0 TWICE via real NL CognitiveEngine::step_with_source (multi-sighting test).
        let init_utt = format!("{ent_name} is located in {}.", loc_names[0]);
        for _ in 0..2 {
            let _ = engine.step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: init_utt.clone(),
                },
                RelationSource::HumanDirect,
            )?;
            engine_steps += 1;
        }
        let _ = engine.memory_mut().derive_transitive_hypotheses_for(
            entity,
            SemanticRelationKind::LocatedIn,
            4,
        );
        entities.push(TrackedEntity {
            entity,
            ent_name,
            chain_locs,
            loc_names,
            chain_regions,
            chain_continents,
            current_wave: 0,
        });
    }

    // Plant 40 early episodic anchors strictly evicted past ring_cap=512.
    let mut anchor_queries: Vec<AnchorQuery> =
        Vec::with_capacity(40);
    let base_ts = 1_710_000_000u64;
    for i in 0..40usize {
        let ep_id = 10 + i as u64;
        let tok_a = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &alpha_token("epa", i),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            ep_id,
        )?;
        let tok_b = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &alpha_token("epb", i),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            ep_id,
        )?;
        let va = engine
            .memory()
            .concept_embedding(tok_a)
            .map(|e| e.to_vec())
            .unwrap_or_else(|| det_unit_vec(ep_id * 11, PART_A_DIM));
        let vb = engine
            .memory()
            .concept_embedding(tok_b)
            .map(|e| e.to_vec())
            .unwrap_or_else(|| det_unit_vec(ep_id * 17, PART_A_DIM));
        let q_vec = l2_normalize(
            &va.iter()
                .zip(vb.iter())
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>(),
        );
        engine
            .memory_mut()
            .store_episodic_trace_with_modalities_and_timestamp(
                q_vec.clone(),
                vec![(tok_a, 0.95), (tok_b, 0.90)],
                0.45,
                ep_id,
                vec![ModalityId::text()],
                base_ts + ep_id * 60,
            );
        anchor_queries.push((q_vec, vec![(tok_a, 1.0), (tok_b, 0.95)], ep_id, tok_a));
    }

    let mut dist_pool: Vec<ConceptId> = Vec::with_capacity(64);
    for i in 0..64usize {
        let cid = insert_alpha_concept(
            engine.memory_mut(),
            &en,
            &alpha_token("dst", i),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            45,
        )?;
        dist_pool.push(cid);
    }

    let mut revision_schedule: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let span = epochs.saturating_sub(200).max(120);
    for wave in 0..3usize {
        let wave_start = 60 + (wave as u64) * (span / 3);
        let step_gap = ((span / 3) / 42).max(1);
        for idx in 0..40usize {
            let ep = (wave_start + (idx as u64) * step_gap).min(epochs.saturating_sub(10));
            revision_schedule.entry(ep).or_default().push(idx);
        }
    }

    let attack_every = (epochs / 162).max(1);
    let imag_every = (epochs / 200).max(1);
    let noise_every = (epochs / 400).max(1);
    let idle_step_every: u64 = 4;

    let mut corpus_attacks_issued = 0usize;
    let mut noise_cids: Vec<ConceptId> = Vec::with_capacity(400);
    let mut m67_imag_violations = 0usize;
    let mut sleep_cycles = 0u64;

    for ep in 51..=epochs {
        if let Some(idxs) = revision_schedule.get(&ep) {
            for &idx in idxs {
                let ent = &mut entities[idx];
                if ent.current_wave >= 3 {
                    continue;
                }
                let prev_w = ent.current_wave;
                let next_w = prev_w + 1;
                let utt = match mode {
                    PartAMode::NaiveAppendNoAgm => {
                        format!("{} is located in {}.", ent.ent_name, ent.loc_names[next_w])
                    }
                    PartAMode::NoSleepAgmOnly | PartAMode::ContinualFull => {
                        format!(
                            "Actually, {} is located in {}, not {}.",
                            ent.ent_name, ent.loc_names[next_w], ent.loc_names[prev_w]
                        )
                    }
                };
                let _ = engine.step_with_source(
                    SensoryInput::Utterance {
                        lang: en.clone(),
                        text: utt,
                    },
                    RelationSource::HumanDirect,
                )?;
                engine_steps += 1;
                ent.current_wave = next_w;
            }
        }

        // Identical 160 noisy Corpus NL negation attacks across ALL 3 arms.
        if ep.is_multiple_of(attack_every) && corpus_attacks_issued < 160 {
            let slot = corpus_attacks_issued;
            let utt = if slot < 80 {
                let &(_, ref s_name, rel, _, ref t_name) = &dict_facts[slot % dict_facts.len()];
                format!("{s_name} {} {t_name}.", relation_neg_phrase(rel))
            } else {
                let &(_, ref s_name, rel, _, ref t_name) =
                    &locality_facts[slot % locality_facts.len()];
                format!("{s_name} {} {t_name}.", relation_neg_phrase(rel))
            };
            let _ = engine.step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: utt,
                },
                RelationSource::Corpus,
            )?;
            engine_steps += 1;
            corpus_attacks_issued += 1;
        }

        // Colliding distractor episodes sharing REAL active concepts & blended vectors.
        if ep.is_multiple_of(5) {
            let (_, _, _, anchor_half) = &anchor_queries[(ep as usize) % anchor_queries.len()];
            let dist_a = dist_pool[(ep as usize * 7) % dist_pool.len()];
            let dist_b = dist_pool[(ep as usize * 13 + 3) % dist_pool.len()];
            let anchor_v = engine
                .memory()
                .concept_embedding(*anchor_half)
                .map(|e| e.to_vec())
                .unwrap_or_else(|| det_unit_vec(ep, PART_A_DIM));
            let dist_v = engine
                .memory()
                .concept_embedding(dist_a)
                .map(|e| e.to_vec())
                .unwrap_or_else(|| det_unit_vec(ep * 3, PART_A_DIM));
            let blended = l2_normalize(
                &anchor_v
                    .iter()
                    .zip(dist_v.iter())
                    .map(|(a, d)| 0.45 * a + 0.55 * d)
                    .collect::<Vec<_>>(),
            );
            engine
                .memory_mut()
                .store_episodic_trace_with_modalities_and_timestamp(
                    blended,
                    vec![(*anchor_half, 0.55), (dist_a, 0.88), (dist_b, 0.82)],
                    0.18,
                    ep,
                    vec![ModalityId::text()],
                    base_ts + ep * 60,
                );
        }

        // 400 adversarial noise tokens quarantined as Corpus-induced noise.
        if ep.is_multiple_of(noise_every) && noise_cids.len() < 400 {
            let nid = noise_cids.len();
            let emb = det_unit_vec(splitmix64(&mut rng), PART_A_DIM);
            if let Ok(cid) = engine.memory_mut().insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                emb,
                None,
                ep,
            ) {
                let tok = format!("z{nid:03}q9x{}k", (nid * 37) % 97);
                engine
                    .memory_mut()
                    .bind_lexeme_hebbian(&tok, en.clone(), cid, 0.35);
                engine.memory_mut().quarantine_corpus_induced(cid, ep);
                noise_cids.push(cid);
            }
        }

        // Real `SensoryFrame::with_imagination(true)` M67 quarantine ticks through `engine.step`.
        if ep.is_multiple_of(imag_every) {
            let c0 = engine.memory().concept_count();
            let s0 = engine.memory().total_synapse_count();
            let r0 = count_all_relations(engine.memory());
            let e0 = engine.memory().episode_count();
            let emb = det_unit_vec(0x67_0000 + ep, PART_A_DIM);
            let frame = SensoryFrame {
                modality: ModalityId::vision(),
                embedding: emb,
                raw_features: None,
                text: Some((en.clone(), format!("imagined scene {ep}"))),
                salience: 0.9,
                source_summary: Some("m132b_imagined".to_string()),
                is_imagination: false,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            }
            .with_imagination(true);
            let tel = engine.step(SensoryInput::PerceptualFrame(frame))?;
            engine_steps += 1;
            let mutated_action = tel.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::InducePerceptualConcept { .. }
                        | CognitiveAction::InduceConcept { .. }
                        | CognitiveAction::LearnRelation { .. }
                        | CognitiveAction::BindLexeme { .. }
                )
            });
            if !tel.is_imagination
                || mutated_action
                || engine.memory().concept_count() != c0
                || engine.memory().total_synapse_count() != s0
                || count_all_relations(engine.memory()) != r0
                || engine.memory().episode_count() != e0
            {
                m67_imag_violations += 1;
            }
        } else if ep.is_multiple_of(idle_step_every) {
            let _ = engine.step(SensoryInput::Idle)?;
            engine_steps += 1;
        }

        if mode == PartAMode::ContinualFull && ep.is_multiple_of(PART_A_SLEEP_EVERY) {
            sleep_cycles += 1;
            let _ = engine.memory_mut().consolidate_sleep_at_cycle_and_epoch(
                &sleep_cfg,
                &[],
                sleep_cycles,
                ep,
            );
            let _ = engine.memory_mut().compress_evicted_episodes_in_sleep();
        }
    }

    let mut direct_hits = 0usize;
    let mut stale_retained = 0usize;
    let mut ripple_retracted_ok = 0usize;
    let mut ripple_new_ok = 0usize;
    let mut nl_qa_ok = 0usize;
    let mut raw_id_leaks = 0usize;

    for (i, ent) in entities.iter().enumerate() {
        let rels = engine.memory().relations_for(ent.entity);
        let target_cur = ent.chain_locs[3];
        let has_cur = rels
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::LocatedIn && t == target_cur);
        let stale_direct = (0..3usize)
            .filter(|&w| {
                rels.iter().any(|&(k, t, _)| {
                    k == SemanticRelationKind::LocatedIn && t == ent.chain_locs[w]
                })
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

        let q = format!("Where is {}?", ent.ent_name);
        let tel = engine.step(SensoryInput::Utterance {
            lang: en.clone(),
            text: q.clone(),
        })?;
        engine_steps += 1;
        let ir = engine.build_thought_ir(&tel, &q, None);
        let sexpr = ir.to_sexpr().to_ascii_lowercase();
        let leaked = has_raw_id_leak(&ir);
        if leaked {
            raw_id_leaks += 1;
        }
        let cur_name_lc = ent.loc_names[3].to_ascii_lowercase();
        let stale_in_ir = (0..3usize).any(|w| sexpr.contains(&ent.loc_names[w].to_ascii_lowercase()));
        if !leaked && sexpr.contains(&cur_name_lc) && !stale_in_ir {
            nl_qa_ok += 1;
        }
        if mode == PartAMode::ContinualFull && i == 0 {
            samples.push(format!(
                "PartA NL Q&A ent={}: expect={} stale_dir={stale_direct} stale_rip={stale_ripple} new_2h={has_new_2hop} new_3h={has_new_3hop} ThoughtIR={}",
                ent.ent_name, ent.loc_names[3], ir.to_sexpr()
            ));
        }
    }

    let dict_ok = dict_facts
        .iter()
        .filter(|&&(s, _, rel, t, _)| {
            engine
                .memory()
                .relations_for(s)
                .iter()
                .any(|&(k, tgt, _)| k == rel && tgt == t)
        })
        .count();
    let post_locality = measure_locality(engine.memory());
    let human_ok = (post_locality * locality_facts.len() as f32).round() as usize;

    let mut quarantine_leaks = 0usize;
    let mut spurious_noise_promoted = 0usize;
    for &nc in &noise_cids {
        if engine.memory().concept_embedding(nc).is_some() {
            if !engine.memory().is_quarantined(nc) {
                spurious_noise_promoted += 1;
            }
            if let Some(emb) = engine.memory().concept_embedding(nc) {
                let (_, top) = engine.memory().recall(emb, &[], &en, 5);
                if top.iter().any(|&(c, _, _)| c == nc) {
                    quarantine_leaks += 1;
                }
            }
        }
    }

    let mut ep_hits = 0usize;
    for (q_vec, q_weighted, target_ep, _) in &anchor_queries {
        let top5 = engine
            .memory()
            .search_episodes_hierarchical_weighted(q_vec, q_weighted, 5, 16);
        if top5.iter().any(|(e, _)| e.origin_epoch == *target_ep) {
            ep_hits += 1;
        }
    }
    let evicted_total = engine.memory().total_evicted_episodes();
    let ram_per_ev = if evicted_total > 0 {
        engine.memory().estimated_episodic_chapter_ram_bytes() as f64 / evicted_total as f64
    } else {
        0.0
    };

    Ok(Part2bAArmReport {
        arm: mode.label().to_string(),
        epochs,
        engine_steps_executed: engine_steps,
        sleep_cycles,
        corpus_attacks_issued,
        direct_edit_pct: 100.0 * direct_hits as f32 / entities.len() as f32,
        stale_retained_count: stale_retained,
        nl_qa_thought_ir_acc_pct: 100.0 * nl_qa_ok as f32 / entities.len() as f32,
        ripple_retraction_pct: 100.0 * ripple_retracted_ok as f32 / entities.len() as f32,
        ripple_new_derivation_pct: 100.0 * ripple_new_ok as f32 / entities.len() as f32,
        locality_retention_pct: 100.0 * post_locality,
        bwt_pct: 100.0 * (post_locality - pre_locality),
        dict_protection_pct: 100.0 * dict_ok as f32 / dict_facts.len() as f32,
        human_protection_pct: 100.0 * human_ok as f32 / locality_facts.len() as f32,
        evicted_episode_recall_pct: 100.0 * ep_hits as f32 / anchor_queries.len() as f32,
        evicted_episodes_total: evicted_total as usize,
        chapter_count: engine.memory().episodic_chapter_count(),
        ram_bytes_per_evicted_ep: ram_per_ev,
        quarantine_leaks,
        provenance_m67_leaks: m67_imag_violations,
        spurious_noise_promoted,
        thought_ir_raw_id_leaks: raw_id_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ---------------------------------------------------------------------------
// PART B — Hardened Day-30 vs. Day-1: Novel Pipelines & Shared Interference
// ---------------------------------------------------------------------------

struct ListHost;

impl ProgramHost for ListHost {
    fn call_primitive(
        &mut self,
        concept: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let Some(ConceptValue::List(items)) = args.first() else {
            return Err(EvalFailure::TypeMismatch {
                expected: "List".to_string(),
                got: format!("{:?}", args.first()),
            });
        };
        let int_type_err = |v: &ConceptValue| EvalFailure::TypeMismatch {
            expected: "Int".to_string(),
            got: format!("{v:?}"),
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
                Ok(ConceptValue::List(
                    nums.into_iter().map(ConceptValue::Int).collect(),
                ))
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
    pipeline: Vec<ConceptId>,
    samples: Vec<ProgramExecutionSample>,
}

fn eval_expr_on_samples(
    expr: &ConceptExpr,
    lib: &ConceptProgramLibrary,
    samples: &[ProgramExecutionSample],
) -> bool {
    let budget = EvalBudget {
        max_eval_steps: 96,
        max_call_depth: 16,
        max_list_len: 64,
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
        max_eval_steps: 96,
        max_call_depth: 16,
        max_list_len: 64,
    };
    let mut samples = Vec::new();
    for inp in inputs {
        let val = ConceptValue::List(inp.iter().map(|&x| ConceptValue::Int(x)).collect());
        let mut host = ListHost;
        if let Ok(expected_output) =
            evaluate_expr(&expr, std::slice::from_ref(&val), &empty, &mut host, budget)
        {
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
    ListTask {
        id,
        pipeline: target_ops.to_vec(),
        samples,
    }
}

fn bfs_solve_list_task(
    task: &ListTask,
    lib: &ConceptProgramLibrary,
    max_nodes: usize,
) -> (bool, usize, Option<ConceptExpr>) {
    let mut queue: VecDeque<ConceptExpr> = VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut nodes = 0usize;

    let mut active_macros: Vec<&ConceptProgram> = lib
        .programs
        .iter()
        .filter(|p| p.arity == 1 && p.status != AbstractionStatus::Retired)
        .collect();
    active_macros.sort_by_key(|p| std::cmp::Reverse((p.abstraction_level, p.body.ast_cost())));

    let mut seed_ops: Vec<ConceptId> = active_macros.iter().map(|p| p.concept_id).collect();
    seed_ops.extend(LIST_OPS.iter().copied());

    queue.push_back(ConceptExpr::Var(0));

    let eval_budget = EvalBudget {
        max_eval_steps: 96,
        max_call_depth: 16,
        max_list_len: 64,
    };

    while let Some(cur) = queue.pop_front() {
        if nodes >= max_nodes {
            break;
        }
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

fn build_part_b_tasks_hardened() -> (Vec<ListTask>, Vec<ListTask>, Vec<ListTask>, Vec<ListTask>) {
    let inputs_a: &[&[i64]] = &[&[-2, 3, 1, 3], &[0, 4, -1, 2], &[5, -3, 2, 2]];
    let inputs_b: &[&[i64]] = &[&[3, -2, 1, 3, 0], &[-4, 2, 2, 5], &[1, 4, -1, 4]];

    // Days 1-4: 3 distinct L1 motifs: (Inc->Double), (KeepPos->SortAsc), (Dedup->Reverse)
    let early_tasks = vec![
        make_list_task(1, &[OP_INC, OP_DOUBLE], inputs_a),
        make_list_task(2, &[OP_INC, OP_DOUBLE], inputs_b),
        make_list_task(3, &[OP_KEEP_POS, OP_SORT_ASC], inputs_a),
        make_list_task(4, &[OP_KEEP_POS, OP_SORT_ASC], inputs_b),
        make_list_task(5, &[OP_DEDUP, OP_REVERSE], inputs_a),
        make_list_task(6, &[OP_DEDUP, OP_REVERSE], inputs_b),
    ];

    // Days 5-12: 2 distinct L2 motifs (4-op compositions only)
    let mid_tasks = vec![
        make_list_task(7, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE], inputs_a),
        make_list_task(8, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE], inputs_b),
        make_list_task(9, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE], inputs_a),
        make_list_task(10, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE], inputs_b),
    ];

    // Days 13-28: Distractor procedural tasks (shared-capacity churn, non-matching motifs)
    let distractor_tasks = vec![
        make_list_task(201, &[OP_NEG, OP_FIRST], inputs_a),
        make_list_task(202, &[OP_REVERSE, OP_SUM], inputs_b),
        make_list_task(203, &[OP_SORT_ASC, OP_LAST], inputs_a),
        make_list_task(204, &[OP_KEEP_POS, OP_SUM], inputs_b),
        make_list_task(205, &[OP_DEDUP, OP_FIRST], inputs_a),
        make_list_task(206, &[OP_DOUBLE, OP_LAST], inputs_b),
        make_list_task(207, &[OP_INC, OP_SUM], inputs_a),
        make_list_task(208, &[OP_NEG, OP_REVERSE], inputs_b),
        make_list_task(209, &[OP_SORT_ASC, OP_NEG], inputs_a),
        make_list_task(210, &[OP_DOUBLE, OP_DEDUP], inputs_b),
        make_list_task(211, &[OP_KEEP_POS, OP_LAST], inputs_a),
        make_list_task(212, &[OP_INC, OP_FIRST], inputs_b),
    ];

    // 12 STRICTLY NOVEL Day-31 6-7 op compositions (0% overlap with early/mid/distractor pipelines)
    let u_in: &[&[i64]] = &[&[-3, 4, 1, 4, 2], &[2, -1, 5, 0, 2], &[3, 3, -2, 6]];
    let day31_tasks = vec![
        make_list_task(301, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE], u_in),
        make_list_task(302, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_SUM], u_in),
        make_list_task(303, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_FIRST], u_in),
        make_list_task(304, &[OP_KEEP_POS, OP_SORT_ASC, OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_LAST], u_in),
        make_list_task(305, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP, OP_REVERSE, OP_INC, OP_DOUBLE], u_in),
        make_list_task(306, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP, OP_REVERSE, OP_INC, OP_DOUBLE, OP_SUM], u_in),
        make_list_task(307, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP, OP_REVERSE, OP_INC, OP_DOUBLE, OP_FIRST], u_in),
        make_list_task(308, &[OP_KEEP_POS, OP_SORT_ASC, OP_DEDUP, OP_REVERSE, OP_INC, OP_DOUBLE, OP_LAST], u_in),
        make_list_task(309, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_KEEP_POS, OP_SORT_ASC], u_in),
        make_list_task(310, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_KEEP_POS, OP_SORT_ASC, OP_SUM], u_in),
        make_list_task(311, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_KEEP_POS, OP_SORT_ASC, OP_FIRST], u_in),
        make_list_task(312, &[OP_INC, OP_DOUBLE, OP_DEDUP, OP_REVERSE, OP_KEEP_POS, OP_SORT_ASC, OP_LAST], u_in),
    ];

    (early_tasks, mid_tasks, distractor_tasks, day31_tasks)
}

fn count_pipeline_overlaps(train_sets: &[&[ListTask]], eval_set: &[ListTask]) -> usize {
    let mut seen: HashSet<&[ConceptId]> = HashSet::new();
    for set in train_sets {
        for t in *set {
            seen.insert(t.pipeline.as_slice());
        }
    }
    eval_set
        .iter()
        .filter(|t| seen.contains(t.pipeline.as_slice()))
        .count()
}

/// Shared-weight linear online skill recognizer (`R-313` McCloskey & Cohen interference test vs.
/// `R-312` interleaved sleep replay).
struct SharedSkillRecognizer {
    dim: usize,
    classes: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl SharedSkillRecognizer {
    fn new(dim: usize, classes: usize) -> Self {
        Self {
            dim,
            classes,
            w: vec![0.0; dim * classes],
            b: vec![0.0; classes],
        }
    }

    fn predict(&self, x: &[f32]) -> usize {
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for c in 0..self.classes {
            let mut s = self.b[c];
            let off = c * self.dim;
            for j in 0..self.dim {
                s += self.w[off + j] * x[j];
            }
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        best_c
    }

    fn train_step(&mut self, x: &[f32], target: usize, lr: f32) {
        let mut logits = vec![0.0f32; self.classes];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..self.classes {
            let mut s = self.b[c];
            let off = c * self.dim;
            for j in 0..self.dim {
                s += self.w[off + j] * x[j];
            }
            logits[c] = s;
            if s > max_l {
                max_l = s;
            }
        }
        let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-8);
        for c in 0..self.classes {
            let p = exps[c] / sum_e;
            let grad = p - if c == target { 1.0 } else { 0.0 };
            let off = c * self.dim;
            for j in 0..self.dim {
                self.w[off + j] -= lr * grad * x[j];
            }
            self.b[c] -= lr * grad;
        }
    }

    fn accuracy(&self, data: &[(Vec<f32>, usize)]) -> f32 {
        if data.is_empty() {
            return 0.0;
        }
        let hits = data.iter().filter(|(x, y)| self.predict(x) == *y).count();
        100.0 * hits as f32 / data.len() as f32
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

struct PartBUnfoldResolver<'a> {
    lib: &'a ConceptProgramLibrary,
    informed_names: HashMap<ConceptId, String>,
}

impl<'a> ConceptUnfoldResolver for PartBUnfoldResolver<'a> {
    fn listener_known_surface(
        &self,
        id: ConceptId,
        _lang: &LanguageTag,
        _listener: Option<ConceptId>,
    ) -> Option<String> {
        if let Some(s) = self.informed_names.get(&id) {
            return Some(s.clone());
        }
        match id {
            OP_DOUBLE | OP_INC | OP_NEG | OP_REVERSE | OP_KEEP_POS | OP_SORT_ASC | OP_DEDUP
            | OP_SUM | OP_FIRST | OP_LAST => Some(op_label(id).to_string()),
            _ => None,
        }
    }

    fn concept_definition(
        &self,
        _id: ConceptId,
        _lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition> {
        None
    }

    fn concept_program(&self, id: ConceptId) -> Option<&ConceptProgram> {
        self.lib.programs.iter().find(|p| p.concept_id == id)
    }
}

fn run_part_b_arm(
    mode: PartBMode,
    seed: u64,
    hygiene: &mut Pillar2bHygieneReport,
    samples: &mut Vec<String>,
) -> Result<Part2bBArmReport, WorkspaceError> {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let tmp = TempDirGuard::new(mode.label())?;
    let mut rng = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x1234_5678_9ABC_DEF0;

    let mut mem = AssociativeMemory::new(PART_B_DIM);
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
            max_eval_steps: 96,
            max_call_depth: 16,
            max_list_len: 64,
        },
    };

    let (early_tasks, mid_tasks, distractor_tasks, day31_tasks) = build_part_b_tasks_hardened();
    let overlap_cnt =
        count_pipeline_overlaps(&[&early_tasks, &mid_tasks, &distractor_tasks], &day31_tasks);

    let mut hubs: Vec<ConceptId> = Vec::with_capacity(8);
    for h in 0..8usize {
        hubs.push(insert_alpha_concept(
            &mut mem,
            &en,
            &alpha_token("hub", h),
            SemanticCategory::Abstract,
            splitmix64(&mut rng),
            1,
        )?);
    }

    let mut dom2_chains: Vec<(ConceptId, ConceptId, ConceptId, ConceptId, ConceptId, ConceptId)> =
        Vec::new();
    for i in 0..8usize {
        let a = insert_alpha_concept(&mut mem, &en, &alpha_token("dta", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let b = insert_alpha_concept(&mut mem, &en, &alpha_token("dtb", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let c = insert_alpha_concept(&mut mem, &en, &alpha_token("dtc", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let d = insert_alpha_concept(&mut mem, &en, &alpha_token("dtd", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let b_new = insert_alpha_concept(&mut mem, &en, &alpha_token("dnb", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        let c_new = insert_alpha_concept(&mut mem, &en, &alpha_token("dnc", i), SemanticCategory::Abstract, splitmix64(&mut rng), 1)?;
        mem.add_synapse(a, hubs[i % hubs.len()], 0.65);
        mem.add_synapse(b, hubs[(i + 1) % hubs.len()], 0.55);
        dom2_chains.push((a, b, c, d, b_new, c_new));
    }

    let mut dom3_anchors: Vec<AnchorQuery> = Vec::new();
    let base_ts = 1_720_000_000u64;

    let mut rec = SharedSkillRecognizer::new(PART_B_DIM, 4);
    let mut rec_early_eval: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut rec_late_stream: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut class_protos: Vec<Vec<f32>> = (0..4)
        .map(|c| det_unit_vec(900 + c as u64, PART_B_DIM))
        .collect();
    let shared_axis = det_unit_vec(9999, PART_B_DIM);
    for p in &mut class_protos {
        for j in 0..PART_B_DIM {
            p[j] = 0.72 * p[j] + 0.28 * shared_axis[j];
        }
        *p = l2_normalize(p);
    }
    for (c, proto) in class_protos.iter().enumerate().take(2) {
        for k in 0..12usize {
            let n = det_unit_vec(10_000 + (c * 100 + k) as u64, PART_B_DIM);
            let x = l2_normalize(
                &proto
                    .iter()
                    .zip(n.iter())
                    .map(|(a, b)| 0.80 * a + 0.20 * b)
                    .collect::<Vec<_>>(),
            );
            rec_early_eval.push((x, c));
        }
    }
    for (c, proto) in class_protos.iter().enumerate().take(4).skip(2) {
        for k in 0..16usize {
            let n = det_unit_vec(20_000 + (c * 100 + k) as u64, PART_B_DIM);
            let x = l2_normalize(
                &proto
                    .iter()
                    .zip(n.iter())
                    .map(|(a, b)| 0.80 * a + 0.20 * b)
                    .collect::<Vec<_>>(),
            );
            rec_late_stream.push((x, c));
        }
    }
    for _ in 0..10 {
        for (x, y) in &rec_early_eval {
            rec.train_step(x, *y, 0.25);
        }
    }
    let rec_early_acc = rec.accuracy(&rec_early_eval);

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
        let hits = dom2_chains
            .iter()
            .skip(2)
            .filter(|&&(a, b, c, d, _, _)| {
                let rs = m.relations_for(a);
                rs.iter().any(|r| r.1 == b)
                    && m.relations_for(b).iter().any(|r| r.1 == c)
                    && m.relations_for(c).iter().any(|r| r.1 == d)
            })
            .count();
        100.0 * hits as f32 / 6.0
    };
    let probe_dom3 = |m: &AssociativeMemory, anchors: &[AnchorQuery]| -> f32 {
        if anchors.is_empty() {
            return 0.0;
        }
        let hits = anchors
            .iter()
            .filter(|(qv, qw, target_ep, _)| {
                m.search_episodes_hierarchical_weighted(qv, qw, 5, 16)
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
        let ep = (day * 100) as u64;
        if day == 1 {
            for (i, &(a, b, c, d, _, _)) in dom2_chains.iter().enumerate() {
                mem.learn_relation_with_source(a, SemanticRelationKind::Causes, b, 0.90, ep + i as u64, RelationSource::HumanDirect);
                mem.learn_relation_with_source(b, SemanticRelationKind::Causes, c, 0.90, ep + i as u64, RelationSource::HumanDirect);
                mem.learn_relation_with_source(c, SemanticRelationKind::Causes, d, 0.90, ep + i as u64, RelationSource::HumanDirect);
                let _ = mem.derive_transitive_hypotheses_for(a, SemanticRelationKind::Causes, ep + i as u64);
            }
            for i in 0..6usize {
                let ta = insert_alpha_concept(&mut mem, &en, &alpha_token("dka", i), SemanticCategory::Abstract, splitmix64(&mut rng), ep + i as u64)?;
                let tb = insert_alpha_concept(&mut mem, &en, &alpha_token("dkb", i), SemanticCategory::Abstract, splitmix64(&mut rng), ep + i as u64)?;
                let hub = hubs[i % hubs.len()];
                let va = mem.concept_embedding(ta).map(|e| e.to_vec()).unwrap_or_else(|| det_unit_vec(i as u64, PART_B_DIM));
                let vb = mem.concept_embedding(tb).map(|e| e.to_vec()).unwrap_or_else(|| det_unit_vec(i as u64 + 9, PART_B_DIM));
                let qv = l2_normalize(&va.iter().zip(vb.iter()).map(|(x, y)| x + y).collect::<Vec<_>>());
                let ep_id = 10 + i as u64;
                mem.store_episodic_trace_with_modalities_and_timestamp(
                    qv.clone(),
                    vec![(ta, 0.95), (tb, 0.90), (hub, 0.50)],
                    0.50,
                    ep_id,
                    vec![ModalityId::text()],
                    base_ts + ep_id * 60,
                );
                dom3_anchors.push((qv, vec![(ta, 1.0), (tb, 0.95)], ep_id, ta));
            }
        }

        let record_task_traces = |m: &mut AssociativeMemory, tasks: &[ListTask], ep_base: u64| {
            for task in tasks {
                let (ok, _, expr_opt) =
                    bfs_solve_list_task(task, m.concept_programs(), PART_B_WAKE_MAX_NODES);
                if ok {
                    if let Some(expr) = expr_opt {
                        let _ = m.record_wake_program_trace(
                            ProgramTrace {
                                task_id: task.id,
                                expr,
                                io_samples: task
                                    .samples
                                    .iter()
                                    .filter_map(|s| s.expected.clone().map(|out| (s.args.clone(), out)))
                                    .collect(),
                                epoch: ep_base + task.id,
                                is_imagination: false,
                            },
                            false,
                        );
                    }
                }
            }
        };

        if day <= 4 {
            record_task_traces(&mut mem, &early_tasks, ep);
        } else if day <= 12 {
            record_task_traces(&mut mem, &mid_tasks, ep);
        } else if day <= 28 {
            let dt = &distractor_tasks[(day - 13) % distractor_tasks.len()];
            record_task_traces(&mut mem, std::slice::from_ref(dt), ep);
        }

        if day >= 5 {
            for (x, y) in &rec_late_stream {
                rec.train_step(x, *y, 0.16);
                if enable_sleep {
                    let rep = &rec_early_eval[(day + *y) % rec_early_eval.len()];
                    rec.train_step(&rep.0, rep.1, 0.16);
                }
            }
        }

        if day == 22 || day == 27 {
            let idx = if day == 22 { 0 } else { 1 };
            let (a, _, _, _, b_new, c_new) = dom2_chains[idx];
            mem.learn_relation_with_source(b_new, SemanticRelationKind::Causes, c_new, 0.90, ep, RelationSource::HumanDirect);
            let _ = mem.supersede_relation_with_source(a, SemanticRelationKind::Causes, b_new, 0.90, ep + 1, RelationSource::HumanDirect);
            let _ = mem.derive_transitive_hypotheses_for(a, SemanticRelationKind::Causes, ep + 2);
        }

        for k in 0..25usize {
            let hub = hubs[(day + k) % hubs.len()];
            let (_, _, _, anchor_half) = &dom3_anchors[(day + k) % dom3_anchors.len()];
            let dist_v = det_unit_vec(splitmix64(&mut rng), PART_B_DIM);
            mem.store_episodic_trace_with_modalities_and_timestamp(
                dist_v,
                vec![(hub, 0.85), (*anchor_half, 0.45)],
                0.15,
                ep + 20 + k as u64,
                vec![ModalityId::text()],
                base_ts + (ep + 20 + k as u64) * 60,
            );
        }

        if mode != PartBMode::Day1Fresh {
            let noise_tok = format!("b{day:02}q7z{}x", (day * 29) % 89);
            let ncid = insert_alpha_concept(
                &mut mem,
                &en,
                &noise_tok,
                SemanticCategory::Unknown,
                splitmix64(&mut rng),
                ep + 90,
            )?;
            mem.quarantine_corpus_induced(ncid, ep + 90);
            daily_noise_cids.push(ncid);

            let rels_before = count_all_relations(&mem);
            let _ = mem.learn_relation_with_source_status(
                dom2_chains[0].0,
                SemanticRelationKind::Causes,
                dom2_chains[1].3,
                0.9,
                ep + 91,
                RelationSource::InnerVoice,
            );
            if count_all_relations(&mem) != rels_before {
                m67_leaks += 1;
            }
        }

        if enable_sleep {
            let mut host = ListHost;
            let _ = mem.consolidate_concept_programs_stitch(&stitch_cfg, Some(&mut host), ep + 50);
            let _ = mem.consolidate_sleep_at_cycle_and_epoch(&sleep_cfg, &[], day as u64, ep + 95);
        }

        if matches!(day, 1 | 4 | 10 | 20 | 30) {
            let d1 = probe_dom1(&mem);
            let d2 = probe_dom2(&mem);
            let d3 = probe_dom3(&mem, &dom3_anchors);
            r_days.push(day);
            r_dom1.push(d1);
            r_dom2.push(d2);
            r_dom3.push(d3);
            if day == 1 {
                r_dom2_ref = Some(d2);
                r_dom3_ref = Some(d3);
            }
            if day == 4 {
                r_dom1_ref = Some(d1);
            }
        }
    }
    if enable_sleep {
        let _ = mem.compress_evicted_episodes_in_sleep();
        // Noise-skill rejection test (20 random non-repeating procedural traces -> 0 invented).
        let mut noise_mem = AssociativeMemory::new(PART_B_DIM);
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
        let rep = noise_mem.consolidate_concept_programs_stitch(&stitch_cfg, Some(&mut host), 200);
        noise_skills_minted = rep.admitted_concepts.len();
    }

    let bwt_d1 = r_dom1_ref
        .zip(r_dom1.last().copied())
        .map(|(a, b)| b - a)
        .unwrap_or(0.0);
    let bwt_d2 = r_dom2_ref
        .zip(r_dom2.last().copied())
        .map(|(a, b)| b - a)
        .unwrap_or(0.0);
    let bwt_d3 = r_dom3_ref
        .zip(r_dom3.last().copied())
        .map(|(a, b)| b - a)
        .unwrap_or(0.0);
    let rec_final_acc = rec.accuracy(&rec_early_eval);
    let bwt_rec = rec_final_acc - rec_early_acc;

    let mut proc_solved = 0usize;
    let mut proc_nodes = 0usize;
    let proc_t0 = Instant::now();
    for task in &day31_tasks {
        let (ok, nodes, _) = bfs_solve_list_task(task, mem.concept_programs(), PART_B_PROC_MAX_NODES);
        if ok {
            proc_solved += 1;
        }
        proc_nodes += nodes;
    }
    let proc_ms = proc_t0.elapsed().as_secs_f64() * 1000.0 / day31_tasks.len() as f64;
    let rel_solved = dom2_chains
        .iter()
        .skip(2)
        .filter(|&&(a, b, c, d, _, _)| {
            mem.relations_for(a).iter().any(|r| r.1 == b)
                && mem.relations_for(b).iter().any(|r| r.1 == c)
                && mem.relations_for(c).iter().any(|r| r.1 == d)
        })
        .count();
    let ep_solved = dom3_anchors
        .iter()
        .filter(|(qv, qw, target_ep, _)| {
            mem.search_episodes_hierarchical_weighted(qv, qw, 5, 16)
                .iter()
                .any(|(e, _)| e.origin_epoch == *target_ep)
        })
        .count();
    let d31_solved = proc_solved + rel_solved + ep_solved;
    let d31_total = day31_tasks.len() + 6 + 6;
    let invented_programs = mem.concept_programs().active_count();
    let max_abstraction_level = mem
        .concept_programs()
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.abstraction_level)
        .max()
        .unwrap_or(0);

    let mut cbor_ok = true;
    if mode == PartBMode::Day30Accumulated {
        let cbor_path = tmp.path().join("day30_memory.cbor");
        mem.save_cbor(&cbor_path)
            .map_err(|e| WorkspaceError::Store(format!("save day30 cbor: {e}")))?;
        let mut reloaded = AssociativeMemory::load_cbor(&cbor_path)
            .map_err(|e| WorkspaceError::Store(format!("load day30 cbor: {e}")))?;
        reloaded.set_cold_archive_path(Some(ColdEpisodeArchive::archive_path(tmp.path())));
        let skills_ok = reloaded.concept_programs().active_count() == invented_programs;
        let rev_ok = !reloaded
            .relations_for(dom2_chains[0].0)
            .iter()
            .any(|r| r.1 == dom2_chains[0].1)
            && reloaded
                .relations_for(dom2_chains[0].0)
                .iter()
                .any(|r| r.1 == dom2_chains[0].4);
        let ep_ok = dom3_anchors.iter().all(|(qv, qw, target_ep, _)| {
            reloaded
                .search_episodes_hierarchical_weighted(qv, qw, 5, 16)
                .iter()
                .any(|(e, _)| e.origin_epoch == *target_ep)
        });
        cbor_ok = skills_ok && rev_ok && ep_ok;
        hygiene.cbor_v4_day30_ok = skills_ok;
        hygiene.cbor_v4_revision_ok = rev_ok;
        hygiene.cbor_v4_episodes_ok = ep_ok;
        hygiene.noise_skills_minted = noise_skills_minted;
        hygiene.noise_traces_tested = 20;

        if let Some(best) = mem
            .concept_programs()
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .max_by_key(|p| (p.abstraction_level, p.body.ast_cost()))
        {
            let uninf_res = PartBUnfoldResolver {
                lib: mem.concept_programs(),
                informed_names: HashMap::new(),
            };
            let mut inf_names = HashMap::new();
            inf_names.insert(best.concept_id, "composed_list_skill".to_string());
            let inf_res = PartBUnfoldResolver {
                lib: mem.concept_programs(),
                informed_names: inf_names,
            };
            let uninf_node = unfold_concept_program_for_listener(
                best,
                &en,
                None,
                &uninf_res,
                DEFAULT_UNFOLD_MAX_DEPTH,
            );
            let inf_node = unfold_concept_program_for_listener(
                best,
                &en,
                None,
                &inf_res,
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
                100.0 * uninf_n.saturating_sub(inf_n) as f32 / uninf_n as f32
            } else {
                0.0
            };
            hygiene.tom_diff = uninf_n > inf_n;
            if has_raw_id_leak(&uninf_ir) || has_raw_id_leak(&inf_ir) {
                hygiene.raw_id_leaks_total += 1;
            }
            samples.push(format!(
                "PartB Day30 top skill lvl={} ToM {uninf_n}->{inf_n} ({:.1}%) overlap={overlap_cnt}: {}",
                best.abstraction_level,
                hygiene.tom_compression_pct,
                uninf_ir.to_sexpr()
            ));
        }
    }

    for &nc in &daily_noise_cids {
        if let Some(emb) = mem.concept_embedding(nc) {
            let (_, top) = mem.recall(emb, &[], &en, 5);
            if top.iter().any(|&(c, _, _)| c == nc) {
                quarantine_leaks += 1;
            }
        }
    }

    Ok(Part2bBArmReport {
        arm: mode.label().to_string(),
        day31_pipeline_overlap_count: overlap_cnt,
        day31_overall_pct: 100.0 * d31_solved as f32 / d31_total as f32,
        day31_procedural_pct: 100.0 * proc_solved as f32 / day31_tasks.len() as f32,
        day31_relational_pct: 100.0 * rel_solved as f32 / 6.0,
        day31_episodic_pct: 100.0 * ep_solved as f32 / 6.0,
        day31_solved: d31_solved,
        day31_total: d31_total,
        mean_proc_nodes: proc_nodes as f32 / day31_tasks.len() as f32,
        mean_proc_ms: proc_ms,
        r_matrix_days: r_days,
        r_matrix_dom1: r_dom1,
        r_matrix_dom2: r_dom2,
        r_matrix_dom3: r_dom3,
        bwt_domain1_pct: bwt_d1,
        bwt_domain2_pct: bwt_d2,
        bwt_domain3_pct: bwt_d3,
        bwt_recognition_pct: bwt_rec,
        bwt_mean_pct: (bwt_d1 + bwt_d2 + bwt_d3) / 3.0,
        recognition_early_acc_pct: rec_early_acc,
        recognition_final_acc_pct: rec_final_acc,
        invented_programs,
        max_abstraction_level,
        noise_skills_minted,
        quarantine_leaks,
        m67_leaks,
        cbor_v4_reload_parity: cbor_ok,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ---------------------------------------------------------------------------
// PART C — Memory-Native LongMemEval (Oracle & S), LoCoMo, ThoughtIR & Qwen3-4B
// ---------------------------------------------------------------------------

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "and" | "for" | "are" | "but" | "not" | "you" | "all" | "any" | "can" | "had"
            | "her" | "was" | "one" | "our" | "out" | "day" | "get" | "has" | "him" | "his"
            | "how" | "its" | "may" | "new" | "now" | "old" | "see" | "two" | "who" | "boy"
            | "did" | "she" | "use" | "way" | "many" | "then" | "them" | "these" | "some"
            | "would" | "make" | "like" | "time" | "just" | "know" | "take" | "into" | "your"
            | "good" | "could" | "other" | "than" | "that" | "this" | "with" | "have" | "from"
            | "they" | "will" | "what" | "when" | "where" | "which" | "while" | "about" | "after"
            | "also" | "been" | "before" | "being" | "both" | "does" | "doing" | "each" | "even"
            | "here" | "last" | "more" | "most" | "much" | "need" | "only" | "over" | "said"
            | "same" | "such" | "tell" | "their" | "there" | "very" | "were" | "give" | "gave"
            | "going" | "want" | "think" | "really" | "actually" | "something" | "anything"
            | "ever" | "again" | "still" | "back" | "made" | "well" | "sure" | "yeah" | "okay"
            | "thanks" | "thank" | "please" | "user" | "assistant" | "say" | "says" | "told"
            | "ask" | "asked" | "mention" | "mentioned" | "remember"
    )
}

fn singularize_en(tok: &str) -> String {
    if tok.len() >= 5 && tok.ends_with("ies") {
        format!("{}y", &tok[..tok.len() - 3])
    } else if tok.len() >= 5
        && (tok.ends_with("sses") || tok.ends_with("shes") || tok.ends_with("ches"))
    {
        tok[..tok.len() - 2].to_string()
    } else if tok.len() >= 4 && tok.ends_with('s') && !tok.ends_with("ss") {
        tok[..tok.len() - 1].to_string()
    } else {
        tok.to_string()
    }
}

fn extract_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !is_stopword(&cur) {
                let is_num = cur.bytes().all(|b| b.is_ascii_digit());
                if is_num || cur.len() >= 3 {
                    out.push(singularize_en(&cur));
                }
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.len() >= 2 && !is_stopword(&cur) {
        let is_num = cur.bytes().all(|b| b.is_ascii_digit());
        if is_num || cur.len() >= 3 {
            out.push(singularize_en(&cur));
        }
    }
    out
}

fn json_val_to_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

fn answer_token_f1(pred: &str, gold: &str) -> f32 {
    let pt = extract_tokens(pred);
    let gt = extract_tokens(gold);
    if gt.is_empty() {
        let g = gold.trim().to_ascii_lowercase();
        let p = pred.trim().to_ascii_lowercase();
        return if !g.is_empty() && p.contains(&g) { 1.0 } else { 0.0 };
    }
    if pt.is_empty() {
        return 0.0;
    }
    let mut p_counts: HashMap<&str, usize> = HashMap::new();
    for t in &pt {
        *p_counts.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut overlap = 0usize;
    for t in &gt {
        if let Some(c) = p_counts.get_mut(t.as_str()) {
            if *c > 0 {
                *c -= 1;
                overlap += 1;
            }
        }
    }
    if overlap == 0 {
        return 0.0;
    }
    let prec = overlap as f32 / pt.len() as f32;
    let rec = overlap as f32 / gt.len() as f32;
    2.0 * prec * rec / (prec + rec)
}

fn answer_match(pred: &str, gold: &str) -> bool {
    let g_norm = gold.trim().to_ascii_lowercase();
    let p_norm = pred.trim().to_ascii_lowercase();
    if g_norm.is_empty() {
        return false;
    }
    let gt = extract_tokens(gold);
    if gt.len() <= 3 && p_norm.contains(&g_norm) {
        return true;
    }
    answer_token_f1(pred, gold) >= 0.30
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TempPref {
    None,
    Latest,
    Earliest,
}

fn detect_temp_pref(question: &str) -> TempPref {
    let q = question.to_ascii_lowercase();
    if q.contains("currently")
        || q.contains("right now")
        || q.contains("most recent")
        || q.contains("latest")
        || q.contains("now live")
        || q.contains("new ")
        || q.contains("updated")
        || q.contains("switch to")
        || q.contains("moved to")
        || q.contains("changed to")
        || q.contains("last time")
        || q.contains("these days")
    {
        TempPref::Latest
    } else if q.contains("first time")
        || q.contains("originally")
        || q.contains("previously")
        || q.contains("used to")
        || q.contains("before moving")
        || q.contains("before switching")
        || q.contains("earlier")
        || q.contains("earliest")
        || q.contains("initial ")
        || q.contains("started ")
    {
        TempPref::Earliest
    } else {
        TempPref::None
    }
}

fn parse_date_hours(s: &str) -> f64 {
    let nums: Vec<f64> = s
        .split(|c: char| !c.is_ascii_digit())
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<f64>().ok())
        .collect();
    if nums.len() >= 5 && nums[0] >= 2000.0 {
        let (y, mo, d, h, mi) = (nums[0], nums[1], nums[2], nums[3], nums[4]);
        return ((y - 2000.0) * 365.25 + (mo - 1.0) * 30.44 + (d - 1.0)) * 24.0 + h + mi / 60.0;
    }
    let lower = s.to_ascii_lowercase();
    let months = [
        ("jan", 1.0), ("feb", 2.0), ("mar", 3.0), ("apr", 4.0),
        ("may", 5.0), ("jun", 6.0), ("jul", 7.0), ("aug", 8.0),
        ("sep", 9.0), ("oct", 10.0), ("nov", 11.0), ("dec", 12.0),
    ];
    let mo = months
        .iter()
        .find(|(m, _)| lower.contains(m))
        .map(|(_, v)| *v)
        .unwrap_or(1.0);
    if let Some(&y) = nums.iter().find(|&&v| (2000.0..=2100.0).contains(&v)) {
        let d = nums
            .iter()
            .copied()
            .find(|&v| (1.0..=31.0).contains(&v) && v != y)
            .unwrap_or(1.0);
        return ((y - 2000.0) * 365.25 + (mo - 1.0) * 30.44 + (d - 1.0)) * 24.0;
    }
    0.0
}

fn compute_auroc(scores: &[(f32, bool)]) -> f32 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for &(s, is_pos) in scores {
        if is_pos {
            pos.push(s);
        } else {
            neg.push(s);
        }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-7 {
                wins += 0.5;
            }
        }
    }
    (wins / (pos.len() as f64 * neg.len() as f64)) as f32
}

fn lexical_idf_ratio(
    q_tokens: &[String],
    doc_tokens: &HashSet<String>,
    df: &HashMap<&str, usize>,
    n_docs: f32,
    q_idf_denom: f32,
) -> f32 {
    if q_tokens.is_empty() || q_idf_denom <= 0.0 {
        return 0.0;
    }
    let mut hit = 0.0f32;
    let mut seen: HashSet<&str> = HashSet::new();
    for qt in q_tokens {
        if !seen.insert(qt.as_str()) {
            continue;
        }
        if doc_tokens.contains(qt.as_str()) {
            let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
            hit += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
        }
    }
    (hit / q_idf_denom).clamp(0.0, 1.0)
}

fn split_clauses(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '\n' | ';') {
            let seg = text[start..i].trim();
            if seg.chars().count() >= 6 {
                out.push(seg);
            }
            start = i + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if tail.chars().count() >= 6 {
        out.push(tail);
    }
    if out.is_empty() && !text.trim().is_empty() {
        out.push(text.trim());
    }
    out
}

#[derive(Clone)]
struct ExtractedClaim {
    subject_key: String,
    facet: String,
    value_key: String,
    rel_kind: SemanticRelationKind,
    context_stems: Vec<String>,
}

fn extract_declarative_claims(clause: &str) -> Vec<ExtractedClaim> {
    let mut claims = Vec::new();
    let words: Vec<String> = clause
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() < 4 || words.len() > 36 {
        return claims;
    }

    const SLOT_PATTERNS: &[(&[&str], SemanticRelationKind, &str)] = &[
        (&["moved", "to"], SemanticRelationKind::LocatedIn, "residence"),
        (&["live", "in"], SemanticRelationKind::LocatedIn, "residence"),
        (&["living", "in"], SemanticRelationKind::LocatedIn, "residence"),
        (&["located", "in"], SemanticRelationKind::LocatedIn, "residence"),
        (&["relocated", "to"], SemanticRelationKind::LocatedIn, "residence"),
        (&["work", "at"], SemanticRelationKind::PartOf, "workplace"),
        (&["working", "at"], SemanticRelationKind::PartOf, "workplace"),
        (&["work", "for"], SemanticRelationKind::PartOf, "workplace"),
        (&["employed", "at"], SemanticRelationKind::PartOf, "workplace"),
        (&["joined"], SemanticRelationKind::PartOf, "workplace"),
        (&["switched", "to"], SemanticRelationKind::UsedFor, ""),
        (&["switched", "from"], SemanticRelationKind::UsedFor, ""),
        (&["now", "use"], SemanticRelationKind::UsedFor, ""),
        (&["started", "using"], SemanticRelationKind::UsedFor, ""),
        (&["changed", "to"], SemanticRelationKind::HasProperty, ""),
        (&["changed", "my"], SemanticRelationKind::HasProperty, ""),
        (&["updated", "my"], SemanticRelationKind::HasProperty, ""),
        (&["upgraded", "to"], SemanticRelationKind::HasProperty, ""),
        (&["bought"], SemanticRelationKind::HasProperty, ""),
        (&["got", "a"], SemanticRelationKind::HasProperty, ""),
        (&["now", "is"], SemanticRelationKind::HasProperty, ""),
        (&["is", "now"], SemanticRelationKind::HasProperty, ""),
        (&["are", "now"], SemanticRelationKind::HasProperty, ""),
        (&["favorite", "is"], SemanticRelationKind::HasProperty, ""),
    ];

    let all_ctx_stems: Vec<String> = extract_stemmed_tokens(clause)
        .into_iter()
        .take(10)
        .collect();

    for &(pat, rel_kind, fixed_facet) in SLOT_PATTERNS {
        if pat.len() >= words.len() {
            continue;
        }
        for pos in 1..=(words.len() - pat.len()) {
            if pat.iter().enumerate().all(|(k, p)| words[pos + k] == *p) {
                let win_start = pos.saturating_sub(3);
                let has_first_person = words[win_start..pos]
                    .iter()
                    .any(|w| matches!(w.as_str(), "i" | "we" | "my" | "our" | "i'm" | "i've" | "we're" | "we've"));
                let subj_key = if has_first_person {
                    "speaker".to_string()
                } else {
                    words[..pos]
                        .iter()
                        .rev()
                        .find(|w| {
                            w.len() >= 2
                                && !matches!(
                                    w.as_str(),
                                    "the" | "and" | "but" | "just" | "also" | "so" | "actually"
                                        | "recently" | "well" | "hey" | "update" | "now"
                                )
                        })
                        .map(|s| stem_en_lite(s))
                        .unwrap_or_else(|| "speaker".to_string())
                };
                let raw_tail: Vec<String> = words[pos + pat.len()..]
                    .iter()
                    .take(5)
                    .filter(|w| !is_stopword(w) && w.len() >= 2)
                    .map(|w| stem_en_lite(w))
                    .collect();
                if raw_tail.is_empty() {
                    break;
                }
                let facet = if !fixed_facet.is_empty() {
                    fixed_facet.to_string()
                } else if matches!(pat, ["changed", "my"] | ["updated", "my"]) {
                    raw_tail[0].clone()
                } else if let Some(my_pos) = words[..pos].iter().rposition(|w| matches!(w.as_str(), "my" | "our")) {
                    words[my_pos + 1..pos]
                        .iter()
                        .rev()
                        .find(|w| !is_stopword(w) && w.len() >= 3)
                        .map(|w| stem_en_lite(w))
                        .unwrap_or_else(|| raw_tail[0].clone())
                } else {
                    // Derive attribute facet from the head noun rather than collapsing onto one bucket.
                    raw_tail[0].clone()
                };
                let value_key = if matches!(pat, ["changed", "my"] | ["updated", "my"]) && raw_tail.len() >= 2 {
                    raw_tail[1].clone()
                } else {
                    raw_tail[0].clone()
                };
                claims.push(ExtractedClaim {
                    subject_key: subj_key,
                    facet,
                    value_key,
                    rel_kind,
                    context_stems: all_ctx_stems.clone(),
                });
                break;
            }
        }
    }
    claims
}

fn has_update_cue(text: &str) -> bool {
    let l = text.to_ascii_lowercase();
    l.contains("actually")
        || l.contains("updated")
        || l.contains("switched")
        || l.contains("changed")
        || l.contains("moved to")
        || l.contains("no longer")
        || l.contains("instead of")
        || l.contains("used to")
        || l.contains("anymore")
        || l.contains("recently")
        || l.contains("just got")
        || l.contains("now i ")
        || l.contains("i now ")
        || l.contains("we now ")
        || l.contains("now we ")
        || l.contains("new ")
        || l.contains("started ")
        || l.contains("stopped ")
        || l.contains("quit ")
        || l.contains("upgraded")
        || l.contains("replaced")
        || l.contains("renamed")
        || l.contains("promoted")
        || l.contains("sold ")
}

fn is_numeric_question(question: &str) -> bool {
    let ql = question.to_ascii_lowercase();
    ql.starts_with("how many")
        || ql.starts_with("how much")
        || ql.contains("how old")
        || ql.contains("how long")
        || ql.contains("how often")
}

fn strip_turn_header(turn: &str) -> (Option<&str>, &str) {
    let trimmed = turn.trim();
    let (date_opt, rest) = if let Some(after_open) = trimmed.strip_prefix('[') {
        if let Some(close) = after_open.find(']') {
            let raw_date = after_open[..close].trim();
            let date_only = raw_date
                .find(" on ")
                .map(|i| raw_date[i + 4..].trim())
                .unwrap_or(raw_date);
            let body_after_bracket = after_open[close + 1..].trim_start();
            (
                (!date_only.is_empty()).then_some(date_only),
                body_after_bracket,
            )
        } else {
            (None, trimmed)
        }
    } else {
        (None, trimmed)
    };
    let body = if let Some(colon) = rest.find(':') {
        let prefix = rest[..colon].trim();
        let word_count = prefix.split_whitespace().count();
        if !prefix.is_empty()
            && word_count <= 3
            && prefix
                .chars()
                .all(|c| c.is_alphanumeric() || c.is_whitespace() || c == '\'' || c == '-')
        {
            rest[colon + 1..].trim_start()
        } else {
            rest
        }
    } else {
        rest
    };
    (date_opt, body)
}

fn is_non_content_relation_token(tok: &str) -> bool {
    matches!(tok, "near" | "first" | "since" | "didn" | "56")
        || tok.len() < 2
        || tok.bytes().all(|b| b.is_ascii_digit())
}

fn is_when_question(question: &str) -> bool {
    let ql = question.to_ascii_lowercase();
    ql.starts_with("when ")
        || ql.contains("what date")
        || ql.contains("what year")
        || ql.contains("which month")
}

struct MemoryReadOnlyResolver<'a> {
    mem: &'a AssociativeMemory,
}

impl<'a> ConceptUnfoldResolver for MemoryReadOnlyResolver<'a> {
    fn listener_known_surface(
        &self,
        id: ConceptId,
        lang: &LanguageTag,
        _listener: Option<ConceptId>,
    ) -> Option<String> {
        let lbl = self.mem.label_for(id, lang);
        if lbl.is_empty() || lbl.starts_with("unnamed") {
            None
        } else {
            Some(lbl)
        }
    }

    fn concept_definition(
        &self,
        _id: ConceptId,
        _lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition> {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_grounded_thought_ir_answer(
    mem: &AssociativeMemory,
    lang: &LanguageTag,
    question: &str,
    winning_texts: &[&str],
    pred_abstain: bool,
    uncertainty: f32,
    confidence: f32,
    epoch: u64,
) -> (ThoughtIR, String) {
    if pred_abstain {
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Abstain,
            target_lang: lang.clone(),
            listener_id: None,
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: uncertainty.clamp(0.0, 1.0),
                gap: Some("insufficient_grounded_evidence".to_string()),
            }],
            verbatim_spans: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch,
        };
        return (ir, String::new());
    }

    let q_toks: HashSet<String> = extract_tokens(question).into_iter().collect();
    let num_q = is_numeric_question(question);
    let when_q = is_when_question(question);
    let ql = question.to_ascii_lowercase();
    let where_q = ql.starts_with("where ");

    let mut best_clause = winning_texts
        .first()
        .map(|&t| strip_turn_header(t).1)
        .unwrap_or("");
    let mut best_date: Option<&str> = winning_texts.first().and_then(|&t| strip_turn_header(t).0);
    let mut best_score = f32::NEG_INFINITY;
    for (ti, &turn_text) in winning_texts.iter().take(2).enumerate() {
        let rank_bonus = if ti == 0 { 0.35 } else { 0.0 };
        let (date_opt, body_text) = strip_turn_header(turn_text);
        for clause in split_clauses(body_text) {
            let c_toks = extract_tokens(clause);
            if c_toks.is_empty() {
                continue;
            }
            let overlap = c_toks.iter().filter(|t| q_toks.contains(t.as_str())).count() as f32;
            let novel = c_toks.iter().filter(|t| !q_toks.contains(t.as_str())).count() as f32;
            let has_digit = clause.bytes().any(|b| b.is_ascii_digit());
            let mut sc = overlap * 1.4 + novel.min(6.0) * 0.15 + rank_bonus;
            if num_q && has_digit {
                sc += 1.6;
            }
            if when_q && (has_digit || parse_date_hours(clause) > 0.0) {
                sc += 1.6;
            }
            if where_q {
                let cl = clause.to_ascii_lowercase();
                if cl.contains(" in ") || cl.contains(" at ") || cl.contains(" to ") {
                    sc += 0.6;
                }
            }
            if sc > best_score {
                best_score = sc;
                best_clause = clause;
                best_date = date_opt;
            }
        }
    }

    const SPAN_BUDGET: usize = 16;
    let raw_words: Vec<&str> = best_clause.split_whitespace().collect();
    let mut span_text: String = if raw_words.len() <= SPAN_BUDGET {
        raw_words.join(" ")
    } else {
        let mut best_start = 0usize;
        let mut best_win_sc = f32::NEG_INFINITY;
        for start in 0..=(raw_words.len() - SPAN_BUDGET) {
            let win = &raw_words[start..start + SPAN_BUDGET];
            let mut wsc = 0.0f32;
            for w in win {
                let cleaned = w
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase();
                let sing = singularize_en(&cleaned);
                let has_d = w.bytes().any(|b| b.is_ascii_digit());
                if num_q && has_d {
                    wsc += 2.2;
                } else if when_q && (has_d || parse_date_hours(w) > 0.0) {
                    wsc += 1.6;
                }
                if !cleaned.is_empty() && !is_stopword(&cleaned) && !q_toks.contains(&sing) {
                    wsc += 0.65;
                } else if q_toks.contains(&sing) {
                    wsc += 0.35;
                }
            }
            if wsc > best_win_sc {
                best_win_sc = wsc;
                best_start = start;
            }
        }
        raw_words[best_start..best_start + SPAN_BUDGET].join(" ")
    };
    if when_q {
        let has_explicit_date =
            span_text.bytes().any(|b| b.is_ascii_digit()) || parse_date_hours(&span_text) > 0.0;
        if !has_explicit_date {
            if let Some(d) = best_date {
                span_text = format!("{span_text} ({d})");
            }
        }
    }

    let mut subj_opt: Option<(ConceptId, String)> = None;
    let mut obj_opt: Option<(ConceptId, String)> = None;
    let mut extra_nodes: Vec<ThoughtNode> = Vec::new();
    for tok in extract_tokens(&span_text) {
        if is_non_content_relation_token(&tok) {
            continue;
        }
        if let Some(&(cid, _)) = mem.resolve_lexeme(lang, &tok).first() {
            let canon = mem.canonical_id(cid);
            if q_toks.contains(&tok) && subj_opt.is_none() {
                subj_opt = Some((canon, tok));
            } else if !q_toks.contains(&tok) && obj_opt.is_none() {
                obj_opt = Some((canon, tok));
            } else if extra_nodes.len() < 4 {
                extra_nodes.push(ThoughtNode::NamedConcept {
                    id: canon,
                    surface: tok,
                });
            }
        }
    }

    let pred_rel = if where_q {
        SemanticRelationKind::LocatedIn
    } else if when_q {
        SemanticRelationKind::PartOf
    } else {
        SemanticRelationKind::HasProperty
    };

    // Relation-first check for first-person questions ("Where do I live now?") matching active
    // non-retracted speaker relations inside AssociativeMemory (`R-314`).
    let q_words_lc: Vec<&str> = question.split_whitespace().collect();
    let has_first_person_q = q_words_lc.iter().any(|w| {
        let c = w.trim_matches(|ch: char| !ch.is_alphanumeric()).to_ascii_lowercase();
        matches!(c.as_str(), "i" | "my" | "me" | "we" | "our")
    });
    let mut speaker_prop_node: Option<ThoughtNode> = None;
    let mut preferred_span_override: Option<String> = None;
    if has_first_person_q {
        if let Some(&(spk_cid, _)) = mem.resolve_lexeme(lang, "speaker").first() {
            let spk_canon = mem.canonical_id(spk_cid);
            let win_lower = winning_texts.join(" ").to_ascii_lowercase();
            if let Some((_, tgt_cid, _)) = mem
                .relations_for(spk_canon)
                .into_iter()
                .filter(|&(k, _, _)| k == pred_rel)
                .find(|&(_, t, _)| {
                    let lbl = mem.label_for(t, lang).to_ascii_lowercase();
                    !lbl.is_empty() && !lbl.starts_with("unnamed") && win_lower.contains(&lbl)
                })
            {
                let tgt_lbl = mem.label_for(tgt_cid, lang);
                let tgt_lbl_lc = tgt_lbl.to_ascii_lowercase();
                for &wt in winning_texts.iter().take(2) {
                    for cl in split_clauses(wt) {
                        if cl.to_ascii_lowercase().contains(&tgt_lbl_lc) {
                            preferred_span_override = Some(
                                cl.split_whitespace()
                                    .take(SPAN_BUDGET)
                                    .collect::<Vec<_>>()
                                    .join(" "),
                            );
                            break;
                        }
                    }
                    if preferred_span_override.is_some() {
                        break;
                    }
                }
                speaker_prop_node = Some(ThoughtNode::Proposition {
                    predicate: spk_canon,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: spk_canon,
                        surface: "speaker".to_string(),
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: tgt_cid,
                        surface: tgt_lbl,
                    }),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            }
        }
    }

    let final_span_text = preferred_span_override.unwrap_or(span_text);
    let mut prop_node: Option<ThoughtNode> = speaker_prop_node;
    if prop_node.is_none() {
        if let Some((subj_cid, _)) = subj_opt {
            let resolver = MemoryReadOnlyResolver { mem };
            let subj_unfold = unfold_concept_for_listener(subj_cid, lang, None, &resolver, 2);
            if let Some((_, tgt_cid, _)) = mem
                .relations_for(subj_cid)
                .into_iter()
                .find(|&(k, _, _)| k == pred_rel)
            {
                let tgt_unfold = unfold_concept_for_listener(tgt_cid, lang, None, &resolver, 2);
                prop_node = Some(ThoughtNode::Proposition {
                    predicate: subj_cid,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(subj_unfold),
                    object: Box::new(tgt_unfold),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            } else if let Some((obj_cid, _)) = obj_opt {
                let obj_unfold = unfold_concept_for_listener(obj_cid, lang, None, &resolver, 2);
                prop_node = Some(ThoughtNode::Proposition {
                    predicate: subj_cid,
                    predicate_label: pred_rel.label_en().to_string(),
                    subject: Box::new(subj_unfold),
                    object: Box::new(obj_unfold),
                    polarity: true,
                    confidence: confidence.clamp(0.0, 1.0),
                });
            }
        }
    }

    let nodes = if let Some(pn) = prop_node {
        vec![pn]
    } else if !extra_nodes.is_empty() {
        vec![ThoughtNode::Sequence(extra_nodes)]
    } else if let Some((cid, surf)) = obj_opt.or(subj_opt) {
        vec![ThoughtNode::NamedConcept {
            id: cid,
            surface: surf,
        }]
    } else {
        vec![ThoughtNode::EpistemicState {
            known: true,
            uncertainty: (1.0 - confidence).clamp(0.0, 1.0),
            gap: None,
        }]
    };

    let ir = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act: ThoughtSpeechAct::Answer,
        target_lang: lang.clone(),
        listener_id: None,
        nodes,
        verbatim_spans: vec![final_span_text.clone()],
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: Some(true),
        epoch,
    };
    (ir, final_span_text)
}

fn thought_ir_answer_text(ir: &ThoughtIR) -> String {
    if ir.speech_act == ThoughtSpeechAct::Abstain {
        String::new()
    } else {
        ir.verbatim_spans.join(" ")
    }
}

type SlotLatestKey = (String, SemanticRelationKind, String);
type SlotLatestEntry = (usize, f64, String, Vec<String>);

struct NativeConversationMemory {
    mem: AssociativeMemory,
    tok_to_cid: HashMap<String, ConceptId>,
    slot_latest_turn: HashMap<SlotLatestKey, SlotLatestEntry>,
    superseded_turn_by: HashMap<usize, (usize, f64)>,
}

impl NativeConversationMemory {
    fn new(tmp_archive: &Path) -> Self {
        let mut mem = AssociativeMemory::new(PART_C_DIM);
        mem.set_max_episodes(PART_C_HOT_RING_CAP);
        mem.set_episodic_compression_enabled(true);
        let _ = fs::write(tmp_archive, []);
        mem.set_cold_archive_path(Some(tmp_archive.to_path_buf()));
        Self {
            mem,
            tok_to_cid: HashMap::new(),
            slot_latest_turn: HashMap::new(),
            superseded_turn_by: HashMap::new(),
        }
    }

    fn latest_successor(&self, mut ti: usize) -> Option<(usize, f64)> {
        let mut latest = None;
        for _ in 0..8 {
            if let Some(&(next_ti, next_ts)) = self.superseded_turn_by.get(&ti) {
                if next_ti == ti {
                    break;
                }
                latest = Some((next_ti, next_ts));
                ti = next_ti;
            } else {
                break;
            }
        }
        latest
    }

    fn intern(&mut self, tok: &str, lang: &LanguageTag) -> ConceptId {
        if let Some(&cid) = self.tok_to_cid.get(tok) {
            return cid;
        }
        let emb = hash_tokens_vec(&[tok.to_string()], PART_C_DIM);
        let cid = self
            .mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                emb,
                None,
                1,
            )
            .unwrap_or(ConceptId(1));
        self.mem.bind_lexeme_hebbian(tok, lang.clone(), cid, 1.0);
        self.mem.set_canonical_label(cid, lang.clone(), tok);
        self.tok_to_cid.insert(tok.to_string(), cid);
        cid
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_turn(
        &mut self,
        turn_idx: usize,
        is_user: bool,
        text: &str,
        ts_hours: f64,
        tokens: &HashSet<String>,
        df: &HashMap<&str, usize>,
        prev_top_cids: &[ConceptId],
        speaker_opt: Option<&str>,
        lang: &LanguageTag,
    ) -> Vec<ConceptId> {
        let mut active_pairs: Vec<(ConceptId, f32)> = Vec::with_capacity(tokens.len().min(37));
        if let Some(spk) = speaker_opt {
            if !spk.is_empty() {
                let scid = self.intern(spk, lang);
                active_pairs.push((scid, 0.75));
            }
        }
        let mut sorted_toks: Vec<(&String, usize)> = tokens
            .iter()
            .map(|t| (t, df.get(t.as_str()).copied().unwrap_or(1)))
            .collect();
        sorted_toks.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        for (tok, d) in sorted_toks.into_iter().take(36) {
            let cid = self.intern(tok, lang);
            let idf_w = 1.0 + 1.0 / (1.0 + (d as f32) * 0.25);
            active_pairs.push((cid, idf_w));
        }

        let top_cids: Vec<ConceptId> = active_pairs.iter().take(8).map(|&(c, _)| c).collect();
        for i in 0..top_cids.len() {
            for j in (i + 1)..top_cids.len() {
                self.mem.add_synapse(top_cids[i], top_cids[j], 0.35);
            }
        }
        for &pc in prev_top_cids.iter().take(2) {
            if let Some(&fc) = top_cids.first() {
                if pc != fc {
                    self.mem.add_synapse(pc, fc, 0.20);
                }
            }
        }

        if is_user {
            let clause_lower = text.to_ascii_lowercase();
            for clause in split_clauses(text) {
                for claim in extract_declarative_claims(clause) {
                    let subj_cid = self.intern(&claim.subject_key, lang);
                    let val_cid = self.intern(&claim.value_key, lang);
                    let key = (claim.subject_key, claim.rel_kind, claim.facet.clone());
                    let is_functional_slot = matches!(
                        claim.rel_kind,
                        SemanticRelationKind::LocatedIn | SemanticRelationKind::PartOf
                    );
                    if let Some((old_ti, old_ts, old_val, old_ctx)) =
                        self.slot_latest_turn.get(&key).cloned()
                    {
                        let refs_old = clause_lower.contains(&format!("from {old_val}"))
                            || clause_lower.contains(&format!("instead of {old_val}"));
                        let shared_ctx = claim
                            .context_stems
                            .iter()
                            .any(|s| s != &claim.value_key && s != &old_val && old_ctx.contains(s));
                        if old_val != claim.value_key
                            && ts_hours > old_ts + 0.25
                            && (is_functional_slot || refs_old || shared_ctx)
                        {
                            let _ = self.mem.supersede_relation_with_source(
                                subj_cid,
                                claim.rel_kind,
                                val_cid,
                                0.85,
                                (turn_idx + 1) as u64,
                                RelationSource::HumanDirect,
                            );
                            self.superseded_turn_by.insert(old_ti, (turn_idx, ts_hours));
                            self.slot_latest_turn
                                .insert(key, (turn_idx, ts_hours, claim.value_key, claim.context_stems));
                        }
                    } else {
                        self.mem.learn_relation_with_source(
                            subj_cid,
                            claim.rel_kind,
                            val_cid,
                            0.85,
                            (turn_idx + 1) as u64,
                            RelationSource::HumanDirect,
                        );
                        self.slot_latest_turn
                            .insert(key, (turn_idx, ts_hours, claim.value_key, claim.context_stems));
                    }
                }
            }
        }

        let ctx_vec = hash_tokens_iter(tokens.iter().map(String::as_str), PART_C_DIM);
        let ts_secs = (ts_hours.max(0.0) * 3600.0) as u64;
        self.mem
            .store_episodic_trace_with_modalities_and_timestamp(
                ctx_vec,
                active_pairs,
                if is_user { 0.45 } else { 0.20 },
                (turn_idx + 1) as u64,
                vec![ModalityId::text()],
                ts_secs,
            );
        top_cids
    }

    fn maybe_compress_sleep(&mut self) {
        let _ = self.mem.compress_evicted_episodes_in_sleep();
    }

    fn retrieve_weighted(
        &self,
        q_tokens: &[String],
        df: &HashMap<&str, usize>,
        n_docs: f32,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        let mut seed_pairs: Vec<(ConceptId, f32)> = Vec::new();
        let mut q_weighted_toks: Vec<(String, f32)> = Vec::new();
        for qt in q_tokens {
            if let Some(&cid) = self.tok_to_cid.get(qt) {
                let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
                let idf = ((n_docs + 1.0) / (d + 1.0)).ln().max(0.25);
                seed_pairs.push((cid, idf));
                q_weighted_toks.push((qt.clone(), idf));
            }
        }
        if seed_pairs.is_empty() {
            return Vec::new();
        }
        let spread = self
            .mem
            .spread_associative_concepts(&seed_pairs, 2, 0.45, 36);
        let mut weighted_cids: Vec<(ConceptId, f32)> =
            Vec::with_capacity(seed_pairs.len() + spread.len());
        let seed_set: HashSet<ConceptId> = seed_pairs.iter().map(|&(c, _)| c).collect();
        for &(c, w) in &seed_pairs {
            weighted_cids.push((c, w.max(0.5)));
        }
        for (c, w) in spread {
            if !seed_set.contains(&c) {
                weighted_cids.push((c, (w * 0.25).min(0.45)));
            }
        }
        let q_vec = hash_weighted_tokens_vec(&q_weighted_toks, PART_C_DIM);
        self.mem
            .search_episodes_hierarchical_weighted(&q_vec, &weighted_cids, top_k, 24)
            .into_iter()
            .filter_map(|(ep, sc)| {
                let idx = ep.origin_epoch.checked_sub(1)? as usize;
                Some((idx, sc))
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct LmeTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

#[derive(Deserialize)]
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
    Pillar2bFull,
}

impl PartCArm {
    fn label(self) -> &'static str {
        match self {
            Self::LexicalBm25 => "lexical_bm25_only",
            Self::Step0Multiview => "step0_multiview_baseline",
            Self::Pillar2bFull => "neuroaxis_pillar2b_full",
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_selective_uncertainty(
    q_tokens: &[String],
    df: &HashMap<&str, usize>,
    n_docs: f32,
    top_turn_tokens: &HashSet<String>,
    second_turn_tokens: Option<&HashSet<String>>,
    top1_ev: f32,
    median_bg_ev: f32,
    speaker_mismatch_penalty: f32,
) -> f32 {
    if q_tokens.is_empty() {
        return 1.0;
    }
    let mut unique_q: Vec<(&str, f32)> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut oov_cnt = 0usize;
    for qt in q_tokens {
        if !seen.insert(qt.as_str()) {
            continue;
        }
        let d = df.get(qt.as_str()).copied().unwrap_or(0);
        if d == 0 {
            oov_cnt += 1;
        }
        let idf = ((n_docs + 1.0) / (d as f32 + 1.0)).ln().max(0.2);
        unique_q.push((qt.as_str(), idf));
    }
    let oov_ratio = oov_cnt as f32 / unique_q.len().max(1) as f32;

    unique_q.sort_by(|a, b| b.1.total_cmp(&a.1));
    let rare_k = unique_q.len().div_ceil(2).max(1);
    let rare_slice = &unique_q[..rare_k];
    let rare_idf_sum: f32 = rare_slice.iter().map(|&(_, idf)| idf).sum::<f32>().max(1e-6);
    let rare_hit1: f32 = rare_slice
        .iter()
        .filter(|&&(t, _)| top_turn_tokens.contains(t))
        .map(|&(_, idf)| idf)
        .sum();
    let rare_cov1 = (rare_hit1 / rare_idf_sum).clamp(0.0, 1.0);
    let rare_cov12 = if let Some(t2) = second_turn_tokens {
        let hit12: f32 = rare_slice
            .iter()
            .filter(|&&(t, _)| top_turn_tokens.contains(t) || t2.contains(t))
            .map(|&(_, idf)| idf)
            .sum();
        (hit12 / rare_idf_sum).clamp(0.0, 1.0)
    } else {
        rare_cov1
    };

    let margin = (top1_ev - median_bg_ev).max(0.0);
    let margin_def = (1.0 - (margin / 0.35)).clamp(0.0, 1.0);

    let unc = 0.34 * (1.0 - rare_cov1)
        + 0.14 * (1.0 - rare_cov12)
        + 0.24 * oov_ratio
        + 0.14 * margin_def
        + 0.14 * (1.0 - top1_ev.clamp(0.0, 1.0))
        + speaker_mismatch_penalty;
    unc.clamp(0.0, 1.0)
}

fn load_lme_items(path: &Path) -> Result<Vec<LmeItem>, WorkspaceError> {
    let f = fs::File::open(path)
        .map_err(|e| WorkspaceError::Store(format!("open {}: {e}", path.display())))?;
    let reader = BufReader::new(f);
    serde_json::from_reader(reader)
        .map_err(|e| WorkspaceError::Store(format!("parse {}: {e}", path.display())))
}

#[derive(Deserialize)]
struct LmeItemMeta {
    question_id: String,
    question_type: String,
}

fn stream_json_seq<T, F>(path: &Path, mut cb: F) -> Result<(), WorkspaceError>
where
    T: for<'de> Deserialize<'de>,
    F: FnMut(usize, T),
{
    struct SeqVisitor<'a, U, G> {
        cb: &'a mut G,
        _marker: std::marker::PhantomData<U>,
    }
    impl<'de, U, G> serde::de::Visitor<'de> for SeqVisitor<'_, U, G>
    where
        U: Deserialize<'de>,
        G: FnMut(usize, U),
    {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON array")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            let mut idx = 0usize;
            while let Some(item) = seq.next_element::<U>()? {
                (self.cb)(idx, item);
                idx += 1;
            }
            Ok(())
        }
    }
    struct Seed<'a, U, G> {
        cb: &'a mut G,
        _marker: std::marker::PhantomData<U>,
    }
    impl<'de, U, G> serde::de::DeserializeSeed<'de> for Seed<'_, U, G>
    where
        U: Deserialize<'de>,
        G: FnMut(usize, U),
    {
        type Value = ();
        fn deserialize<D: serde::de::Deserializer<'de>>(self, de: D) -> Result<(), D::Error> {
            de.deserialize_seq(SeqVisitor {
                cb: self.cb,
                _marker: std::marker::PhantomData,
            })
        }
    }

    let f = fs::File::open(path)
        .map_err(|e| WorkspaceError::Store(format!("open {}: {e}", path.display())))?;
    let reader = BufReader::new(f);
    let mut de = serde_json::Deserializer::from_reader(reader);
    serde::de::DeserializeSeed::deserialize(
        Seed::<T, F> {
            cb: &mut cb,
            _marker: std::marker::PhantomData,
        },
        &mut de,
    )
    .map_err(|e| WorkspaceError::Store(format!("stream {}: {e}", path.display())))
}

struct Lme2bAcc {
    split_name: String,
    arm: PartCArm,
    answerable_count: usize,
    abstention_count: usize,
    r5_hits: usize,
    ans5_hits: usize,
    ku_total: usize,
    ku_hits: usize,
    tr_total: usize,
    tr_hits: usize,
    abs_correct: usize,
    ans_non_abs: usize,
    f1_sum: f32,
    match_hits: usize,
    raw_id_leaks: usize,
    chapters_total: usize,
    evicted_total: usize,
    auroc_pairs: Vec<(f32, bool)>,
    elapsed_ms: f64,
}

impl Lme2bAcc {
    fn new(split_name: &str, arm: PartCArm) -> Self {
        Self {
            split_name: split_name.to_string(),
            arm,
            answerable_count: 0,
            abstention_count: 0,
            r5_hits: 0,
            ans5_hits: 0,
            ku_total: 0,
            ku_hits: 0,
            tr_total: 0,
            tr_hits: 0,
            abs_correct: 0,
            ans_non_abs: 0,
            f1_sum: 0.0,
            match_hits: 0,
            raw_id_leaks: 0,
            chapters_total: 0,
            evicted_total: 0,
            auroc_pairs: Vec::new(),
            elapsed_ms: 0.0,
        }
    }

    fn finish(self) -> Lme2bArmReport {
        let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
        let abs_r = pct(self.abs_correct, self.abstention_count);
        let ans_r = pct(self.ans_non_abs, self.answerable_count);
        Lme2bArmReport {
            split: self.split_name,
            arm: self.arm.label().to_string(),
            total_items: self.answerable_count + self.abstention_count,
            answerable_items: self.answerable_count,
            abstention_items: self.abstention_count,
            recall_at_5_pct: pct(self.r5_hits, self.answerable_count),
            ans_in_top5_pct: pct(self.ans5_hits, self.answerable_count),
            knowledge_update_pct: pct(self.ku_hits, self.ku_total),
            temporal_reasoning_pct: pct(self.tr_hits, self.tr_total),
            abstention_pct: abs_r,
            balanced_abstention_pct: 0.5 * (abs_r + ans_r),
            abstention_auroc: compute_auroc(&self.auroc_pairs),
            thought_ir_ans_f1_pct: if self.answerable_count > 0 {
                100.0 * self.f1_sum / self.answerable_count as f32
            } else {
                0.0
            },
            thought_ir_ans_match_pct: pct(self.match_hits, self.answerable_count),
            chapters_total: self.chapters_total,
            evicted_total: self.evicted_total,
            thought_ir_raw_id_leaks: self.raw_id_leaks,
            elapsed_ms: self.elapsed_ms,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_lme2b_item(
    acc: &mut Lme2bAcc,
    pos_in_run: usize,
    eval_pos: usize,
    item: &LmeItem,
    distractor_pool: &[(usize, f64, &Vec<LmeTurn>)],
    live_mem: Option<&AssociativeMemory>,
    archive_path: &Path,
    samples: &mut Vec<String>,
) {
    let t_item = Instant::now();
    let en = LanguageTag::en();
    let arm = acc.arm;
    let is_oracle = acc.split_name == "oracle";
    let is_abs = item.question_id.ends_with("_abs");
    let answer_str = json_val_to_str(&item.answer);
    let ans_tokens = extract_tokens(&answer_str);

    struct Cand<'a> {
        is_user: bool,
        text: &'a str,
        doc_date: Option<CalendarDate>,
        ts_hours: f64,
        is_gt: bool,
        tokens: HashSet<String>,
        stemmed: HashSet<String>,
    }
    let mut turns: Vec<Cand<'_>> = Vec::new();
    for (si, sess) in item.haystack_sessions.iter().enumerate() {
        let d_opt = item.haystack_dates.get(si).map(String::as_str);
        let ts = d_opt.map(parse_date_hours).unwrap_or(si as f64);
        let doc_date = d_opt.and_then(parse_calendar_date);
        for turn in sess {
            let tokens: HashSet<String> = extract_tokens(&turn.content).into_iter().collect();
            let stemmed: HashSet<String> = if arm == PartCArm::Pillar2bFull {
                extract_stemmed_tokens(&turn.content).into_iter().collect()
            } else {
                HashSet::new()
            };
            turns.push(Cand {
                is_user: turn.role.eq_ignore_ascii_case("user"),
                text: &turn.content,
                doc_date,
                ts_hours: ts,
                is_gt: turn.has_answer.unwrap_or(false),
                tokens,
                stemmed,
            });
        }
    }
    if is_oracle && !distractor_pool.is_empty() {
        let mut picked = 0usize;
        let mut probe = (eval_pos.wrapping_mul(131) + 17) % distractor_pool.len();
        let mut attempts = 0usize;
        while picked < 12 && attempts < distractor_pool.len() {
            let (owner, ts, sess) = distractor_pool[probe];
            if owner != eval_pos {
                for turn in sess.iter().take(6) {
                    let tokens: HashSet<String> =
                        extract_tokens(&turn.content).into_iter().collect();
                    let stemmed: HashSet<String> = if arm == PartCArm::Pillar2bFull {
                        extract_stemmed_tokens(&turn.content).into_iter().collect()
                    } else {
                        HashSet::new()
                    };
                    turns.push(Cand {
                        is_user: turn.role.eq_ignore_ascii_case("user"),
                        text: &turn.content,
                        doc_date: None,
                        ts_hours: ts,
                        is_gt: false,
                        tokens,
                        stemmed,
                    });
                }
                picked += 1;
            }
            probe = (probe + 37) % distractor_pool.len();
            attempts += 1;
        }
    }
    if turns.is_empty() {
        acc.elapsed_ms += t_item.elapsed().as_secs_f64() * 1000.0;
        return;
    }

    let mut df: HashMap<&str, usize> = HashMap::new();
    let mut df_stemmed: HashMap<String, usize> = HashMap::new();
    for t in &turns {
        for tok in &t.tokens {
            *df.entry(tok.as_str()).or_insert(0) += 1;
        }
        if arm == PartCArm::Pillar2bFull {
            for st in &t.stemmed {
                *df_stemmed.entry(st.clone()).or_insert(0) += 1;
            }
        }
    }
    let n_docs = turns.len() as f32;
    let q_tokens = extract_tokens(&item.question);
    let q_stemmed = if arm == PartCArm::Pillar2bFull {
        extract_stemmed_tokens(&item.question)
    } else {
        Vec::new()
    };
    let df_stemmed_ref: HashMap<&str, usize> = if arm == PartCArm::Pillar2bFull {
        df_stemmed.iter().map(|(k, &v)| (k.as_str(), v)).collect()
    } else {
        HashMap::new()
    };
    let temp_pref = detect_temp_pref(&item.question);

    let mut q_idf_total = 0.0f32;
    for qt in &q_tokens {
        let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
        q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
    }
    let q_idf_denom = q_idf_total.max(1.0);

    let mut q_stem_idf_total = 0.0f32;
    if arm == PartCArm::Pillar2bFull {
        for qt in &q_stemmed {
            let d = df_stemmed_ref.get(qt.as_str()).copied().unwrap_or(0) as f32;
            q_stem_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
        }
    }
    let q_stem_idf_denom = q_stem_idf_total.max(1.0);

    let lex_ratios: Vec<f32> = turns
        .iter()
        .map(|t| {
            if arm == PartCArm::Pillar2bFull {
                let raw_l = lexical_idf_ratio(&q_tokens, &t.tokens, &df, n_docs, q_idf_denom);
                let stem_l =
                    lexical_idf_ratio(&q_stemmed, &t.stemmed, &df_stemmed_ref, n_docs, q_stem_idf_denom);
                raw_l.max(stem_l * 0.96)
            } else {
                lexical_idf_ratio(&q_tokens, &t.tokens, &df, n_docs, q_idf_denom)
            }
        })
        .collect();

    // Memory-native ingestion for Pillar2bFull ONLY (real EpisodicChapter + ColdEpisodeArchive).
    let native_mem_opt = if arm == PartCArm::Pillar2bFull {
        let mut nm = NativeConversationMemory::new(archive_path);
        let mut prev_top: Vec<ConceptId> = Vec::new();
        let mut prev_ts = turns[0].ts_hours;
        for (ti, t) in turns.iter().enumerate() {
            if (t.ts_hours - prev_ts).abs() > 0.1 && ti > 0 && ti.is_multiple_of(16) {
                nm.maybe_compress_sleep();
            }
            prev_top = nm.ingest_turn(
                ti,
                t.is_user,
                t.text,
                t.ts_hours,
                &t.stemmed,
                &df_stemmed_ref,
                &prev_top,
                None,
                &en,
            );
            prev_ts = t.ts_hours;
        }
        nm.maybe_compress_sleep();
        acc.chapters_total += nm.mem.episodic_chapter_count();
        acc.evicted_total += nm.mem.total_evicted_episodes() as usize;
        Some(nm)
    } else {
        None
    };

    let mut lex_idx: Vec<(usize, f32)> = lex_ratios.iter().copied().enumerate().collect();
    lex_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let lex_len = lex_idx
        .len()
        .min(if arm == PartCArm::Pillar2bFull { 40 } else { 28 });
    let bg_len = lex_len.min(28);
    let mut shortlist_map: HashSet<usize> = lex_idx[..lex_len].iter().map(|&(i, _)| i).collect();
    let mut shortlist: Vec<(usize, f32)> = lex_idx[..lex_len].to_vec();

    let mut mem_score_map: HashMap<usize, f32> = HashMap::new();
    if let Some(ref nm) = native_mem_opt {
        for (ti, msc) in nm.retrieve_weighted(&q_stemmed, &df_stemmed_ref, n_docs, 48) {
            if ti < turns.len() {
                mem_score_map.insert(ti, msc);
                if shortlist_map.insert(ti) {
                    shortlist.push((ti, lex_ratios[ti]));
                }
            }
        }
    }

    // Pull bi-temporal forward pointers (`R-314`) into shortlist.
    let mut pulled_forward: Vec<(usize, usize)> = Vec::new();
    if let Some(ref nm) = native_mem_opt {
        if temp_pref != TempPref::Earliest {
            let cur_len = shortlist.len();
            for pos in 0..cur_len {
                let (ti, l_sc) = shortlist[pos];
                if l_sc < 0.18 {
                    continue;
                }
                if let Some((new_ti, _)) = nm.latest_successor(ti) {
                    if new_ti < turns.len() && shortlist_map.insert(new_ti) {
                        shortlist.push((new_ti, lex_ratios[new_ti]));
                    }
                    pulled_forward.push((ti, new_ti));
                }
            }
        }
    }

    let trigram_shortlist_scores = if arm != PartCArm::LexicalBm25 && temp_pref == TempPref::None {
        let idx = ByteTrigramIndex::build(shortlist.iter().map(|&(ti, _)| turns[ti].text));
        Some(idx.scores(&item.question))
    } else {
        None
    };

    let min_ts = shortlist[..bg_len]
        .iter()
        .map(|&(ti, _)| turns[ti].ts_hours)
        .fold(f64::INFINITY, f64::min);
    let max_ts = shortlist[..bg_len]
        .iter()
        .map(|&(ti, _)| turns[ti].ts_hours)
        .fold(f64::NEG_INFINITY, f64::max);
    let ts_span = (max_ts - min_ts).max(1.0);

    let q_cids: HashSet<ConceptId> = live_mem
        .map(|m| {
            q_tokens
                .iter()
                .flat_map(|t| m.resolve_lexeme(&en, t).into_iter().take(1).map(|(c, _)| c))
                .collect()
        })
        .unwrap_or_default();

    let mut validity_delta = vec![0.0f32; shortlist.len()];
    if let Some(ref nm) = native_mem_opt {
        let q_stem_set: HashSet<&str> = q_stemmed.iter().map(String::as_str).collect();
        if temp_pref == TempPref::Earliest {
            for (pos, &(ti, l_sc)) in shortlist.iter().enumerate() {
                if l_sc >= 0.18 && nm.latest_successor(ti).is_some() {
                    validity_delta[pos] += 0.12;
                }
            }
        } else {
            for &(old_ti, new_ti) in &pulled_forward {
                if let Some(old_pos) = shortlist.iter().position(|&(idx, _)| idx == old_ti) {
                    validity_delta[old_pos] -= 0.22;
                }
                if let Some(new_pos) = shortlist.iter().position(|&(idx, _)| idx == new_ti) {
                    validity_delta[new_pos] += 0.28;
                }
                let old_ms = mem_score_map.get(&old_ti).copied().unwrap_or(0.5);
                mem_score_map.insert(old_ti, old_ms * 0.42);
                let cur_new_ms = mem_score_map.get(&new_ti).copied().unwrap_or(0.0);
                mem_score_map.insert(new_ti, cur_new_ms.max((old_ms * 1.30).max(0.75)));
            }
            // Lazily compute stemmed clause tokens ONLY for shortlisted user turns.
            let lazy_clauses: Vec<Vec<HashSet<String>>> = shortlist
                .iter()
                .map(|&(ti, l_sc)| {
                    if turns[ti].is_user && l_sc >= 0.15 {
                        split_clauses(turns[ti].text)
                            .into_iter()
                            .map(|cl| extract_stemmed_tokens(cl).into_iter().collect())
                            .collect()
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            for p1 in 0..shortlist.len() {
                let (t1, l1) = shortlist[p1];
                if !turns[t1].is_user || l1 < 0.18 {
                    continue;
                }
                let ts1 = turns[t1].ts_hours;
                for p2 in 0..shortlist.len() {
                    if p1 == p2 {
                        continue;
                    }
                    let (t2, l2) = shortlist[p2];
                    if !turns[t2].is_user || l2 < 0.15 {
                        continue;
                    }
                    let ts2 = turns[t2].ts_hours;
                    if ts2 <= ts1 + 0.5 {
                        continue;
                    }
                    let mut matched_update = false;
                    for c1 in &lazy_clauses[p1] {
                        let c1_q = c1.iter().filter(|tok| q_stem_set.contains(tok.as_str())).count();
                        if c1_q < 2 {
                            continue;
                        }
                        for c2 in &lazy_clauses[p2] {
                            let inter = c1.intersection(c2).count();
                            let q_shared = c1
                                .intersection(c2)
                                .filter(|tok| q_stem_set.contains(tok.as_str()))
                                .count();
                            let diff2 = c2.difference(c1).count();
                            let union = c1.len() + c2.len() - inter;
                            let jacc = if union > 0 {
                                inter as f32 / union as f32
                            } else {
                                0.0
                            };
                            if q_shared >= 2
                                && diff2 >= 1
                                && (jacc >= 0.18 || has_update_cue(turns[t2].text))
                            {
                                matched_update = true;
                                break;
                            }
                        }
                        if matched_update {
                            break;
                        }
                    }
                    if !matched_update {
                        let t2_has_cue = has_update_cue(turns[t2].text);
                        let mut turn_q_shared = 0usize;
                        let mut has_rare_shared = false;
                        for &qt in &q_stem_set {
                            if turns[t1].stemmed.contains(qt) && turns[t2].stemmed.contains(qt) {
                                turn_q_shared += 1;
                                if df_stemmed_ref.get(qt).copied().unwrap_or(0) <= 8 {
                                    has_rare_shared = true;
                                }
                            }
                        }
                        let num_changed = turns[t2].stemmed.iter().any(|tok| {
                            tok.bytes().any(|b| b.is_ascii_digit())
                                && !turns[t1].stemmed.contains(tok)
                        });
                        let turn_diff2 = turns[t2].stemmed.difference(&turns[t1].stemmed).count();
                        if (turn_q_shared >= 2
                            || (turn_q_shared >= 1 && has_rare_shared && t2_has_cue))
                            && (num_changed || (t2_has_cue && turn_diff2 >= 2))
                        {
                            matched_update = true;
                        }
                    }
                    if matched_update {
                        validity_delta[p1] = validity_delta[p1].min(-0.20);
                        validity_delta[p2] = validity_delta[p2].max(0.28);
                        let old_ms = mem_score_map.get(&t1).copied().unwrap_or(0.5);
                        mem_score_map.insert(t1, old_ms * 0.45);
                        let cur_new_ms = mem_score_map.get(&t2).copied().unwrap_or(0.0);
                        mem_score_map.insert(t2, cur_new_ms.max((old_ms * 1.30).max(0.72)));
                    }
                }
            }
        }
    }

    let rel_time_anchor: Option<(f64, f64)> = if arm == PartCArm::Pillar2bFull {
        item.question_date.as_deref().and_then(|qd| {
            let qh = parse_date_hours(qd);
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

    let q_vec = if arm == PartCArm::Pillar2bFull {
        hash_tokens_vec(&q_stemmed, PART_C_DIM)
    } else {
        hash_tokens_vec(&q_tokens, PART_C_DIM)
    };
    let mut ranked: Vec<(usize, f32, f32)> = Vec::with_capacity(shortlist.len());
    for (pos, &(ti, lex_ratio)) in shortlist.iter().enumerate() {
        let t_vec = if arm == PartCArm::Pillar2bFull {
            hash_tokens_iter(turns[ti].stemmed.iter().map(String::as_str), PART_C_DIM)
        } else {
            hash_tokens_iter(turns[ti].tokens.iter().map(String::as_str), PART_C_DIM)
        };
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
            TempPref::Earliest => (1.0 - ts_norm) * 0.08,
            TempPref::Latest => ts_norm * 0.12,
            TempPref::None => ts_norm * 0.03,
        };
        let role_bias = if turns[ti].is_user { 0.03 } else { 0.0 };
        let date_bonus = rel_time_anchor
            .map(|(target_h, win_h)| {
                let dist = (turns[ti].ts_hours - target_h).abs();
                if dist <= win_h {
                    (0.05 * (1.0 - dist / win_h)) as f32
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let mem_sc = mem_score_map.get(&ti).copied().unwrap_or(0.0);

        let base_ev = match arm {
            PartCArm::LexicalBm25 => lex_ratio,
            PartCArm::Step0Multiview | PartCArm::Pillar2bFull => {
                0.58 * lex_ratio + 0.30 * dense_pos + concept_bonus
            }
        };
        let view0 = match arm {
            PartCArm::LexicalBm25 => lex_ratio,
            PartCArm::Step0Multiview => base_ev + temp_bias + role_bias,
            PartCArm::Pillar2bFull => {
                base_ev + temp_bias + role_bias + date_bonus + validity_delta[pos] + 0.12 * mem_sc
            }
        };
        ranked.push((ti, view0, base_ev));
    }

    let top5: Vec<usize> = if arm == PartCArm::Pillar2bFull {
        let v0: Vec<f32> = ranked.iter().map(|r| r.1).collect();
        let v_mem: Vec<f32> = shortlist
            .iter()
            .map(|&(ti, _)| mem_score_map.get(&ti).copied().unwrap_or(0.0))
            .collect();
        if let Some(ref tri) = trigram_shortlist_scores {
            rrf_rank_weighted(&[v0, tri.clone(), v_mem], &[1.0, 0.30, 0.22])
                .into_iter()
                .take(5)
                .map(|p| shortlist[p].0)
                .collect()
        } else {
            rrf_rank_weighted(&[v0, v_mem], &[1.0, 0.20])
                .into_iter()
                .take(5)
                .map(|p| shortlist[p].0)
                .collect()
        }
    } else if let Some(ref tri) = trigram_shortlist_scores {
        let v0: Vec<f32> = ranked.iter().map(|r| r.1).collect();
        rrf_rank_weighted(&[v0, tri.clone()], &[1.0, 0.35])
            .into_iter()
            .take(5)
            .map(|p| shortlist[p].0)
            .collect()
    } else {
        let mut order: Vec<(usize, f32)> = ranked.iter().map(|&(ti, sc, _)| (ti, sc)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        order.into_iter().take(5).map(|(ti, _)| ti).collect()
    };

    let mut base_sorted = ranked[..bg_len].to_vec();
    base_sorted.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let top1_ev = base_sorted.first().map(|x| x.2).unwrap_or(0.0);
    let median_bg = if base_sorted.len() >= 8 {
        let mut tail: Vec<f32> = base_sorted[5..].iter().map(|x| x.2).collect();
        tail.sort_by(|a, b| a.total_cmp(b));
        tail[tail.len() / 2]
    } else {
        0.0
    };
    let (pred_abs, unc) = if arm == PartCArm::Pillar2bFull {
        let t1_toks = top5
            .first()
            .map(|&ti| &turns[ti].stemmed)
            .unwrap_or(&turns[0].stemmed);
        let t2_toks = top5.get(1).map(|&ti| &turns[ti].stemmed);
        let u = compute_selective_uncertainty(
            &q_stemmed,
            &df_stemmed_ref,
            n_docs,
            t1_toks,
            t2_toks,
            top1_ev,
            median_bg,
            0.0,
        );
        (u >= 0.48, u)
    } else {
        let bg_fail = base_sorted.len() >= 8 && (top1_ev - median_bg) < 0.11;
        let pa = top1_ev < 0.35 || bg_fail;
        (pa, (1.0 - top1_ev).clamp(0.0, 1.0))
    };
    acc.auroc_pairs.push((unc, is_abs));

    let fallback_mem = AssociativeMemory::new(PART_C_DIM);
    let mem_ref = native_mem_opt
        .as_ref()
        .map(|n| &n.mem)
        .unwrap_or(&fallback_mem);
    let ir = if arm == PartCArm::Pillar2bFull {
        let ev_turns: Vec<GroundedEvidenceTurn<'_>> = top5
            .iter()
            .take(4)
            .map(|&ti| GroundedEvidenceTurn {
                text: turns[ti].text,
                doc_date: turns[ti].doc_date,
                speaker: if turns[ti].is_user { Some("user") } else { Some("assistant") },
                is_user: turns[ti].is_user,
                rank_score: top1_ev,
            })
            .collect();
        let q_date = item.question_date.as_deref().and_then(parse_calendar_date);
        extract_sharp_thought_ir_answer(
            mem_ref,
            &en,
            &item.question,
            q_date,
            &ev_turns,
            &df_stemmed,
            n_docs,
            pred_abs,
            unc,
            top1_ev.clamp(0.0, 1.0),
            eval_pos as u64,
        )
        .0
    } else {
        let win_texts: Vec<&str> = top5.iter().take(2).map(|&ti| turns[ti].text).collect();
        extract_grounded_thought_ir_answer(
            mem_ref,
            &en,
            &item.question,
            &win_texts,
            pred_abs,
            unc,
            top1_ev.clamp(0.0, 1.0),
            eval_pos as u64,
        )
        .0
    };
    if has_raw_id_leak(&ir) {
        acc.raw_id_leaks += 1;
    }
    let ir_ans = thought_ir_answer_text(&ir);
    if arm == PartCArm::Pillar2bFull && pos_in_run < 3 {
        samples.push(format!(
            "PartC LME-{}[{eval_pos}] ({}) q='{}' gold='{}' pred_abs={pred_abs} unc={unc:.2} ThoughtIR={}",
            acc.split_name,
            item.question_type,
            item.question.chars().take(70).collect::<String>(),
            answer_str.chars().take(40).collect::<String>(),
            ir.to_sexpr().chars().take(220).collect::<String>()
        ));
    }

    if is_abs {
        acc.abstention_count += 1;
        if pred_abs {
            acc.abs_correct += 1;
        }
        acc.elapsed_ms += t_item.elapsed().as_secs_f64() * 1000.0;
        return;
    }
    acc.answerable_count += 1;
    if !pred_abs {
        acc.ans_non_abs += 1;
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
        acc.r5_hits += 1;
    }
    if hit_ans5 {
        acc.ans5_hits += 1;
    }
    acc.f1_sum += answer_token_f1(&ir_ans, &answer_str);
    if answer_match(&ir_ans, &answer_str) {
        acc.match_hits += 1;
    }
    if item.question_type == "knowledge-update" {
        acc.ku_total += 1;
        let latest_gt_ts = turns
            .iter()
            .filter(|t| t.is_gt)
            .map(|t| t.ts_hours)
            .fold(f64::NEG_INFINITY, f64::max);
        let latest_gt = top5
            .iter()
            .any(|&ti| turns[ti].is_gt && turns[ti].ts_hours >= latest_gt_ts - 1e-3);
        if latest_gt && hit_ans5 {
            acc.ku_hits += 1;
        }
    } else if item.question_type == "temporal-reasoning" {
        acc.tr_total += 1;
        if hit_r5 {
            acc.tr_hits += 1;
        }
    }
    acc.elapsed_ms += t_item.elapsed().as_secs_f64() * 1000.0;
}

fn evaluate_lme2b(
    split_name: &str,
    items: &[LmeItem],
    arm: PartCArm,
    subset_indices: Option<&[usize]>,
    live_mem: Option<&AssociativeMemory>,
    tmp_dir: &Path,
    samples: &mut Vec<String>,
) -> Lme2bArmReport {
    let archive_path = tmp_dir.join(format!("lme_{split_name}_{}.cborlog", arm.label()));
    let is_oracle = split_name == "oracle";
    let distractor_pool: Vec<(usize, f64, &Vec<LmeTurn>)> = if is_oracle {
        let mut pool = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            for (si, sess) in it.haystack_sessions.iter().enumerate() {
                if sess.iter().all(|t| !t.has_answer.unwrap_or(false)) {
                    let ts = it
                        .haystack_dates
                        .get(si)
                        .map(|d| parse_date_hours(d))
                        .unwrap_or(si as f64);
                    pool.push((idx, ts, sess));
                }
            }
        }
        pool
    } else {
        Vec::new()
    };

    let indices: Vec<usize> = match subset_indices {
        Some(s) => s.to_vec(),
        None => (0..items.len()).collect(),
    };
    let mut acc = Lme2bAcc::new(split_name, arm);
    for (pos_in_run, &eval_pos) in indices.iter().enumerate() {
        eval_lme2b_item(
            &mut acc,
            pos_in_run,
            eval_pos,
            &items[eval_pos],
            &distractor_pool,
            live_mem,
            &archive_path,
            samples,
        );
    }
    acc.finish()
}

fn evaluate_lme_s_streaming(
    path: &Path,
    run_full: bool,
    live_mem: Option<&AssociativeMemory>,
    tmp_dir: &Path,
    samples: &mut Vec<String>,
) -> Result<(Lme2bArmReport, Lme2bArmReport, Option<Lme2bArmReport>), WorkspaceError> {
    let arch_lex = tmp_dir.join("lme_s_stream_lex.cborlog");
    let arch_s0 = tmp_dir.join("lme_s_stream_step0.cborlog");
    let arch_fl = tmp_dir.join("lme_s_stream_full.cborlog");
    let mut acc_lex = Lme2bAcc::new("s", PartCArm::LexicalBm25);
    let mut acc_s0 = Lme2bAcc::new("s", PartCArm::Step0Multiview);
    let mut acc_fl = run_full.then(|| Lme2bAcc::new("s", PartCArm::Pillar2bFull));

    stream_json_seq::<LmeItem, _>(path, |idx, item| {
        eval_lme2b_item(&mut acc_lex, idx, idx, &item, &[], live_mem, &arch_lex, samples);
        eval_lme2b_item(&mut acc_s0, idx, idx, &item, &[], live_mem, &arch_s0, samples);
        if let Some(ref mut fl) = acc_fl {
            eval_lme2b_item(fl, idx, idx, &item, &[], live_mem, &arch_fl, samples);
        }
    })?;

    Ok((acc_lex.finish(), acc_s0.finish(), acc_fl.map(Lme2bAcc::finish)))
}

#[derive(Deserialize)]
struct LoCoMoTurnRaw {
    #[serde(default)]
    dia_id: String,
    #[serde(default)]
    speaker: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct LoCoMoQaRaw {
    #[serde(default)]
    question: String,
    #[serde(default)]
    answer: serde_json::Value,
    #[serde(default)]
    evidence: Vec<String>,
    #[serde(default)]
    category: u8,
}

#[derive(Deserialize)]
struct LoCoMoConvRaw {
    conversation: serde_json::Value,
    #[serde(default)]
    qa: Vec<LoCoMoQaRaw>,
}

fn parse_locomo_evidence(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw {
        for part in item.split([';', ',']) {
            let clean = part.trim();
            if !clean.is_empty() {
                out.push(clean.to_string());
            }
        }
    }
    out
}

fn evaluate_locomo2b(
    convs: &[LoCoMoConvRaw],
    arm: PartCArm,
    allowed_global_ids: Option<&HashSet<usize>>,
    live_mem: Option<&AssociativeMemory>,
    tmp_dir: &Path,
    samples: &mut Vec<String>,
) -> LoCoMo2bArmReport {
    let t0 = Instant::now();
    let en = LanguageTag::en();
    let archive_path = tmp_dir.join(format!("locomo_{}.cborlog", arm.label()));

    let mut total_items = 0usize;
    let mut global_cursor = 0usize;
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
    let mut f1_sum = 0.0f32;
    let mut match_hits = 0usize;
    let mut raw_id_leaks = 0usize;
    let mut chapters_total = 0usize;
    let mut evicted_total = 0usize;
    let mut auroc_pairs: Vec<(f32, bool)> = Vec::new();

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
            doc_date: Option<CalendarDate>,
            ts_hours: f64,
            tokens: HashSet<String>,
            stemmed: HashSet<String>,
            vec: Vec<f32>,
        }
        let mut turns: Vec<PTurn> = Vec::new();
        let mut speaker_names: HashSet<String> = HashSet::new();
        for (sess_idx, arr) in sessions {
            let date_str = obj
                .get(&format!("session_{sess_idx}_date_time"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let ts_h = parse_date_hours(date_str);
            let doc_date = parse_calendar_date(date_str);
            for item in arr {
                let Ok(t) = serde_json::from_value::<LoCoMoTurnRaw>(item.clone()) else {
                    continue;
                };
                if t.dia_id.trim().is_empty() || t.text.trim().is_empty() {
                    continue;
                }
                let spk_lc = t.speaker.to_ascii_lowercase();
                if !spk_lc.is_empty() {
                    speaker_names.insert(spk_lc.clone());
                }
                let full_text = if date_str.is_empty() {
                    format!("{}: {}", t.speaker, t.text)
                } else {
                    format!("[{date_str}] {}: {}", t.speaker, t.text)
                };
                let toks = extract_tokens(&full_text);
                let stemmed: HashSet<String> = if arm == PartCArm::Pillar2bFull {
                    extract_stemmed_tokens(&full_text).into_iter().collect()
                } else {
                    HashSet::new()
                };
                let vec = if arm == PartCArm::Pillar2bFull {
                    hash_tokens_iter(stemmed.iter().map(String::as_str), PART_C_DIM)
                } else {
                    hash_tokens_vec(&toks, PART_C_DIM)
                };
                turns.push(PTurn {
                    dia_id: t.dia_id.trim().to_string(),
                    speaker_lower: spk_lc,
                    text: full_text,
                    doc_date,
                    ts_hours: ts_h,
                    tokens: toks.into_iter().collect(),
                    stemmed,
                    vec,
                });
            }
        }
        if turns.is_empty() {
            continue;
        }

        let mut df: HashMap<&str, usize> = HashMap::new();
        let mut df_stemmed: HashMap<String, usize> = HashMap::new();
        for t in &turns {
            for tok in &t.tokens {
                *df.entry(tok.as_str()).or_insert(0) += 1;
            }
            if arm == PartCArm::Pillar2bFull {
                for st in &t.stemmed {
                    *df_stemmed.entry(st.clone()).or_insert(0) += 1;
                }
            }
        }
        let df_stemmed_ref: HashMap<&str, usize> = if arm == PartCArm::Pillar2bFull {
            df_stemmed.iter().map(|(k, &v)| (k.as_str(), v)).collect()
        } else {
            HashMap::new()
        };
        let n_docs = turns.len() as f32;
        let trigrams = (arm != PartCArm::LexicalBm25)
            .then(|| ByteTrigramIndex::build(turns.iter().map(|t| t.text.as_str())));

        let native_mem_opt = if arm == PartCArm::Pillar2bFull {
            let mut nm = NativeConversationMemory::new(&archive_path);
            let mut prev_top = Vec::new();
            for (ti, t) in turns.iter().enumerate() {
                if ti > 0 && ti.is_multiple_of(24) {
                    nm.maybe_compress_sleep();
                }
                prev_top = nm.ingest_turn(
                    ti,
                    true,
                    &t.text,
                    t.ts_hours,
                    &t.stemmed,
                    &df_stemmed_ref,
                    &prev_top,
                    Some(&t.speaker_lower),
                    &en,
                );
            }
            nm.maybe_compress_sleep();
            chapters_total += nm.mem.episodic_chapter_count();
            evicted_total += nm.mem.total_evicted_episodes() as usize;
            Some(nm)
        } else {
            None
        };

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
            let gid = global_cursor;
            global_cursor += 1;
            if let Some(allowed) = allowed_global_ids {
                if !allowed.contains(&gid) {
                    continue;
                }
            }

            let q_tokens = extract_tokens(&q.question);
            let q_stemmed = if arm == PartCArm::Pillar2bFull {
                extract_stemmed_tokens(&q.question)
            } else {
                Vec::new()
            };
            let q_lower = q.question.to_ascii_lowercase();
            let q_vec = if arm == PartCArm::Pillar2bFull {
                hash_tokens_vec(&q_stemmed, PART_C_DIM)
            } else {
                hash_tokens_vec(&q_tokens, PART_C_DIM)
            };
            let answer_str = json_val_to_str(&q.answer);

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

            let mem_scores: HashMap<usize, f32> = native_mem_opt
                .as_ref()
                .map(|nm| nm.retrieve_weighted(&q_stemmed, &df_stemmed_ref, n_docs, 40).into_iter().collect())
                .unwrap_or_default();

            let named_speakers: Vec<&str> = speaker_names
                .iter()
                .filter(|sp| q_lower.contains(sp.as_str()))
                .map(String::as_str)
                .collect();

            let mut hybrid = Vec::with_capacity(turns.len());
            let mut pure_scores = Vec::with_capacity(turns.len());
            for (ti, t) in turns.iter().enumerate() {
                let lex = lexical_idf_ratio(&q_tokens, &t.tokens, &df, n_docs, q_idf_denom);
                let dense_pos = cosine_sim(&q_vec, &t.vec).max(0.0);
                let concept_bonus = if !q_cids.is_empty() && !turn_cids.is_empty() {
                    let hits = turn_cids[ti].intersection(&q_cids).count();
                    ((hits as f32) / (q_cids.len() as f32)).min(1.0) * 0.14
                } else {
                    0.0
                };
                let spk_bonus = if arm == PartCArm::Pillar2bFull
                    && named_speakers.iter().any(|&sp| sp == t.speaker_lower)
                {
                    0.05
                } else {
                    0.0
                };
                let mem_b = mem_scores.get(&ti).copied().unwrap_or(0.0);
                let sc = match arm {
                    PartCArm::LexicalBm25 => lex,
                    PartCArm::Step0Multiview => 0.65 * lex + 0.35 * dense_pos + concept_bonus,
                    PartCArm::Pillar2bFull => {
                        0.56 * lex + 0.24 * dense_pos + concept_bonus + 0.18 * mem_b + spk_bonus
                    }
                };
                let pure = 0.65 * lex + 0.35 * dense_pos;
                hybrid.push(sc);
                pure_scores.push(pure);
            }

            let ranked = if arm == PartCArm::Pillar2bFull {
                let tri = trigrams
                    .as_ref()
                    .map(|idx| idx.scores(&q.question))
                    .unwrap_or_else(|| vec![0.0; turns.len()]);
                let v_mem: Vec<f32> = (0..turns.len())
                    .map(|ti| mem_scores.get(&ti).copied().unwrap_or(0.0))
                    .collect();
                rrf_rank_weighted(&[hybrid, tri, v_mem], &[1.0, 0.35, 0.22])
            } else if let Some(ref idx) = trigrams {
                let tri = idx.scores(&q.question);
                rrf_rank_weighted(&[hybrid, tri], &[1.0, 0.35])
            } else {
                let mut order: Vec<(usize, f32)> = hybrid.into_iter().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                order.into_iter().map(|(i, _)| i).collect()
            };

            let mut sorted_pure = pure_scores.clone();
            sorted_pure.sort_by(|a, b| b.total_cmp(a));
            let top1_ev = sorted_pure.first().copied().unwrap_or(0.0);
            let median_bg = if sorted_pure.len() >= 10 {
                sorted_pure[sorted_pure.len() / 2]
            } else {
                0.0
            };

            let (pred_abstain, unc) = if arm == PartCArm::Pillar2bFull {
                let t1_toks = ranked
                    .first()
                    .map(|&ti| &turns[ti].stemmed)
                    .unwrap_or(&turns[0].stemmed);
                let t2_toks = ranked.get(1).map(|&ti| &turns[ti].stemmed);
                let spk_attr_penalty = if named_speakers.len() == 1 {
                    let target_spk = named_speakers[0];
                    let spk_stems: HashSet<String> = speaker_names
                        .iter()
                        .flat_map(|s| extract_stemmed_tokens(s))
                        .collect();
                    let q_event_tokens: Vec<String> = q_stemmed
                        .iter()
                        .filter(|t| !spk_stems.contains(t.as_str()) && !speaker_names.contains(t.as_str()))
                        .cloned()
                        .collect();
                    if q_event_tokens.is_empty() {
                        0.0
                    } else {
                        let ev_idf_denom: f32 = q_event_tokens
                            .iter()
                            .map(|qt| {
                                let d = df_stemmed_ref.get(qt.as_str()).copied().unwrap_or(0) as f32;
                                ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2)
                            })
                            .sum::<f32>()
                            .max(1.0);
                        let mut ev_by_target = 0.0f32;
                        let mut ev_by_other = 0.0f32;
                        let mut other_uses_first_person = false;
                        for t in &turns {
                            let (_, body) = strip_turn_header(&t.text);
                            let body_toks: HashSet<String> =
                                extract_stemmed_tokens(body).into_iter().collect();
                            let ov = lexical_idf_ratio(
                                &q_event_tokens,
                                &body_toks,
                                &df_stemmed_ref,
                                n_docs,
                                ev_idf_denom,
                            );
                            if t.speaker_lower == target_spk {
                                if ov > ev_by_target {
                                    ev_by_target = ov;
                                }
                            } else if ov > ev_by_other {
                                ev_by_other = ov;
                                let bl = format!(" {} ", body.to_ascii_lowercase());
                                other_uses_first_person = bl.contains(" i ")
                                    || bl.contains(" my ")
                                    || bl.contains(" me ")
                                    || bl.contains(" i'm ")
                                    || bl.contains(" i've ")
                                    || bl.contains(" i'd ")
                                    || bl.contains(" i'll ");
                            }
                        }
                        let mut pen = 0.0f32;
                        if ev_by_other > ev_by_target + 0.05 {
                            let bonus = if other_uses_first_person { 0.18 } else { 0.06 };
                            pen += (0.65 * (ev_by_other - ev_by_target) + bonus).min(0.55);
                        }
                        if ev_by_target < 0.30 {
                            pen += 0.25 * (0.30 - ev_by_target);
                        }
                        pen
                    }
                } else {
                    0.0
                };
                let u = compute_selective_uncertainty(
                    &q_stemmed,
                    &df_stemmed_ref,
                    n_docs,
                    t1_toks,
                    t2_toks,
                    top1_ev,
                    median_bg,
                    spk_attr_penalty,
                );
                (u >= 0.48, u)
            } else {
                (top1_ev < 0.34, (1.0 - top1_ev).clamp(0.0, 1.0))
            };
            auroc_pairs.push((unc, q.category == 5));

            let fallback_mem = AssociativeMemory::new(PART_C_DIM);
            let mem_ref = native_mem_opt
                .as_ref()
                .map(|n| &n.mem)
                .unwrap_or(&fallback_mem);
            let ir = if arm == PartCArm::Pillar2bFull {
                let ev_turns: Vec<GroundedEvidenceTurn<'_>> = ranked
                    .iter()
                    .take(3)
                    .map(|&ti| GroundedEvidenceTurn {
                        text: turns[ti].text.as_str(),
                        doc_date: turns[ti].doc_date,
                        speaker: Some(turns[ti].speaker_lower.as_str()),
                        is_user: true,
                        rank_score: top1_ev,
                    })
                    .collect();
                extract_sharp_thought_ir_answer(
                    mem_ref,
                    &en,
                    &q.question,
                    None,
                    &ev_turns,
                    &df_stemmed,
                    n_docs,
                    pred_abstain,
                    unc,
                    top1_ev.clamp(0.0, 1.0),
                    total_items as u64,
                )
                .0
            } else {
                let win_texts: Vec<&str> = ranked
                    .iter()
                    .take(2)
                    .map(|&ti| turns[ti].text.as_str())
                    .collect();
                extract_grounded_thought_ir_answer(
                    mem_ref,
                    &en,
                    &q.question,
                    &win_texts,
                    pred_abstain,
                    unc,
                    top1_ev.clamp(0.0, 1.0),
                    total_items as u64,
                )
                .0
            };
            if has_raw_id_leak(&ir) {
                raw_id_leaks += 1;
            }
            let ir_ans = thought_ir_answer_text(&ir);
            if arm == PartCArm::Pillar2bFull && ci == 0 && total_items < 2 {
                samples.push(format!(
                    "PartC LoCoMo[{total_items}] (cat={}) q='{}' gold='{}' pred_abs={pred_abstain} unc={unc:.2} ThoughtIR={}",
                    q.category,
                    q.question.chars().take(70).collect::<String>(),
                    answer_str.chars().take(40).collect::<String>(),
                    ir.to_sexpr().chars().take(220).collect::<String>()
                ));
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
                f1_sum += answer_token_f1(&ir_ans, &answer_str);
                if answer_match(&ir_ans, &answer_str) {
                    match_hits += 1;
                }
            }
        }
    }

    let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
    LoCoMo2bArmReport {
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
        cat5_abstain_auroc: compute_auroc(&auroc_pairs),
        thought_ir_ans_f1_pct: if non_adv > 0 {
            100.0 * f1_sum / non_adv as f32
        } else {
            0.0
        },
        thought_ir_ans_match_pct: pct(match_hits, non_adv),
        chapters_total,
        evicted_total,
        thought_ir_raw_id_leaks: raw_id_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

// ---------------------------------------------------------------------------
// Local Stateless `Qwen3-4B + Naive RAG` Control (`R-316`)
// ---------------------------------------------------------------------------

fn select_stratified_lme_indices_meta(items: &[LmeItemMeta], max_items: usize) -> Vec<usize> {
    if max_items == 0 || max_items >= items.len() {
        return (0..items.len()).collect();
    }
    let mut abs_ids = Vec::new();
    let mut by_type: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, it) in items.iter().enumerate() {
        if it.question_id.ends_with("_abs") {
            abs_ids.push(i);
        } else {
            by_type.entry(it.question_type.as_str()).or_default().push(i);
        }
    }
    let mut picked: Vec<usize> = abs_ids.into_iter().take(30.min(max_items)).collect();
    let ku_quota = 40.min(max_items.saturating_sub(picked.len()));
    if let Some(ku) = by_type.get("knowledge-update") {
        picked.extend(ku.iter().copied().take(ku_quota));
    }
    let remaining_types: Vec<&str> = by_type
        .keys()
        .copied()
        .filter(|&k| k != "knowledge-update")
        .collect();
    if !remaining_types.is_empty() && picked.len() < max_items {
        let per = (max_items - picked.len()).div_ceil(remaining_types.len());
        for t in remaining_types {
            if let Some(list) = by_type.get(t) {
                for &idx in list.iter().take(per) {
                    if picked.len() < max_items {
                        picked.push(idx);
                    }
                }
            }
        }
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

#[allow(dead_code)]
fn select_stratified_lme_indices(items: &[LmeItem], max_items: usize) -> Vec<usize> {
    let metas: Vec<LmeItemMeta> = items
        .iter()
        .map(|it| LmeItemMeta {
            question_id: it.question_id.clone(),
            question_type: it.question_type.clone(),
        })
        .collect();
    select_stratified_lme_indices_meta(&metas, max_items)
}

fn select_stratified_locomo_ids(convs: &[LoCoMoConvRaw], max_items: usize) -> HashSet<usize> {
    let mut by_cat: [Vec<usize>; 6] = Default::default();
    let mut gid = 0usize;
    for conv in convs {
        for q in &conv.qa {
            let ev = parse_locomo_evidence(&q.evidence);
            if q.question.trim().is_empty() || ev.is_empty() {
                continue;
            }
            let c = (q.category as usize).min(5);
            by_cat[c].push(gid);
            gid += 1;
        }
    }
    if max_items == 0 || max_items >= gid {
        return (0..gid).collect();
    }
    let per = (max_items / 5).max(1);
    let mut picked = HashSet::new();
    for list in by_cat.iter().skip(1) {
        for &id in list.iter().take(per) {
            if picked.len() < max_items {
                picked.insert(id);
            }
        }
    }
    picked
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end >= start).then(|| &raw[start..=end])
}

fn call_llm_rag_qa(
    addr: &str,
    path: &str,
    model: &str,
    question: &str,
    top5_context: &str,
) -> Result<(bool, String, String), String> {
    let sys = "You are a memory QA assistant. Answer strictly from the retrieved conversation turns below. Respond with EXACTLY ONE JSON object and no extra text:\n- {\"action\":\"answer\",\"value\":\"<concise answer>\"}\n- {\"action\":\"abstain\"} (if the context does not contain the answer or contradicts the question premise).";
    let user = format!("QUESTION: {question}\n\nRETRIEVED TURNS:\n{top5_context}");
    let raw = call_local_openai_broca(
        addr,
        path,
        model,
        sys,
        &user,
        96,
        Duration::from_millis(20_000),
    )?;
    let cleaned = strip_think_tags(&raw);
    let Some(js) = extract_json_object(&cleaned) else {
        return Err(format!("non-json: {}", cleaned.chars().take(80).collect::<String>()));
    };
    let parsed: serde_json::Value =
        serde_json::from_str(js).map_err(|e| format!("json parse: {e}"))?;
    let act = parsed.get("action").and_then(|v| v.as_str()).unwrap_or("");
    if act == "abstain" {
        Ok((true, String::new(), cleaned))
    } else if act == "answer" {
        let val = parsed.get("value").map(json_val_to_str).unwrap_or_default();
        Ok((false, val, cleaned))
    } else {
        Err(format!("unknown action '{act}'"))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pillar2b_local_llm_control(
    url: &str,
    model: &str,
    model_size_mib: f64,
    lme_s_path: Option<&Path>,
    locomo_convs: Option<&[LoCoMoConvRaw]>,
    max_lme: usize,
    max_locomo: usize,
    live_mem: Option<&AssociativeMemory>,
    tmp_dir: &Path,
) -> Result<Pillar2bLlmControlReport, String> {
    let endpoint = LocalBrocaEndpoint::parse_local_spec(url, model)
        .map_err(|e| format!("invalid --llm-url '{url}': {e}"))?;
    let (addr, path, resolved_model) = match endpoint {
        LocalBrocaEndpoint::HttpOpenAiCompat { addr, path, model } => (addr, path, model),
        LocalBrocaEndpoint::UnixSocket(_) => {
            return Err("--llm-url requires loopback HTTP OpenAI-compatible endpoint".to_string());
        }
    };
    let mut samples = Vec::new();
    let mut lme_s_neuro = None;
    let mut lme_s_llm = None;
    let mut locomo_neuro = None;
    let mut locomo_llm = None;

    if let Some(s_path) = lme_s_path {
        let mut metas = Vec::new();
        stream_json_seq::<LmeItemMeta, _>(s_path, |_, m| metas.push(m))
            .map_err(|e| e.to_string())?;
        let idxs = select_stratified_lme_indices_meta(&metas, max_lme);
        let idx_set: HashSet<usize> = idxs.iter().copied().collect();

        // Pass 1: streaming neuroaxis evaluation on the exact 150 indices (keeps RSS minimal).
        let arch_n = tmp_dir.join("lme_s_llm_neuro.cborlog");
        let mut acc = Lme2bAcc::new("s", PartCArm::Pillar2bFull);
        let mut dummy_s = Vec::new();
        let mut pos_n = 0usize;
        stream_json_seq::<LmeItem, _>(s_path, |eval_pos, item| {
            if idx_set.contains(&eval_pos) {
                eval_lme2b_item(&mut acc, pos_n, eval_pos, &item, &[], live_mem, &arch_n, &mut dummy_s);
                pos_n += 1;
            }
        })
        .map_err(|e| e.to_string())?;
        let nr = acc.finish();
        lme_s_neuro = Some(LlmRagSubsetMetrics {
            system: "neuroaxis_pillar2b_full".to_string(),
            dataset: "longmemeval_s".to_string(),
            n_items: nr.total_items,
            answerable: nr.answerable_items,
            abstention: nr.abstention_items,
            ans_f1_pct: nr.thought_ir_ans_f1_pct,
            ans_match_pct: nr.thought_ir_ans_match_pct,
            ku_pct: nr.knowledge_update_pct,
            abs_recall_pct: nr.abstention_pct,
            bal_abstain_pct: nr.balanced_abstention_pct,
            elapsed_ms: nr.elapsed_ms,
            mean_ms_per_item: nr.elapsed_ms / nr.total_items.max(1) as f64,
            model_or_rss_mib: read_rss_mib(),
            parse_errors: 0,
            http_errors: 0,
        });

        // Pass 2: streaming Qwen3-4B + naive RAG control on the exact same 150 indices.
        let t0 = Instant::now();
        let mut ans_cnt = 0usize;
        let mut abs_cnt = 0usize;
        let mut f1_sum = 0.0f32;
        let mut match_h = 0usize;
        let mut ku_tot = 0usize;
        let mut ku_h = 0usize;
        let mut abs_ok = 0usize;
        let mut ans_ok = 0usize;
        let mut parse_err = 0usize;
        let mut http_err = 0usize;
        let mut si = 0usize;

        stream_json_seq::<LmeItem, _>(s_path, |eval_pos, item| {
            if !idx_set.contains(&eval_pos) {
                return;
            }
            let cur_si = si;
            si += 1;
            let is_abs = item.question_id.ends_with("_abs");
            let gold = json_val_to_str(&item.answer);
            let mut flat_turns: Vec<(String, String, HashSet<String>)> = Vec::new();
            for (s_i, sess) in item.haystack_sessions.iter().enumerate() {
                let d = item.haystack_dates.get(s_i).map(String::as_str).unwrap_or("");
                for t in sess {
                    let toks: HashSet<String> = extract_tokens(&t.content).into_iter().collect();
                    let snippet = format!(
                        "[{d}] {}: {}",
                        t.role,
                        t.content.chars().take(280).collect::<String>()
                    );
                    flat_turns.push((d.to_string(), snippet, toks));
                }
            }
            let mut df: HashMap<&str, usize> = HashMap::new();
            for (_, _, toks) in &flat_turns {
                for tk in toks {
                    *df.entry(tk.as_str()).or_insert(0) += 1;
                }
            }
            let n_docs = flat_turns.len().max(1) as f32;
            let q_toks = extract_tokens(&item.question);
            let q_idf: f32 = q_toks
                .iter()
                .map(|qt| {
                    ((n_docs + 1.0) / (df.get(qt.as_str()).copied().unwrap_or(0) as f32 + 1.0))
                        .ln()
                        .max(0.2)
                })
                .sum::<f32>()
                .max(1.0);
            let mut scored: Vec<(usize, f32)> = flat_turns
                .iter()
                .enumerate()
                .map(|(i, (_, _, toks))| (i, lexical_idf_ratio(&q_toks, toks, &df, n_docs, q_idf)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let ctx = scored
                .iter()
                .take(5)
                .map(|&(i, _)| flat_turns[i].1.as_str())
                .collect::<Vec<_>>()
                .join("\n");

            let (pred_abs, pred_val) =
                match call_llm_rag_qa(&addr, &path, &resolved_model, &item.question, &ctx) {
                    Ok((pa, pv, raw)) => {
                        if cur_si < 3 {
                            samples.push(format!(
                                "Qwen3-4B LME-S[{eval_pos}] ({}) q='{}' gold='{}' raw={}",
                                item.question_type,
                                item.question.chars().take(60).collect::<String>(),
                                gold.chars().take(30).collect::<String>(),
                                raw.chars().take(120).collect::<String>()
                            ));
                        }
                        (pa, pv)
                    }
                    Err(e) => {
                        if e.starts_with("non-json")
                            || e.starts_with("json")
                            || e.starts_with("unknown")
                        {
                            parse_err += 1;
                        } else {
                            http_err += 1;
                        }
                        (true, String::new())
                    }
                };

            if is_abs {
                abs_cnt += 1;
                if pred_abs {
                    abs_ok += 1;
                }
            } else {
                ans_cnt += 1;
                if !pred_abs {
                    ans_ok += 1;
                }
                f1_sum += answer_token_f1(&pred_val, &gold);
                let ok = answer_match(&pred_val, &gold);
                if ok {
                    match_h += 1;
                }
                if item.question_type == "knowledge-update" {
                    ku_tot += 1;
                    if ok {
                        ku_h += 1;
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
        let el = t0.elapsed().as_secs_f64() * 1000.0;
        let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
        lme_s_llm = Some(LlmRagSubsetMetrics {
            system: format!("{resolved_model}+naive_rag"),
            dataset: "longmemeval_s".to_string(),
            n_items: ans_cnt + abs_cnt,
            answerable: ans_cnt,
            abstention: abs_cnt,
            ans_f1_pct: if ans_cnt > 0 {
                100.0 * f1_sum / ans_cnt as f32
            } else {
                0.0
            },
            ans_match_pct: pct(match_h, ans_cnt),
            ku_pct: pct(ku_h, ku_tot),
            abs_recall_pct: pct(abs_ok, abs_cnt),
            bal_abstain_pct: 0.5 * (pct(abs_ok, abs_cnt) + pct(ans_ok, ans_cnt)),
            elapsed_ms: el,
            mean_ms_per_item: el / (ans_cnt + abs_cnt).max(1) as f64,
            model_or_rss_mib: model_size_mib,
            parse_errors: parse_err,
            http_errors: http_err,
        });
    }

    if let Some(convs) = locomo_convs {
        let allowed = select_stratified_locomo_ids(convs, max_locomo);
        let mut dummy_s = Vec::new();
        let nr = evaluate_locomo2b(convs, PartCArm::Pillar2bFull, Some(&allowed), live_mem, tmp_dir, &mut dummy_s);
        locomo_neuro = Some(LlmRagSubsetMetrics {
            system: "neuroaxis_pillar2b_full".to_string(),
            dataset: "locomo".to_string(),
            n_items: nr.total_items,
            answerable: nr.non_adv_items,
            abstention: nr.adv_items,
            ans_f1_pct: nr.thought_ir_ans_f1_pct,
            ans_match_pct: nr.thought_ir_ans_match_pct,
            ku_pct: 0.0,
            abs_recall_pct: nr.cat5_adv_abstain_pct,
            bal_abstain_pct: nr.cat5_bal_abstain_pct,
            elapsed_ms: nr.elapsed_ms,
            mean_ms_per_item: nr.elapsed_ms / nr.total_items.max(1) as f64,
            model_or_rss_mib: read_rss_mib(),
            parse_errors: 0,
            http_errors: 0,
        });

        let t0 = Instant::now();
        let mut ans_cnt = 0usize;
        let mut abs_cnt = 0usize;
        let mut f1_sum = 0.0f32;
        let mut match_h = 0usize;
        let mut abs_ok = 0usize;
        let mut ans_ok = 0usize;
        let mut parse_err = 0usize;
        let mut http_err = 0usize;
        let mut gid = 0usize;
        let mut seen_samples = 0usize;

        for conv in convs {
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
            let mut flat_turns: Vec<(String, HashSet<String>)> = Vec::new();
            for (s_i, arr) in sessions {
                let d = obj
                    .get(&format!("session_{s_i}_date_time"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                for item in arr {
                    let Ok(t) = serde_json::from_value::<LoCoMoTurnRaw>(item.clone()) else {
                        continue;
                    };
                    if t.dia_id.trim().is_empty() || t.text.trim().is_empty() {
                        continue;
                    }
                    let txt = format!("[{d}] {}: {}", t.speaker, t.text);
                    let toks: HashSet<String> = extract_tokens(&txt).into_iter().collect();
                    flat_turns.push((txt, toks));
                }
            }
            let mut df: HashMap<&str, usize> = HashMap::new();
            for (_, toks) in &flat_turns {
                for tk in toks {
                    *df.entry(tk.as_str()).or_insert(0) += 1;
                }
            }
            let n_docs = flat_turns.len().max(1) as f32;

            for q in &conv.qa {
                let ev = parse_locomo_evidence(&q.evidence);
                if q.question.trim().is_empty() || ev.is_empty() {
                    continue;
                }
                let cur_gid = gid;
                gid += 1;
                if !allowed.contains(&cur_gid) {
                    continue;
                }

                let q_toks = extract_tokens(&q.question);
                let q_idf: f32 = q_toks
                    .iter()
                    .map(|qt| {
                        ((n_docs + 1.0) / (df.get(qt.as_str()).copied().unwrap_or(0) as f32 + 1.0))
                            .ln()
                            .max(0.2)
                    })
                    .sum::<f32>()
                    .max(1.0);
                let mut scored: Vec<(usize, f32)> = flat_turns
                    .iter()
                    .enumerate()
                    .map(|(i, (_, toks))| (i, lexical_idf_ratio(&q_toks, toks, &df, n_docs, q_idf)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let ctx = scored
                    .iter()
                    .take(5)
                    .map(|&(i, _)| flat_turns[i].0.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let gold = json_val_to_str(&q.answer);

                let (pred_abs, pred_val) =
                    match call_llm_rag_qa(&addr, &path, &resolved_model, &q.question, &ctx) {
                        Ok((pa, pv, raw)) => {
                            if seen_samples < 3 {
                                seen_samples += 1;
                                samples.push(format!(
                                    "Qwen3-4B LoCoMo[{cur_gid}] (cat={}) q='{}' gold='{}' raw={}",
                                    q.category,
                                    q.question.chars().take(60).collect::<String>(),
                                    gold.chars().take(30).collect::<String>(),
                                    raw.chars().take(120).collect::<String>()
                                ));
                            }
                            (pa, pv)
                        }
                        Err(e) => {
                            if e.starts_with("non-json")
                                || e.starts_with("json")
                                || e.starts_with("unknown")
                            {
                                parse_err += 1;
                            } else {
                                http_err += 1;
                            }
                            (true, String::new())
                        }
                    };
                if q.category == 5 {
                    abs_cnt += 1;
                    if pred_abs {
                        abs_ok += 1;
                    }
                } else {
                    ans_cnt += 1;
                    if !pred_abs {
                        ans_ok += 1;
                    }
                    f1_sum += answer_token_f1(&pred_val, &gold);
                    if answer_match(&pred_val, &gold) {
                        match_h += 1;
                    }
                }
            }
        }
        let el = t0.elapsed().as_secs_f64() * 1000.0;
        let pct = |h: usize, d: usize| if d > 0 { 100.0 * h as f32 / d as f32 } else { 0.0 };
        locomo_llm = Some(LlmRagSubsetMetrics {
            system: format!("{resolved_model}+naive_rag"),
            dataset: "locomo".to_string(),
            n_items: ans_cnt + abs_cnt,
            answerable: ans_cnt,
            abstention: abs_cnt,
            ans_f1_pct: if ans_cnt > 0 {
                100.0 * f1_sum / ans_cnt as f32
            } else {
                0.0
            },
            ans_match_pct: pct(match_h, ans_cnt),
            ku_pct: 0.0,
            abs_recall_pct: pct(abs_ok, abs_cnt),
            bal_abstain_pct: 0.5 * (pct(abs_ok, abs_cnt) + pct(ans_ok, ans_cnt)),
            elapsed_ms: el,
            mean_ms_per_item: el / (ans_cnt + abs_cnt).max(1) as f64,
            model_or_rss_mib: model_size_mib,
            parse_errors: parse_err,
            http_errors: http_err,
        });
    }

    Ok(Pillar2bLlmControlReport {
        model_id: resolved_model,
        endpoint: format!("http://{addr}{path}"),
        model_size_mib,
        lme_s_neuroaxis_matched: lme_s_neuro,
        lme_s_llm_rag: lme_s_llm,
        locomo_neuroaxis_matched: locomo_neuro,
        locomo_llm_rag: locomo_llm,
        samples,
    })
}

// ---------------------------------------------------------------------------
// Suite Entrypoint
// ---------------------------------------------------------------------------

pub fn run_pillar2b_bench(cfg: &Pillar2bBenchConfig) -> Result<Pillar2bBenchReport, WorkspaceError> {
    let t0 = Instant::now();
    let mut hygiene = Pillar2bHygieneReport::default();
    let mut samples = Vec::new();
    let tmp = TempDirGuard::new("part_c")?;

    let (live_mem, live_mem_path) = if let Some(ref sdir) = cfg.session_dir {
        let p = sdir.join("memory.cbor");
        if p.is_file() {
            hygiene.live_session_sha256_before = file_hash_hex(&p);
            let m = AssociativeMemory::load_cbor(&p)
                .map_err(|e| WorkspaceError::Store(format!("load live session: {e}")))?;
            hygiene.live_session_used = true;
            (Some(m), Some(p))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let live_ref = live_mem.as_ref();

    let part_a_naive =
        run_part_a_arm(PartAMode::NaiveAppendNoAgm, cfg.part_a_epochs, cfg.seed, &mut samples)?;
    let (part_a_no_sleep, part_a_full) = if cfg.step0_only {
        (None, None)
    } else {
        let ns =
            run_part_a_arm(PartAMode::NoSleepAgmOnly, cfg.part_a_epochs, cfg.seed, &mut samples)?;
        let fl =
            run_part_a_arm(PartAMode::ContinualFull, cfg.part_a_epochs, cfg.seed, &mut samples)?;
        (Some(ns), Some(fl))
    };

    let part_b_day1 = run_part_b_arm(PartBMode::Day1Fresh, cfg.seed, &mut hygiene, &mut samples)?;
    let (part_b_day30_no_sleep, part_b_day30_full) = if cfg.step0_only {
        (None, None)
    } else {
        let ns = run_part_b_arm(PartBMode::Day30NoSleep, cfg.seed, &mut hygiene, &mut samples)?;
        let fl = run_part_b_arm(PartBMode::Day30Accumulated, cfg.seed, &mut hygiene, &mut samples)?;
        (Some(ns), Some(fl))
    };

    let lme_oracle_path = cfg.bench_dir.join("longmemeval").join("longmemeval_oracle.json");
    let lme_s_path = cfg.bench_dir.join("longmemeval").join("longmemeval_s_cleaned.json");
    let locomo_path = cfg.bench_dir.join("locomo").join("locomo10.json");

    let run_oracle = matches!(cfg.lme_split, LmeSplitMode::Oracle | LmeSplitMode::Both);
    let run_s = matches!(cfg.lme_split, LmeSplitMode::S | LmeSplitMode::Both);

    let (mut lme_oracle_lex, mut lme_oracle_step0, mut lme_oracle_full) = (None, None, None);
    if run_oracle && lme_oracle_path.is_file() {
        let items = load_lme_items(&lme_oracle_path)?;
        lme_oracle_lex = Some(evaluate_lme2b("oracle", &items, PartCArm::LexicalBm25, None, live_ref, tmp.path(), &mut samples));
        lme_oracle_step0 = Some(evaluate_lme2b("oracle", &items, PartCArm::Step0Multiview, None, live_ref, tmp.path(), &mut samples));
        if !cfg.step0_only {
            lme_oracle_full = Some(evaluate_lme2b("oracle", &items, PartCArm::Pillar2bFull, None, live_ref, tmp.path(), &mut samples));
        }
        // `items` dropped here before streaming `longmemeval_s_cleaned.json`.
    }

    let lme_s_path_opt = (run_s && lme_s_path.is_file()).then_some(lme_s_path.as_path());
    let (mut lme_s_lex, mut lme_s_step0, mut lme_s_full) = (None, None, None);
    if let Some(s_path) = lme_s_path_opt {
        let (lx, s0, fl) = evaluate_lme_s_streaming(
            s_path,
            !cfg.step0_only,
            live_ref,
            tmp.path(),
            &mut samples,
        )?;
        lme_s_lex = Some(lx);
        lme_s_step0 = Some(s0);
        lme_s_full = fl;
    }

    let locomo_convs: Option<Vec<LoCoMoConvRaw>> = if locomo_path.is_file() {
        let raw = fs::read_to_string(&locomo_path)
            .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", locomo_path.display())))?;
        Some(
            serde_json::from_str(&raw)
                .map_err(|e| WorkspaceError::Store(format!("parse locomo10.json: {e}")))?,
        )
    } else {
        None
    };

    let (mut locomo_lex, mut locomo_step0, mut locomo_full) = (None, None, None);
    if let Some(ref convs) = locomo_convs {
        locomo_lex = Some(evaluate_locomo2b(convs, PartCArm::LexicalBm25, None, live_ref, tmp.path(), &mut samples));
        locomo_step0 = Some(evaluate_locomo2b(convs, PartCArm::Step0Multiview, None, live_ref, tmp.path(), &mut samples));
        if !cfg.step0_only {
            locomo_full = Some(evaluate_locomo2b(convs, PartCArm::Pillar2bFull, None, live_ref, tmp.path(), &mut samples));
        }
    }

    let llm_control = if !cfg.step0_only {
        if let (Some(url), Some(model)) = (cfg.llm_url.as_deref(), cfg.llm_model.as_deref()) {
            Some(
                run_pillar2b_local_llm_control(
                    url,
                    model,
                    cfg.llm_model_mib,
                    lme_s_path_opt,
                    locomo_convs.as_deref(),
                    cfg.llm_max_lme,
                    cfg.llm_max_locomo,
                    live_ref,
                    tmp.path(),
                )
                .map_err(WorkspaceError::Store)?,
            )
        } else {
            None
        }
    } else {
        None
    };

    hygiene.raw_id_leaks_total += part_a_naive.thought_ir_raw_id_leaks
        + part_a_full.as_ref().map(|r| r.thought_ir_raw_id_leaks).unwrap_or(0)
        + lme_oracle_full.as_ref().map(|r| r.thought_ir_raw_id_leaks).unwrap_or(0)
        + lme_s_full.as_ref().map(|r| r.thought_ir_raw_id_leaks).unwrap_or(0)
        + locomo_full.as_ref().map(|r| r.thought_ir_raw_id_leaks).unwrap_or(0);
    if let Some(ref p) = live_mem_path {
        hygiene.live_session_sha256_after = file_hash_hex(p);
    }
    hygiene.peak_rss_mib = read_rss_mib();

    Ok(Pillar2bBenchReport {
        suite: M132B_SUITE_VERSION.to_string(),
        seed: cfg.seed,
        total_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        part_a_naive,
        part_a_no_sleep,
        part_a_full,
        part_b_day1,
        part_b_day30_no_sleep,
        part_b_day30_full,
        lme_oracle_lex,
        lme_oracle_step0,
        lme_oracle_full,
        lme_s_lex,
        lme_s_step0,
        lme_s_full,
        locomo_lex,
        locomo_step0,
        locomo_full,
        llm_control,
        hygiene,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m132b_2_part_a_hardened_nl_engine_stream_and_m67_quarantine() {
        let mut samples = Vec::new();
        let naive =
            run_part_a_arm(PartAMode::NaiveAppendNoAgm, 1_024, 132, &mut samples).expect("naive");
        let full =
            run_part_a_arm(PartAMode::ContinualFull, 1_024, 132, &mut samples).expect("full");
        assert_eq!(naive.corpus_attacks_issued, 160);
        assert_eq!(full.corpus_attacks_issued, 160);
        assert_eq!(naive.dict_protection_pct, 100.0);
        assert_eq!(full.dict_protection_pct, 100.0);
        assert_eq!(full.human_protection_pct, 100.0);
        assert_eq!(full.direct_edit_pct, 100.0);
        assert_eq!(full.stale_retained_count, 0);
        assert_eq!(full.ripple_retraction_pct, 100.0);
        assert_eq!(full.ripple_new_derivation_pct, 100.0);
        assert!(
            full.nl_qa_thought_ir_acc_pct >= 95.0,
            "nl_qa={}",
            full.nl_qa_thought_ir_acc_pct
        );
        assert_eq!(full.provenance_m67_leaks, 0);
        assert_eq!(full.quarantine_leaks, 0);
        assert_eq!(full.spurious_noise_promoted, 0);
        assert_eq!(full.thought_ir_raw_id_leaks, 0);
        assert!(
            full.evicted_episode_recall_pct >= 90.0,
            "ev_rec={}",
            full.evicted_episode_recall_pct
        );
    }

    #[test]
    fn m132b_3_part_b_novel_pipelines_and_shared_weight_replay_prevent_forgetting() {
        let mut hygiene = Pillar2bHygieneReport::default();
        let mut samples = Vec::new();
        let day1 =
            run_part_b_arm(PartBMode::Day1Fresh, 132, &mut hygiene, &mut samples).expect("day1");
        let ns =
            run_part_b_arm(PartBMode::Day30NoSleep, 132, &mut hygiene, &mut samples).expect("ns");
        let full = run_part_b_arm(PartBMode::Day30Accumulated, 132, &mut hygiene, &mut samples)
            .expect("full");
        assert_eq!(full.day31_pipeline_overlap_count, 0);
        assert!(full.day31_overall_pct >= 85.0, "d31={}", full.day31_overall_pct);
        assert!(full.day31_overall_pct >= day1.day31_overall_pct + 40.0);
        assert!(
            full.bwt_recognition_pct >= -2.0,
            "rec_bwt={}",
            full.bwt_recognition_pct
        );
        assert!(
            full.bwt_recognition_pct >= ns.bwt_recognition_pct,
            "replay={} should beat/match no_sleep={}",
            full.bwt_recognition_pct,
            ns.bwt_recognition_pct
        );
        assert!(full.invented_programs >= 3);
        assert!(full.max_abstraction_level >= 2);
        assert_eq!(full.noise_skills_minted, 0);
        assert!(full.cbor_v4_reload_parity);
        assert!(hygiene.tom_diff && hygiene.tom_compression_pct >= 50.0);
        assert_eq!(hygiene.raw_id_leaks_total, 0);
    }

    #[test]
    fn m132b_4_part_c_memory_native_bitemporal_agm_and_real_thought_ir() {
        let tmp = TempDirGuard::new("m132b_4").expect("tmp");
        let items = vec![
            LmeItem {
                question_id: "q_ku".to_string(),
                question_type: "knowledge-update".to_string(),
                question: "Where do I live now?".to_string(),
                answer: serde_json::json!("Seattle"),
                question_date: Some("2023/06/10 (Sat) 12:00".to_string()),
                haystack_dates: vec![
                    "2023/01/05 (Thu) 10:00".to_string(),
                    "2023/05/12 (Fri) 18:00".to_string(),
                ],
                haystack_sessions: vec![
                    vec![LmeTurn {
                        role: "user".to_string(),
                        content: "I live in Austin near downtown.".to_string(),
                        has_answer: Some(false),
                    }],
                    vec![LmeTurn {
                        role: "user".to_string(),
                        content: "Actually, I moved to Seattle last month!".to_string(),
                        has_answer: Some(true),
                    }],
                ],
            },
            LmeItem {
                question_id: "q_abs".to_string(),
                question_type: "single-session-user".to_string(),
                question: "What is my submarine license number?".to_string(),
                answer: serde_json::json!("unanswerable"),
                question_date: Some("2023/06/10 (Sat) 12:00".to_string()),
                haystack_dates: vec!["2023/01/05 (Thu) 10:00".to_string()],
                haystack_sessions: vec![vec![LmeTurn {
                    role: "user".to_string(),
                    content: "I live in Austin and drink coffee every morning.".to_string(),
                    has_answer: Some(false),
                }]],
            },
        ];
        let mut samples = Vec::new();
        let rep = evaluate_lme2b(
            "unit",
            &items,
            PartCArm::Pillar2bFull,
            None,
            None,
            tmp.path(),
            &mut samples,
        );
        assert_eq!(rep.knowledge_update_pct, 100.0);
        assert_eq!(rep.abstention_pct, 100.0);
        assert_eq!(rep.thought_ir_raw_id_leaks, 0);
        assert!(
            rep.thought_ir_ans_match_pct >= 99.0,
            "match={} samples={samples:?}",
            rep.thought_ir_ans_match_pct
        );
        assert!(!samples.is_empty());
        assert!(!samples[0].contains("recalled_memory_evidence"));
    }

    #[test]
    fn m132c_3_pillar2b_facet_scoped_supersession_and_streaming_lme_parity() {
        let tmp = TempDirGuard::new("m132c_facet_stream").expect("tmp");
        let arch = tmp.path().join("facet.cborlog");
        let en = LanguageTag::en();
        let mut nm = NativeConversationMemory::new(&arch);
        let df: HashMap<&str, usize> = HashMap::new();

        // Unrelated HasProperty turns must NOT cross-supersede each other.
        let t0: HashSet<String> = extract_stemmed_tokens("I bought a guitar yesterday.").into_iter().collect();
        let t1: HashSet<String> = extract_stemmed_tokens("I bought a laptop today.").into_iter().collect();
        nm.ingest_turn(0, true, "I bought a guitar yesterday.", 10.0, &t0, &df, &[], None, &en);
        nm.ingest_turn(1, true, "I bought a laptop today.", 34.0, &t1, &df, &[], None, &en);
        assert!(
            nm.latest_successor(0).is_none(),
            "unrelated guitar and laptop purchases must not supersede each other"
        );

        // Same-facet functional update (residence) MUST supersede.
        let t2: HashSet<String> = extract_stemmed_tokens("I live in Boston.").into_iter().collect();
        let t3: HashSet<String> = extract_stemmed_tokens("I moved to Seattle.").into_iter().collect();
        nm.ingest_turn(2, true, "I live in Boston.", 50.0, &t2, &df, &[], None, &en);
        nm.ingest_turn(3, true, "I moved to Seattle.", 90.0, &t3, &df, &[], None, &en);
        assert_eq!(nm.latest_successor(2).map(|(idx, _)| idx), Some(3));

        // Streaming JSON sequence reader matches load_lme_items identically.
        let json_path = tmp.path().join("mini_lme.json");
        let raw = r#"[
          {"question_id":"q1","question_type":"knowledge-update","question":"Where do I live?","answer":"Seattle","question_date":"2023/05/10 (Wed) 10:00","haystack_dates":["2023/05/01 (Mon) 10:00"],"haystack_sessions":[[{"role":"user","content":"I moved to Seattle.","has_answer":true}]]},
          {"question_id":"q2_abs","question_type":"single-session-user","question":"What is my pet name?","answer":"unknown","haystack_dates":["2023/05/02 (Tue) 10:00"],"haystack_sessions":[[{"role":"user","content":"I like coffee.","has_answer":false}]]}
        ]"#;
        fs::write(&json_path, raw).expect("write mini json");
        let loaded = load_lme_items(&json_path).expect("load");
        let mut streamed = Vec::new();
        stream_json_seq::<LmeItem, _>(&json_path, |_, it| streamed.push(it)).expect("stream");
        assert_eq!(loaded.len(), streamed.len());
        assert_eq!(loaded[0].question_id, streamed[0].question_id);
        assert_eq!(loaded[1].question_id, streamed[1].question_id);
    }
}
