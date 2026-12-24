//! Suite J: Frontier Commonsense, Science & Long-Term Memory Benchmarks (`PIQA`, `CommonsenseQA`,
//! `WinoGrande`, `ARC-Easy`, `ARC-Challenge`, and `LongMemEval`).
//!
//! Pure non-LLM discriminative cognitive evaluation using `neuroaxis`'s own `AssociativeMemory`
//! (ConceptNet 5 + WordNet typed relations & Hebbian synapses), `ContextualTextEncoder`
//! (Plane-1 self-attention + JEPA sentence coherence), `ConceptualGroundingModel`
//! (`DefinitionProjector`), and isolated in-memory timestamped episodic retrieval — zero
//! external LLMs, zero dataset-specific hardcoding, strictly read-only on the live mind.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::prelude::{Device, Module, Tensor};
use burn::tensor::TensorData;
use neuroaxis_core::{
    ConceptId, LanguageTag, NUM_FUTURE_BRANCHES, SemanticRelationKind, cosine_similarity,
    l2_normalize, singularize_en_lemma,
};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextEncoder, ContextualTextMeta, PlausibilityScorer,
    SenseHead, encode_raw_glosses_matrix, features::tokenize_ordered_words, maxsim,
};
use neuroaxis_memory::{AssociativeMemory, is_non_inducible_function_word};
use serde::{Deserialize, Serialize};

use crate::declarative_index::DeclarativeMemoryIndex;
use crate::model::{WorkspaceModel, WorkspaceProfile};
use crate::text_multiview::{
    ByteTrigramIndex, RRF_WEIGHTS_2VIEW, RRF_WEIGHTS_3VIEW, rrf_rank, rrf_rank_weighted,
};

/// Per-benchmark multiple-choice accuracy stats (`PIQA`, `CommonsenseQA`, `WinoGrande`, `ARC`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McqBenchStats {
    pub name: String,
    pub correct: usize,
    pub total: usize,
    pub accuracy: f32,
    pub chance_baseline: f32,
    pub used_contextual_text: bool,
    pub used_grounding_projector: bool,
    #[serde(default)]
    pub used_plausibility_head: bool,
    #[serde(default)]
    pub used_jepa2_deliberation: bool,
    #[serde(default)]
    pub in_ontology_count: usize,
    #[serde(default)]
    pub in_ontology_correct: usize,
    #[serde(default)]
    pub out_of_ontology_count: usize,
    #[serde(default)]
    pub out_of_ontology_correct: usize,
}

/// Honest A/B deliberation-depth ablation stats for `JEPA-2 Core v3` (`M55`, `R-089`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeliberationDepthAblation {
    pub items_evaluated: usize,
    pub pure_jepa2_t1: f32,
    pub pure_jepa2_t4: f32,
    pub pure_jepa2_t6: f32,
    pub high_disp_count: usize,
    pub high_disp_t1: f32,
    pub high_disp_t4: f32,
    pub high_disp_t6: f32,
    pub mean_slot_drift_t1_t6: f32,
}

/// Per-track breakdown for `LongMemEval` (`single-session-user`, `knowledge-update`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongMemEvalTrackStats {
    pub track: String,
    pub count: usize,
    pub recall_at_5: f32,
    pub answer_in_top5_rate: f32,
}

/// Long-term multi-session episodic memory evaluation stats (`LongMemEval`, ICLR 2025).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongMemEvalStats {
    pub total_evaluated: usize,
    pub answerable_count: usize,
    pub abstention_count: usize,
    pub recall_at_5: f32,
    pub answer_in_top5_rate: f32,
    pub knowledge_update_acc: Option<f32>,
    pub temporal_reasoning_acc: Option<f32>,
    pub abstention_acc: Option<f32>,
    pub balanced_abstention_acc: Option<f32>,
    #[serde(default)]
    pub tracks: Vec<LongMemEvalTrackStats>,
}

/// Per-category & aggregate scorecard for LoCoMo LLM-free evidence-turn retrieval (`M72`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LoCoMoStats {
    pub conversations: usize,
    pub total_items: usize,
    pub non_adv_items: usize,
    pub adv_items: usize,
    pub recall_at_1: f32,
    pub recall_at_5: f32,
    pub recall_at_10: f32,
    pub full_recall_at_5: f32,
    pub cat1_single_hop_r5: f32,
    pub cat2_temporal_r5: f32,
    pub cat3_open_domain_r5: f32,
    pub cat4_multi_hop_r5: f32,
    pub cat5_adversarial_r5: f32,
    pub used_contextual_text: bool,
    pub used_grounding_projector: bool,
    /// Largest per-conversation byte-trigram index, and mean CPU time to score one question
    /// (`M118`; `0` unless `text_multiview` is on).
    pub sparse_index_kib: f32,
    pub sparse_query_us: f32,
}

/// Aggregate Suite J frontier intelligence & long-term memory scorecard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierBenchmarksStats {
    pub piqa: Option<McqBenchStats>,
    pub csqa: Option<McqBenchStats>,
    pub winogrande: Option<McqBenchStats>,
    pub arc_easy: Option<McqBenchStats>,
    pub arc_challenge: Option<McqBenchStats>,
    #[serde(default)]
    pub mmlu_pro: Option<McqBenchStats>,
    pub longmemeval: Option<LongMemEvalStats>,
    #[serde(default)]
    pub locomo: Option<LoCoMoStats>,
    pub mcq_macro_accuracy: Option<f32>,
    pub elapsed_secs: f32,
}

/// Normalized multiple-choice question item shared across PIQA, CSQA, WinoGrande, and ARC.
#[derive(Debug, Clone)]
pub struct McqItem {
    pub prompt: String,
    pub choices: Vec<String>,
    pub gold_idx: usize,
    pub is_fill_in_blank: bool,
}

/// Runs all available Suite J frontier benchmarks found under `bench_dir` strictly read-only.
#[allow(clippy::too_many_arguments)]
pub fn run_frontier_benchmarks(
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    text_multiview: bool,
    sense_head: Option<&SenseHead>,
    plausibility: Option<&PlausibilityScorer>,
    declarative_index: Option<&DeclarativeMemoryIndex>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    workspace_model: Option<&WorkspaceModel>,
    deliberation_think_steps: usize,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
    max_mcq_per_bench: usize,
    max_longmemeval_items: usize,
    max_locomo_items: usize,
) -> Option<FrontierBenchmarksStats> {
    let t0 = Instant::now();
    let graph_idx = MemoryGraphIndex::build(memory);

    let piqa = load_piqa(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items_with_graph(
            "PIQA",
            &items,
            memory,
            &graph_idx,
            grounding,
            contextual_text,
            plausibility,
            declarative_index,
            word_lookup,
            workspace_model,
            deliberation_think_steps,
            device,
            dim,
        )
    });
    let csqa = load_csqa(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items_with_graph(
            "CommonsenseQA",
            &items,
            memory,
            &graph_idx,
            grounding,
            contextual_text,
            plausibility,
            declarative_index,
            word_lookup,
            workspace_model,
            deliberation_think_steps,
            device,
            dim,
        )
    });
    let winogrande = load_winogrande(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items_with_graph(
            "WinoGrande",
            &items,
            memory,
            &graph_idx,
            grounding,
            contextual_text,
            plausibility,
            declarative_index,
            word_lookup,
            workspace_model,
            deliberation_think_steps,
            device,
            dim,
        )
    });
    let arc_easy = load_arc(bench_dir, "arc_easy_test.jsonl", max_mcq_per_bench).map(|items| {
        evaluate_mcq_items_with_graph(
            "ARC-Easy",
            &items,
            memory,
            &graph_idx,
            grounding,
            contextual_text,
            plausibility,
            declarative_index,
            word_lookup,
            workspace_model,
            deliberation_think_steps,
            device,
            dim,
        )
    });
    let arc_challenge =
        load_arc(bench_dir, "arc_challenge_test.jsonl", max_mcq_per_bench).map(|items| {
            evaluate_mcq_items_with_graph(
                "ARC-Challenge",
                &items,
                memory,
                &graph_idx,
                grounding,
                contextual_text,
                plausibility,
                declarative_index,
                word_lookup,
                workspace_model,
                deliberation_think_steps,
                device,
                dim,
            )
        });
    let mmlu_pro = load_mmlu_pro(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items_with_graph(
            "MMLU-Pro",
            &items,
            memory,
            &graph_idx,
            grounding,
            contextual_text,
            plausibility,
            declarative_index,
            word_lookup,
            workspace_model,
            deliberation_think_steps,
            device,
            dim,
        )
    });
    let longmemeval = evaluate_longmemeval(
        memory,
        grounding,
        contextual_text,
        text_multiview,
        sense_head,
        word_lookup,
        bench_dir,
        device,
        dim,
        max_longmemeval_items,
    );
    let locomo = evaluate_locomo(
        memory,
        grounding,
        contextual_text,
        text_multiview,
        sense_head,
        word_lookup,
        bench_dir,
        device,
        dim,
        max_locomo_items,
    );

    if piqa.is_none()
        && csqa.is_none()
        && winogrande.is_none()
        && arc_easy.is_none()
        && arc_challenge.is_none()
        && mmlu_pro.is_none()
        && longmemeval.is_none()
        && locomo.is_none()
    {
        return None;
    }

    let mcq_accs: Vec<f32> = [&piqa, &csqa, &winogrande, &arc_easy, &arc_challenge, &mmlu_pro]
        .into_iter()
        .flatten()
        .map(|m| m.accuracy)
        .collect();
    let mcq_macro_accuracy = if mcq_accs.is_empty() {
        None
    } else {
        Some(mcq_accs.iter().sum::<f32>() / (mcq_accs.len() as f32))
    };

    Some(FrontierBenchmarksStats {
        piqa,
        csqa,
        winogrande,
        arc_easy,
        arc_challenge,
        mmlu_pro,
        longmemeval,
        locomo,
        mcq_macro_accuracy,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    })
}

// ============================================================================
// Dataset Loaders (PIQA, CommonsenseQA, WinoGrande, ARC-E/C, LongMemEval)
// ============================================================================

#[derive(Deserialize)]
struct PiqaRow {
    goal: String,
    sol1: String,
    sol2: String,
}

pub fn load_piqa(bench_dir: &Path, max_items: usize) -> Option<Vec<McqItem>> {
    let dir = bench_dir.join("piqa");
    let raw_q = fs::read_to_string(dir.join("valid.jsonl")).ok()?;
    let raw_l = fs::read_to_string(dir.join("valid-labels.lst")).ok()?;
    let mut items = Vec::new();
    for (qline, lline) in raw_q.lines().zip(raw_l.lines()) {
        if items.len() >= max_items {
            break;
        }
        let Ok(row) = serde_json::from_str::<PiqaRow>(qline) else {
            continue;
        };
        let Ok(gold) = lline.trim().parse::<usize>() else {
            continue;
        };
        if gold > 1 {
            continue;
        }
        items.push(McqItem {
            prompt: row.goal,
            choices: vec![row.sol1, row.sol2],
            gold_idx: gold,
            is_fill_in_blank: false,
        });
    }
    (!items.is_empty()).then_some(items)
}

#[derive(Deserialize)]
struct CsqaChoice {
    label: String,
    text: String,
}

#[derive(Deserialize)]
struct CsqaQuestion {
    stem: String,
    choices: Vec<CsqaChoice>,
}

#[derive(Deserialize)]
struct CsqaRow {
    #[serde(rename = "answerKey")]
    answer_key: String,
    question: CsqaQuestion,
}

pub fn load_csqa(bench_dir: &Path, max_items: usize) -> Option<Vec<McqItem>> {
    let raw = fs::read_to_string(bench_dir.join("csqa").join("dev_rand_split.jsonl")).ok()?;
    let mut items = Vec::new();
    for line in raw.lines() {
        if items.len() >= max_items {
            break;
        }
        let Ok(row) = serde_json::from_str::<CsqaRow>(line) else {
            continue;
        };
        let Some(gold_idx) = row
            .question
            .choices
            .iter()
            .position(|c| c.label.trim().eq_ignore_ascii_case(row.answer_key.trim()))
        else {
            continue;
        };
        let choices: Vec<String> = row.question.choices.into_iter().map(|c| c.text).collect();
        if choices.len() < 2 {
            continue;
        }
        items.push(McqItem {
            prompt: row.question.stem,
            choices,
            gold_idx,
            is_fill_in_blank: false,
        });
    }
    (!items.is_empty()).then_some(items)
}

#[derive(Deserialize)]
struct WinoRow {
    sentence: String,
    option1: String,
    option2: String,
    answer: String,
}

pub fn load_winogrande(bench_dir: &Path, max_items: usize) -> Option<Vec<McqItem>> {
    let raw = fs::read_to_string(bench_dir.join("winogrande").join("dev.jsonl")).ok()?;
    let mut items = Vec::new();
    for line in raw.lines() {
        if items.len() >= max_items {
            break;
        }
        let Ok(row) = serde_json::from_str::<WinoRow>(line) else {
            continue;
        };
        let gold_idx = match row.answer.trim() {
            "1" => 0,
            "2" => 1,
            _ => continue,
        };
        items.push(McqItem {
            prompt: row.sentence,
            choices: vec![row.option1, row.option2],
            gold_idx,
            is_fill_in_blank: true,
        });
    }
    (!items.is_empty()).then_some(items)
}

#[derive(Deserialize)]
struct ArcChoices {
    text: Vec<String>,
    label: Vec<String>,
}

#[derive(Deserialize)]
struct ArcRow {
    question: String,
    choices: ArcChoices,
    #[serde(rename = "answerKey")]
    answer_key: String,
}

#[derive(Deserialize)]
struct MmluProRow {
    question: String,
    options: Vec<String>,
    answer_index: usize,
}

pub fn load_mmlu_pro(bench_dir: &Path, max_items: usize) -> Option<Vec<McqItem>> {
    let raw = fs::read_to_string(bench_dir.join("mmlu_pro").join("mmlu_pro_test.jsonl")).ok()?;
    let mut items = Vec::new();
    for line in raw.lines() {
        if items.len() >= max_items {
            break;
        }
        let Ok(row) = serde_json::from_str::<MmluProRow>(line) else {
            continue;
        };
        if row.options.len() < 2 || row.answer_index >= row.options.len() {
            continue;
        }
        items.push(McqItem {
            prompt: row.question,
            choices: row.options,
            gold_idx: row.answer_index,
            is_fill_in_blank: false,
        });
    }
    (!items.is_empty()).then_some(items)
}

pub fn load_arc(bench_dir: &Path, filename: &str, max_items: usize) -> Option<Vec<McqItem>> {
    let raw = fs::read_to_string(bench_dir.join("arc").join(filename)).ok()?;
    let mut items = Vec::new();
    for line in raw.lines() {
        if items.len() >= max_items {
            break;
        }
        let Ok(row) = serde_json::from_str::<ArcRow>(line) else {
            continue;
        };
        if row.choices.text.len() < 2 || row.choices.text.len() != row.choices.label.len() {
            continue;
        }
        let Some(gold_idx) = row
            .choices
            .label
            .iter()
            .position(|lbl| lbl.trim().eq_ignore_ascii_case(row.answer_key.trim()))
        else {
            continue;
        };
        items.push(McqItem {
            prompt: row.question,
            choices: row.choices.text,
            gold_idx,
            is_fill_in_blank: false,
        });
    }
    (!items.is_empty()).then_some(items)
}

// ============================================================================
// Pure Non-LLM Discriminative MCQ Scorer
// ============================================================================

/// Extracts normalized English content words (filtering stop/function words).
fn extract_content_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        let tok = raw.trim_matches('\'').to_ascii_lowercase();
        if tok.len() < 2 {
            continue;
        }
        if is_non_inducible_function_word(&tok) {
            continue;
        }
        out.push(tok);
    }
    out
}

/// Returns true if a question stem contains an explicit negation cue inverting polarity.
pub fn has_negation_polarity(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    let padded = format!(" {lower} ");
    [
        " not ",
        " never ",
        " except ",
        " least ",
        " without ",
        " cannot ",
        " can't ",
        " doesn't ",
        " don't ",
        " isn't ",
        " aren't ",
        " wouldn't ",
        " false ",
        " incorrect ",
    ]
    .iter()
    .any(|cue| padded.contains(cue))
}

/// Computes contrastive choice spans: words in `choices[idx]` that do NOT appear in EVERY other
/// choice of the same question (falling back to the full choice if all tokens are shared).
pub fn contrastive_choice_span(choices: &[String], idx: usize) -> String {
    let Some(target) = choices.get(idx) else {
        return String::new();
    };
    if choices.len() < 2 {
        return target.clone();
    }
    let choice_sets: Vec<HashSet<String>> = choices
        .iter()
        .map(|c| extract_content_tokens(c).into_iter().collect())
        .collect();
    let target_toks = extract_content_tokens(target);
    let diff: Vec<String> = target_toks
        .into_iter()
        .filter(|tok| {
            !choice_sets
                .iter()
                .enumerate()
                .all(|(j, set)| j == idx || set.contains(tok))
        })
        .collect();
    if diff.is_empty() {
        target.clone()
    } else {
        diff.join(" ")
    }
}

/// For fill-in-the-blank items (`WinoGrande`), extracts the local predicate clause around `_`,
/// stripping out both candidate option names so scoring focuses on predicate-role compatibility.
fn winogrande_predicate_context(sentence: &str, choices: &[String]) -> String {
    let after = sentence
        .split_once('_')
        .map(|(_, rhs)| rhs.trim())
        .unwrap_or(sentence);
    let option_words: HashSet<String> = choices
        .iter()
        .flat_map(|c| extract_content_tokens(c))
        .collect();
    let kept: Vec<String> = extract_content_tokens(after)
        .into_iter()
        .filter(|w| !option_words.contains(w))
        .collect();
    if kept.is_empty() {
        after.to_string()
    } else {
        kept.join(" ")
    }
}

/// Precomputed read-only reverse adjacency & IDF weights over `AssociativeMemory` (`M53a`).
struct MemoryGraphIndex {
    incoming_rels: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId, f32)>>,
    concept_idf: HashMap<ConceptId, f32>,
    gloss_tok_idf: HashMap<String, f32>,
}

impl MemoryGraphIndex {
    fn build(memory: &AssociativeMemory) -> Self {
        let mut incoming_rels: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId, f32)>> =
            HashMap::new();
        let mut deg: HashMap<ConceptId, usize> = HashMap::new();
        let mut gloss_df: HashMap<String, usize> = HashMap::new();
        let mut n_gloss_docs = 0usize;

        for &raw_cid in memory.concept_order() {
            let cid = memory.canonical_id(raw_cid);
            if memory.is_quarantined(cid) {
                continue;
            }
            let rels = memory.relations_for(cid);
            if !rels.is_empty() {
                *deg.entry(cid).or_insert(0) += rels.len();
                for (kind, target, weight) in rels {
                    *deg.entry(target).or_insert(0) += 1;
                    incoming_rels
                        .entry(target)
                        .or_default()
                        .push((kind, cid, weight));
                }
            }
            if let Some(def) = memory.concept(cid).and_then(|n| n.definition.as_deref()) {
                let clean = def.split(';').next().unwrap_or(def);
                let mut seen = HashSet::new();
                for t in extract_content_tokens(clean).into_iter().take(12) {
                    let s = singularize_en_lemma(&t);
                    if seen.insert(s.clone()) {
                        *gloss_df.entry(s).or_insert(0) += 1;
                    }
                }
                n_gloss_docs += 1;
            }
        }

        let n_concepts = (memory.concept_count().max(1)) as f32;
        let mut concept_idf = HashMap::with_capacity(deg.len());
        for (cid, d) in deg {
            concept_idf.insert(cid, (1.0 + n_concepts / (1.0 + d as f32)).ln());
        }

        let n_g = (n_gloss_docs.max(1)) as f32;
        let mut gloss_tok_idf = HashMap::with_capacity(gloss_df.len());
        for (tok, df) in gloss_df {
            gloss_tok_idf.insert(tok, (1.0 + n_g / (1.0 + df as f32)).ln());
        }

        Self {
            incoming_rels,
            concept_idf,
            gloss_tok_idf,
        }
    }

    fn cid_idf(&self, cid: ConceptId) -> f32 {
        self.concept_idf.get(&cid).copied().unwrap_or(2.5)
    }

    fn gloss_idf(&self, tok: &str) -> f32 {
        self.gloss_tok_idf.get(tok).copied().unwrap_or(1.5)
    }
}

/// Resolves content tokens (matching trigrams and bigrams before unigrams) to up to
/// `max_per_word` canonical `ConceptId`s with rank-decay weights (`1.0 / (1.0 + 0.35 * rank)`).
fn resolve_concepts_weighted(
    memory: &AssociativeMemory,
    text: &str,
    max_per_word: usize,
) -> Vec<(ConceptId, f32)> {
    let en = LanguageTag::en();
    let mut best_w: HashMap<ConceptId, f32> = HashMap::new();
    let mut order: Vec<ConceptId> = Vec::new();
    let mut push_key = |key: &str, boost: f32| -> bool {
        if let Some(entries) = memory.lookup_lexeme(&en, key) {
            for (rank, &(cid, _)) in entries.iter().take(max_per_word).enumerate() {
                let w = boost / (1.0 + 0.35 * (rank as f32));
                if let Some(prev) = best_w.get_mut(&cid) {
                    if w > *prev {
                        *prev = w;
                    }
                } else {
                    best_w.insert(cid, w);
                    order.push(cid);
                }
            }
            return !entries.is_empty();
        }
        false
    };

    // First scan raw ordered words for multi-word WordNet/ConceptNet compounds (trigrams & bigrams)
    let raw_words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect();
    for win in [3usize, 2] {
        if raw_words.len() >= win {
            for w in raw_words.windows(win) {
                let spaced = w.join(" ");
                if !push_key(&spaced, 1.25) {
                    let underscored = w.join("_");
                    let _ = push_key(&underscored, 1.25);
                }
            }
        }
    }

    for tok in extract_content_tokens(text) {
        if !push_key(&tok, 1.0) {
            let sing = singularize_en_lemma(&tok);
            if sing != tok {
                let _ = push_key(&sing, 0.95);
            }
        }
    }
    order
        .into_iter()
        .filter_map(|cid| best_w.get(&cid).map(|&w| (cid, w)))
        .collect()
}

fn resolve_concepts(memory: &AssociativeMemory, text: &str, max_per_word: usize) -> Vec<ConceptId> {
    resolve_concepts_weighted(memory, text, max_per_word)
        .into_iter()
        .map(|(cid, _)| cid)
        .collect()
}

/// General linguistic wh-word -> semantic relation affinity multiplier (zero dataset hardcoding).
fn question_relation_affinity(prompt_lower: &str, kind: SemanticRelationKind) -> f32 {
    let padded = format!(" {prompt_lower} ");
    let is_where = padded.contains(" where ") || padded.contains(" location ") || padded.contains(" place ");
    let is_why = padded.contains(" why ") || padded.contains(" cause") || padded.contains(" result") || padded.contains(" explain");
    let is_used = padded.contains(" used ") || padded.contains(" tool ") || padded.contains(" equipment ") || padded.contains(" for ");
    let is_kind = padded.contains(" kind ") || padded.contains(" type ") || padded.contains(" example ");
    let is_part = padded.contains(" made ") || padded.contains(" part ") || padded.contains(" consist");

    match kind {
        SemanticRelationKind::LocatedIn if is_where => 1.6,
        SemanticRelationKind::PartOf | SemanticRelationKind::Meronym if is_where || is_part => 1.5,
        SemanticRelationKind::Causes | SemanticRelationKind::DependsOn if is_why => 1.6,
        SemanticRelationKind::UsedFor if is_used => 1.6,
        SemanticRelationKind::Hypernym | SemanticRelationKind::Hyponym if is_kind => 1.5,
        SemanticRelationKind::HasProperty if is_part => 1.4,
        _ => 1.0,
    }
}

fn collect_concept_gloss_tokens(
    memory: &AssociativeMemory,
    ids: &[(ConceptId, f32)],
    max_per_concept: usize,
) -> HashSet<String> {
    let en = LanguageTag::en();
    let mut toks = HashSet::new();
    for &(cid, _) in ids {
        let lbl = memory.label_for(cid, &en);
        for t in extract_content_tokens(&lbl.replace('_', " ")) {
            toks.insert(singularize_en_lemma(&t));
        }
        if let Some(def) = memory.concept(cid).and_then(|n| n.definition.as_deref()) {
            let clean = def.split(';').next().unwrap_or(def);
            for t in extract_content_tokens(clean).into_iter().take(max_per_concept) {
                toks.insert(singularize_en_lemma(&t));
            }
        }
    }
    toks
}

/// Returns `true` iff at least one 1-hop/2-hop typed relational path or strong Hebbian synapse
/// connects the question's anchor concepts `q_ids` with the candidate's concepts `c_ids`.
fn has_relational_path_or_schema(
    memory: &AssociativeMemory,
    graph_idx: &MemoryGraphIndex,
    q_ids: &[(ConceptId, f32)],
    c_ids: &[(ConceptId, f32)],
) -> bool {
    if q_ids.is_empty() || c_ids.is_empty() {
        return false;
    }
    let c_set: HashSet<ConceptId> = c_ids.iter().map(|&(c, _)| c).collect();
    let mut q_neighbors: HashSet<ConceptId> = HashSet::new();

    for &(q, _) in q_ids {
        let out_rels = memory.relations_for(q);
        let in_rels = graph_idx
            .incoming_rels
            .get(&q)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for &(kind, target, _) in out_rels.iter().chain(in_rels.iter()) {
            if kind == SemanticRelationKind::Antonym {
                continue;
            }
            if c_set.contains(&target) {
                return true;
            }
            q_neighbors.insert(target);
        }
        for &(c, _) in c_ids {
            if memory.synapse_weight(q, c) > 0.05 {
                return true;
            }
        }
    }

    for &(c, _) in c_ids {
        let out_rels = memory.relations_for(c);
        let in_rels = graph_idx
            .incoming_rels
            .get(&c)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for &(kind, target, _) in out_rels.iter().chain(in_rels.iter()) {
            if kind != SemanticRelationKind::Antonym && q_neighbors.contains(&target) {
                return true;
            }
        }
    }
    false
}

/// Computes read-only bidirectional ConceptNet 5 + WordNet semantic graph, IDF-weighted WordNet
/// definition-gloss overlap, and IDF-weighted concept-embedding support between `q_ids` and `c_ids`.
fn compute_graph_and_concept_support(
    memory: &AssociativeMemory,
    graph_idx: &MemoryGraphIndex,
    prompt_lower: &str,
    q_ids: &[(ConceptId, f32)],
    c_ids: &[(ConceptId, f32)],
) -> f32 {
    if q_ids.is_empty() || c_ids.is_empty() {
        return 0.0;
    }

    let c_map: HashMap<ConceptId, f32> = c_ids.iter().copied().collect();
    let q_map: HashMap<ConceptId, f32> = q_ids.iter().copied().collect();
    let mut q_neighbors: HashMap<ConceptId, f32> = HashMap::new();
    let mut direct_rel_score = 0.0_f32;
    let mut direct_syn_score = 0.0_f32;

    for &(q, qw_rank) in q_ids {
        let q_idf = graph_idx.cid_idf(q) * qw_rank;
        let out_rels = memory.relations_for(q);
        let in_rels = graph_idx
            .incoming_rels
            .get(&q)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let deg_damp = 1.0 / (2.0 + (out_rels.len() + in_rels.len()) as f32).ln();
        for &(kind, target, weight) in out_rels.iter().chain(in_rels.iter()) {
            let polarity = if kind == SemanticRelationKind::Antonym {
                -0.85
            } else {
                1.0
            };
            let aff = question_relation_affinity(prompt_lower, kind);
            let w = weight.clamp(0.05, 2.0) * polarity * deg_damp * aff * q_idf * 0.25;
            if let Some(&cw_rank) = c_map.get(&target) {
                direct_rel_score += w * cw_rank * 1.4;
            }
            if polarity > 0.0 {
                let entry = q_neighbors.entry(target).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
            }
        }
        for &(c, cw_rank) in c_ids {
            let syn = memory.synapse_weight(q, c);
            if syn > 0.01 {
                direct_syn_score += syn.min(1.5) * 0.45 * qw_rank * cw_rank;
            }
        }
    }

    // Check reverse 1-hop and bidirectional 2-hop shared bridges (q <-> m <-> c)
    let mut bridge_score = 0.0_f32;
    for &(c, cw_rank) in c_ids {
        let c_idf = graph_idx.cid_idf(c) * cw_rank;
        let out_rels = memory.relations_for(c);
        let in_rels = graph_idx
            .incoming_rels
            .get(&c)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let deg_damp = 1.0 / (2.0 + (out_rels.len() + in_rels.len()) as f32).ln();
        for &(kind, target, weight) in out_rels.iter().chain(in_rels.iter()) {
            let polarity = if kind == SemanticRelationKind::Antonym {
                -0.85
            } else {
                1.0
            };
            let aff = question_relation_affinity(prompt_lower, kind);
            let w = weight.clamp(0.05, 2.0) * polarity * deg_damp * aff * c_idf * 0.25;
            if let Some(&qw_rank) = q_map.get(&target) {
                direct_rel_score += w * qw_rank * 1.4;
            } else if polarity > 0.0 {
                if let Some(&qw) = q_neighbors.get(&target) {
                    let mid_idf = graph_idx.cid_idf(target) * 0.22;
                    bridge_score += (qw * w).sqrt() * mid_idf * 0.65;
                }
            }
        }
    }

    // IDF-weighted WordNet definition-gloss conceptual overlap
    let q_gloss = collect_concept_gloss_tokens(memory, q_ids, 12);
    let c_gloss = collect_concept_gloss_tokens(memory, c_ids, 12);
    let gloss_overlap = if !q_gloss.is_empty() && !c_gloss.is_empty() {
        let shared_idf: f32 = c_gloss
            .iter()
            .filter(|t| q_gloss.contains(*t))
            .map(|t| graph_idx.gloss_idf(t))
            .sum();
        let c_idf_norm: f32 = c_gloss
            .iter()
            .map(|t| graph_idx.gloss_idf(t))
            .sum::<f32>()
            .sqrt()
            .max(1.0);
        (shared_idf / c_idf_norm).min(2.0) * 0.30
    } else {
        0.0
    };

    // IDF-weighted concept-embedding pairwise max-alignment (C -> Q)
    let q_embs: Vec<(Vec<f32>, f32)> = q_ids
        .iter()
        .filter_map(|&(id, rw)| {
            memory
                .concept_embedding_vec(id)
                .map(|e| (e, graph_idx.cid_idf(id) * rw))
        })
        .collect();
    let c_embs: Vec<(Vec<f32>, f32)> = c_ids
        .iter()
        .filter_map(|&(id, rw)| {
            memory
                .concept_embedding_vec(id)
                .map(|e| (e, graph_idx.cid_idf(id) * rw))
        })
        .collect();

    let emb_align = if !q_embs.is_empty() && !c_embs.is_empty() {
        let mut w_sum = 0.0_f32;
        let mut acc = 0.0_f32;
        for (ce, cw) in &c_embs {
            let mut best = -1.0_f32;
            for (qe, qw) in &q_embs {
                let cos = cosine_similarity(ce, qe) * (0.7 + 0.06 * qw.min(5.0));
                if cos > best {
                    best = cos;
                }
            }
            acc += best * *cw;
            w_sum += *cw;
        }
        if w_sum > 0.0 { acc / w_sum } else { 0.0 }
    } else {
        0.0
    };

    let norm_denom = (c_ids.len() as f32).sqrt().max(1.0);
    let graph_part = (direct_rel_score + direct_syn_score + bridge_score) / norm_denom;
    (graph_part.tanh() * 0.60) + (emb_align * 0.45) + gloss_overlap
}

/// Confidence-preserving damped z-score across `k` candidate choices (`M53a`).
/// Divides by `(std + scale_floor)` so tiny noise gaps (especially on binary `k = 2` tasks)
/// shrink toward `0.0` while genuine high-confidence margins carry full weight.
fn damped_zscore(vals: &[f32], scale_floor: f32) -> Vec<f32> {
    let k = vals.len();
    if k < 2 {
        return vec![0.0; k];
    }
    let mean = vals.iter().sum::<f32>() / (k as f32);
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (k as f32);
    let std = var.sqrt();
    if !std.is_finite() || std < 1e-6 {
        return vec![0.0; k];
    }
    let denom = std + scale_floor.max(0.0);
    vals.iter()
        .map(|v| ((v - mean) / denom).clamp(-3.0, 3.0))
        .collect()
}

/// Builds a `<= 30`-word windowed completion string keeping the tail of `prompt` + `choice`
/// Packs prompt + choice into `<= 124` tokens so `ContextualTextEncoder` (`CTX_MAX_SEQ_LEN = 128`)
/// preserves long multi-sentence passages without truncating the contrastive choice (`M56`).
fn build_windowed_completion(prompt: &str, choice: &str) -> String {
    let p_toks = tokenize_ordered_words(prompt);
    let c_toks = tokenize_ordered_words(choice);
    let c_take = c_toks.len().min(32);
    let p_take = p_toks.len().min(124usize.saturating_sub(c_take));
    let mut out = Vec::with_capacity(p_take + c_take);
    out.extend_from_slice(&p_toks[p_toks.len().saturating_sub(p_take)..]);
    out.extend_from_slice(&c_toks[..c_take]);
    out.join(" ")
}

/// IDF-weighted late-interaction (`ColBERT`-style) MaxSim between contextual token matrices.
fn late_interaction_maxsim(
    p_toks: &[(String, Vec<f32>)],
    c_toks: &[(String, Vec<f32>)],
    graph_idx: &MemoryGraphIndex,
) -> f32 {
    let p_filt: Vec<(&str, &[f32], f32)> = p_toks
        .iter()
        .filter(|(t, _)| t.len() >= 2 && !is_non_inducible_function_word(t))
        .map(|(t, v)| {
            let s = singularize_en_lemma(t);
            (t.as_str(), v.as_slice(), graph_idx.gloss_idf(&s))
        })
        .collect();
    let c_filt: Vec<(&str, &[f32], f32)> = c_toks
        .iter()
        .filter(|(t, _)| t.len() >= 2 && !is_non_inducible_function_word(t))
        .map(|(t, v)| {
            let s = singularize_en_lemma(t);
            (t.as_str(), v.as_slice(), graph_idx.gloss_idf(&s))
        })
        .collect();
    if p_filt.is_empty() || c_filt.is_empty() {
        return 0.0;
    }
    let mut w_sum = 0.0_f32;
    let mut acc = 0.0_f32;
    for &(_, cv, cw) in &c_filt {
        let mut best = -1.0_f32;
        for &(_, pv, _) in &p_filt {
            let cos = cosine_similarity(cv, pv);
            if cos > best {
                best = cos;
            }
        }
        acc += best * cw;
        w_sum += cw;
    }
    if w_sum > 0.0 { acc / w_sum } else { 0.0 }
}

/// Encodes texts into `64d` token matrices for MaxSim (when the sense head is loaded, `M118`).
fn encode_texts_sense<'t>(
    texts: impl IntoIterator<Item = &'t str>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    sense_head: Option<&SenseHead>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    device: &Device,
) -> Option<Vec<Vec<f32>>> {
    let (ctx_enc, _) = contextual_text?;
    let items: Vec<_> = texts.into_iter().map(|t| (tokenize_ordered_words(t), None)).collect();
    sense_head?
        .encode_tokens(ctx_enc, &items, |w| word_lookup?.get(w).map(Vec::as_slice), device)
        .ok()
}

/// Encodes queries into grounded content-token `64d` matrices for MaxSim (`M118`), keeping full
/// encoder context while preventing stopwords/filler tokens from diluting content matching.
fn encode_queries_sense<'t>(
    texts: impl IntoIterator<Item = &'t str>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    sense_head: Option<&SenseHead>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    device: &Device,
) -> Option<Vec<Vec<f32>>> {
    let (ctx_enc, _) = contextual_text?;
    let items: Vec<_> = texts.into_iter().map(|t| (tokenize_ordered_words(t), None)).collect();
    sense_head?
        .encode_content_tokens(ctx_enc, &items, |w| word_lookup?.get(w).map(Vec::as_slice), device)
        .ok()
}

/// Encodes a slice of texts in batches of 256 via `ContextualTextEncoder` (when loaded).
fn encode_texts_contextual(
    texts: &[String],
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    device: &Device,
) -> Option<Vec<Vec<f32>>> {
    let (ctx_enc, _) = contextual_text?;
    let mut out = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(256) {
        let chunk_vec = chunk.to_vec();
        let vecs = ctx_enc
            .encode_sentences_with_lookup(
                &chunk_vec,
                |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                device,
            )
            .ok()?;
        out.extend(vecs.into_iter().map(|v| l2_normalize(&v)));
    }
    Some(out)
}

/// Encodes a slice of texts in batches of 256 via `ConceptualGroundingModel` (`DefinitionProjector`).
fn encode_texts_grounding(
    texts: &[String],
    grounding: Option<&ConceptualGroundingModel>,
    device: &Device,
    dim: usize,
) -> Option<Vec<Vec<f32>>> {
    let gm = grounding?;
    let mut out = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(256) {
        let flat = encode_raw_glosses_matrix(gm, chunk, device).ok()?;
        out.extend(flat.chunks_exact(dim).map(l2_normalize));
    }
    Some(out)
}

/// Evaluates a multiple-choice dataset purely via `neuroaxis`'s non-LLM cognitive stack.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_mcq_items(
    name: &str,
    items: &[McqItem],
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    plausibility: Option<&PlausibilityScorer>,
    declarative_index: Option<&DeclarativeMemoryIndex>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    workspace_model: Option<&WorkspaceModel>,
    deliberation_think_steps: usize,
    device: &Device,
    dim: usize,
) -> McqBenchStats {
    let graph_idx = MemoryGraphIndex::build(memory);
    evaluate_mcq_items_with_graph(
        name,
        items,
        memory,
        &graph_idx,
        grounding,
        contextual_text,
        plausibility,
        declarative_index,
        word_lookup,
        workspace_model,
        deliberation_think_steps,
        device,
        dim,
    )
}

struct Jepa2DelibBatch {
    pred_next: Vec<Vec<f32>>,
    pred_branches: Vec<Vec<Vec<f32>>>,
    context_state: Vec<Vec<f32>>,
    dispersion: Vec<f32>,
    slot_norms: Vec<f32>,
}

/// Runs batched `JEPA-2` recurrent deliberation over structured clause/entity token sets
/// `[B, M <= max_entities, D]` (`M55`/`M56`), selecting the top-`max_entities` highest-IDF
/// content tokens across the full `128`-token passage and restoring reading order.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn run_jepa2_deliberation_on_prompts(
    ws_model: &WorkspaceModel,
    tok_prompts: Option<&Vec<Vec<(String, Vec<f32>)>>>,
    ctx_prompts: Option<&Vec<Vec<f32>>>,
    graph_idx: Option<&MemoryGraphIndex>,
    prompt_count: usize,
    dim: usize,
    think_steps: usize,
    device: &Device,
) -> Option<Jepa2DelibBatch> {
    if ws_model.dim() != dim || prompt_count == 0 {
        return None;
    }
    let infer_dev = device.clone().without_autodiff();
    let valid = ws_model.clone().valid().to_device(&infer_dev);
    let k_slots = valid.num_slots().max(1);
    let max_ent = valid.max_entities().max(1);
    let nb = NUM_FUTURE_BRANCHES.max(1);

    let mut pred_next = Vec::with_capacity(prompt_count);
    let mut pred_branches = Vec::with_capacity(prompt_count);
    let mut context_state = Vec::with_capacity(prompt_count);
    let mut dispersion = Vec::with_capacity(prompt_count);
    let mut slot_norms = Vec::with_capacity(prompt_count);

    for start in (0..prompt_count).step_by(64) {
        let end = (start + 64).min(prompt_count);
        let b = end - start;
        let mut entity_sets: Vec<Vec<Vec<f32>>> = Vec::with_capacity(b);
        let mut max_m = 1usize;
        for qi in start..end {
            let mut ents = Vec::new();
            if let Some(tp) = tok_prompts {
                if let Some(toks) = tp.get(qi) {
                    let mut scored: Vec<(usize, f32, &[f32])> = Vec::new();
                    for (pos_idx, (w, v)) in toks.iter().enumerate() {
                        if w.len() >= 2 && !is_non_inducible_function_word(w) && v.len() == dim {
                            let idf = if let Some(g) = graph_idx {
                                let s = singularize_en_lemma(w);
                                g.gloss_idf(&s)
                            } else {
                                (w.len().min(12) as f32) * 0.25
                            };
                            scored.push((pos_idx, idf, v.as_slice()));
                        }
                    }
                    if scored.len() > max_ent {
                        if graph_idx.is_some() {
                            scored.sort_by(|a, b| {
                                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            scored.truncate(max_ent);
                            scored.sort_by_key(|x| x.0);
                        } else {
                            // Evenly span the full passage when no IDF index is provided.
                            let n = scored.len();
                            let picked: Vec<(usize, f32, &[f32])> = (0..max_ent)
                                .map(|k| scored[(k * n) / max_ent])
                                .collect();
                            scored = picked;
                        }
                    }
                    for (_, _, v) in scored {
                        ents.push(l2_normalize(v));
                    }
                }
            }
            if ents.is_empty() {
                if let Some(cp) = ctx_prompts {
                    if let Some(v) = cp.get(qi) {
                        if v.len() == dim {
                            ents.push(l2_normalize(v));
                        }
                    }
                }
            }
            if ents.is_empty() {
                ents.push(vec![0.0f32; dim]);
            }
            max_m = max_m.max(ents.len());
            entity_sets.push(ents);
        }

        let mut ent_flat = Vec::with_capacity(b * max_m * dim);
        let mut mask_flat = Vec::with_capacity(b * max_m);
        let mut mem_flat = Vec::with_capacity(b * dim);
        for (bi, ents) in entity_sets.iter().enumerate() {
            let qi = start + bi;
            for e in ents {
                ent_flat.extend_from_slice(e);
                mask_flat.push(1.0f32);
            }
            let pad = max_m.saturating_sub(ents.len());
            if pad > 0 {
                ent_flat.extend(std::iter::repeat_n(0.0f32, pad * dim));
                mask_flat.extend(std::iter::repeat_n(0.0f32, pad));
            }
            if let Some(cp) = ctx_prompts.and_then(|c| c.get(qi)) {
                if cp.len() == dim {
                    mem_flat.extend_from_slice(cp);
                } else {
                    mem_flat.extend_from_slice(&ents[0]);
                }
            } else {
                mem_flat.extend_from_slice(&ents[0]);
            }
        }

        let slots0 = Tensor::<3>::zeros([b, k_slots, dim], &infer_dev);
        let ent_t = Tensor::<3>::from_data(TensorData::new(ent_flat, [b, max_m, dim]), &infer_dev);
        let mask_t = Tensor::<2>::from_data(TensorData::new(mask_flat, [b, max_m]), &infer_dev);
        let mem_t = Tensor::<2>::from_data(TensorData::new(mem_flat, [b, dim]), &infer_dev);

        let out = valid.forward_step_batched_entities_with_think_steps(
            slots0,
            ent_t,
            Some(mask_t),
            mem_t,
            None,
            None,
            None,
            think_steps.max(1),
            0,
        );

        let p_vec = out.pred_next.into_data().try_to_vec::<f32>().ok()?;
        let br_vec = out.pred_branches.into_data().try_to_vec::<f32>().ok()?;
        let c_vec = out.context_state.into_data().try_to_vec::<f32>().ok()?;
        let d_vec = out.epistemic_dispersion.into_data().try_to_vec::<f32>().ok()?;
        let s_vec = out.next_slots.into_data().try_to_vec::<f32>().ok()?;

        for bi in 0..b {
            pred_next.push(p_vec[bi * dim..(bi + 1) * dim].to_vec());
            context_state.push(c_vec[bi * dim..(bi + 1) * dim].to_vec());
            dispersion.push(d_vec.get(bi).copied().unwrap_or(0.0));
            let mut brs = Vec::with_capacity(nb);
            for br in 0..nb {
                let off = (bi * nb + br) * dim;
                brs.push(br_vec[off..off + dim].to_vec());
            }
            pred_branches.push(brs);
            let s_off = bi * k_slots * dim;
            let s_sq: f32 = s_vec[s_off..s_off + k_slots * dim]
                .iter()
                .map(|x| x * x)
                .sum();
            slot_norms.push((s_sq / (k_slots as f32)).sqrt());
        }
    }

    Some(Jepa2DelibBatch {
        pred_next,
        pred_branches,
        context_state,
        dispersion,
        slot_norms,
    })
}

/// Evaluates `JEPA-2 Core v3` recurrent deliberation depth (`T = 1`, `T = 4`, `T = 6`) on
/// Suite J MCQ items, measuring pure `JEPA-2` accuracy, high-dispersion-subset lift, and slot-norm drift.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_mcq_deliberation_depth_ablation(
    bench_dir: &Path,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    ws_model: &WorkspaceModel,
    device: &Device,
    dim: usize,
    max_per_bench: usize,
) -> DeliberationDepthAblation {
    let mut all_items: Vec<McqItem> = Vec::new();
    if let Some(v) = load_piqa(bench_dir, max_per_bench) {
        all_items.extend(v);
    }
    if let Some(v) = load_csqa(bench_dir, max_per_bench) {
        all_items.extend(v);
    }
    if let Some(v) = load_arc(bench_dir, "arc_easy_test.jsonl", max_per_bench) {
        all_items.extend(v);
    }
    if all_items.is_empty() {
        return DeliberationDepthAblation::default();
    }

    let prompt_texts: Vec<String> = all_items.iter().map(|i| i.prompt.clone()).collect();
    let mut diff_choices = Vec::new();
    let mut offsets = Vec::with_capacity(all_items.len());
    for item in &all_items {
        let start = diff_choices.len();
        for ci in 0..item.choices.len() {
            diff_choices.push(contrastive_choice_span(&item.choices, ci));
        }
        offsets.push((start, item.choices.len()));
    }

    let ctx_prompts = encode_texts_contextual(&prompt_texts, contextual_text, word_lookup, device);
    let ctx_diff = encode_texts_contextual(&diff_choices, contextual_text, word_lookup, device);
    let tok_prompts = contextual_text.and_then(|(ctx_enc, _)| {
        let lut = |w: &str| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice));
        ctx_enc
            .encode_token_embeddings_with_lookup(&prompt_texts, true, lut, device)
            .ok()
    });
    let Some(ref cd) = ctx_diff else {
        return DeliberationDepthAblation::default();
    };

    let Some(b1) = run_jepa2_deliberation_on_prompts(
        ws_model,
        tok_prompts.as_ref(),
        ctx_prompts.as_ref(),
        None,
        all_items.len(),
        dim,
        1,
        device,
    ) else {
        return DeliberationDepthAblation::default();
    };
    let Some(b4) = run_jepa2_deliberation_on_prompts(
        ws_model,
        tok_prompts.as_ref(),
        ctx_prompts.as_ref(),
        None,
        all_items.len(),
        dim,
        4,
        device,
    ) else {
        return DeliberationDepthAblation::default();
    };
    let Some(b6) = run_jepa2_deliberation_on_prompts(
        ws_model,
        tok_prompts.as_ref(),
        ctx_prompts.as_ref(),
        None,
        all_items.len(),
        dim,
        6,
        device,
    ) else {
        return DeliberationDepthAblation::default();
    };

    let score_batch = |batch: &Jepa2DelibBatch| -> Vec<bool> {
        let mut hits = Vec::with_capacity(all_items.len());
        for (qi, item) in all_items.iter().enumerate() {
            let (start, k) = offsets[qi];
            let mut best_ci = 0usize;
            let mut best_sc = f32::NEG_INFINITY;
            for ci in 0..k {
                let cv = &cd[start + ci];
                let mut max_br = -1.0f32;
                for br in &batch.pred_branches[qi] {
                    max_br = max_br.max(cosine_similarity(br, cv));
                }
                let sc = 0.50 * max_br
                    + 0.30 * cosine_similarity(&batch.pred_next[qi], cv)
                    + 0.20 * cosine_similarity(&batch.context_state[qi], cv);
                if sc > best_sc {
                    best_sc = sc;
                    best_ci = ci;
                }
            }
            hits.push(best_ci == item.gold_idx);
        }
        hits
    };

    let h1 = score_batch(&b1);
    let h4 = score_batch(&b4);
    let h6 = score_batch(&b6);
    let n = all_items.len();

    // Top 25% highest epistemic dispersion items at T=1.
    let mut disp_sorted = b1.dispersion.clone();
    disp_sorted.sort_by(|a, b| a.total_cmp(b));
    let q75 = disp_sorted
        .get((disp_sorted.len() * 3) / 4)
        .copied()
        .unwrap_or(0.0);

    let mut hd_cnt = 0usize;
    let mut hd_1 = 0usize;
    let mut hd_4 = 0usize;
    let mut hd_6 = 0usize;
    let mut drift_sum = 0.0f32;
    for qi in 0..n {
        drift_sum += (b6.slot_norms[qi] - b1.slot_norms[qi]).abs();
        if b1.dispersion[qi] >= q75 {
            hd_cnt += 1;
            if h1[qi] {
                hd_1 += 1;
            }
            if h4[qi] {
                hd_4 += 1;
            }
            if h6[qi] {
                hd_6 += 1;
            }
        }
    }

    DeliberationDepthAblation {
        items_evaluated: n,
        pure_jepa2_t1: h1.iter().filter(|&&x| x).count() as f32 / (n as f32),
        pure_jepa2_t4: h4.iter().filter(|&&x| x).count() as f32 / (n as f32),
        pure_jepa2_t6: h6.iter().filter(|&&x| x).count() as f32 / (n as f32),
        high_disp_count: hd_cnt,
        high_disp_t1: if hd_cnt > 0 { hd_1 as f32 / hd_cnt as f32 } else { 0.0 },
        high_disp_t4: if hd_cnt > 0 { hd_4 as f32 / hd_cnt as f32 } else { 0.0 },
        high_disp_t6: if hd_cnt > 0 { hd_6 as f32 / hd_cnt as f32 } else { 0.0 },
        mean_slot_drift_t1_t6: drift_sum / (n as f32),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_mcq_items_with_graph(
    name: &str,
    items: &[McqItem],
    memory: &AssociativeMemory,
    graph_idx: &MemoryGraphIndex,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    plausibility: Option<&PlausibilityScorer>,
    declarative_index: Option<&DeclarativeMemoryIndex>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    workspace_model: Option<&WorkspaceModel>,
    deliberation_think_steps: usize,
    device: &Device,
    dim: usize,
) -> McqBenchStats {
    if items.is_empty() {
        return McqBenchStats {
            name: name.to_string(),
            correct: 0,
            total: 0,
            accuracy: 0.0,
            chance_baseline: 0.0,
            used_contextual_text: contextual_text.is_some(),
            used_grounding_projector: grounding.is_some(),
            used_plausibility_head: plausibility.is_some(),
            used_jepa2_deliberation: workspace_model.is_some(),
            in_ontology_count: 0,
            in_ontology_correct: 0,
            out_of_ontology_count: 0,
            out_of_ontology_correct: 0,
        };
    }

    let is_fib_bench = items.iter().all(|it| it.is_fill_in_blank);

    // Build flat text lists for efficient batched GPU encoding
    let mut prompt_texts = Vec::with_capacity(items.len());
    let mut full_choice_texts = Vec::new();
    let mut diff_choice_texts = Vec::new();
    let mut windowed_completed_texts = Vec::new();
    let mut span_cloze_items: Vec<(Vec<String>, Vec<String>, Vec<String>)> = Vec::new();
    let mut offsets = Vec::with_capacity(items.len());

    for item in items {
        let p_text = if item.is_fill_in_blank {
            winogrande_predicate_context(&item.prompt, &item.choices)
        } else {
            item.prompt.clone()
        };
        prompt_texts.push(p_text);
        let start = full_choice_texts.len();
        let (fib_pre, fib_suf) = if item.is_fill_in_blank {
            item.prompt
                .split_once('_')
                .map(|(l, r)| (tokenize_ordered_words(l), tokenize_ordered_words(r)))
                .unwrap_or_else(|| (tokenize_ordered_words(&item.prompt), Vec::new()))
        } else {
            (tokenize_ordered_words(&item.prompt), Vec::new())
        };
        for (ci, ch) in item.choices.iter().enumerate() {
            let diff = contrastive_choice_span(&item.choices, ci);
            full_choice_texts.push(ch.clone());
            diff_choice_texts.push(diff.clone());
            let completed = if item.is_fill_in_blank {
                item.prompt.replacen('_', ch, 1)
            } else {
                build_windowed_completion(&item.prompt, &diff)
            };
            windowed_completed_texts.push(completed);
            if item.is_fill_in_blank {
                span_cloze_items.push((
                    fib_pre.clone(),
                    tokenize_ordered_words(ch),
                    fib_suf.clone(),
                ));
            } else {
                span_cloze_items.push((
                    fib_pre.clone(),
                    tokenize_ordered_words(&diff),
                    Vec::new(),
                ));
            }
        }
        offsets.push((start, item.choices.len()));
    }

    let ctx_prompts = encode_texts_contextual(&prompt_texts, contextual_text, word_lookup, device);
    let ctx_full =
        encode_texts_contextual(&full_choice_texts, contextual_text, word_lookup, device);
    let ctx_diff =
        encode_texts_contextual(&diff_choice_texts, contextual_text, word_lookup, device);
    let ctx_completed = if plausibility.is_some() {
        encode_texts_contextual(&windowed_completed_texts, contextual_text, word_lookup, device)
    } else {
        None
    };

    // Token-level contrastive choice-span Text-JEPA cloze (standard MCQ) or full-sentence
    // coherence on substituted blanks (fill-in-the-blank, avoiding positional-recency bias).
    let jepa_cloze: Option<Vec<f32>> = contextual_text.and_then(|(ctx_enc, _)| {
        let lut = |w: &str| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice));
        if is_fib_bench {
            let mut out = Vec::with_capacity(windowed_completed_texts.len());
            for chunk in windowed_completed_texts.chunks(256) {
                let chunk_vec = chunk.to_vec();
                let scores = ctx_enc
                    .compute_jepa_coherence_batch(&chunk_vec, lut, device)
                    .ok()?;
                out.extend(scores);
            }
            Some(out)
        } else {
            ctx_enc
                .compute_span_cloze_coherence_batch(&span_cloze_items, lut, device)
                .ok()
        }
    });

    // Late-interaction contextual token matrices (`tok_unit`) for ColBERT-style MaxSim
    let tok_prompts = contextual_text.and_then(|(ctx_enc, _)| {
        let lut = |w: &str| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice));
        ctx_enc
            .encode_token_embeddings_with_lookup(&prompt_texts, true, lut, device)
            .ok()
    });
    let tok_diff = contextual_text.and_then(|(ctx_enc, _)| {
        let lut = |w: &str| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice));
        ctx_enc
            .encode_token_embeddings_with_lookup(&diff_choice_texts, false, lut, device)
            .ok()
    });

    let plaus_scores: Option<Vec<f32>> = match (plausibility, &ctx_prompts, &ctx_diff, &ctx_completed)
    {
        (Some(pl), Some(qp), Some(cd), Some(cpc)) => {
            let mut hp_all = Vec::with_capacity(cd.len());
            for (qi, &(_, k)) in offsets.iter().enumerate() {
                for _ in 0..k {
                    hp_all.push(qp[qi].clone());
                }
            }
            pl.score_pairs_batch(&hp_all, cd, cpc, device).ok()
        }
        _ => None,
    };

    let gnd_prompts = encode_texts_grounding(&prompt_texts, grounding, device, dim);
    let gnd_diff = encode_texts_grounding(&diff_choice_texts, grounding, device, dim);

    let jepa2_delib = workspace_model
        .filter(|m| m.profile() == WorkspaceProfile::CoreV3 && m.dim() == dim)
        .and_then(|m| {
            run_jepa2_deliberation_on_prompts(
                m,
                tok_prompts.as_ref(),
                ctx_prompts.as_ref(),
                Some(graph_idx),
                items.len(),
                dim,
                deliberation_think_steps.max(1),
                device,
            )
        });

    let score_chunk = |chunk: &[(usize, &McqItem)]| -> (usize, f32, usize, usize, usize, usize) {
        let mut c_correct = 0_usize;
        let mut c_chance_sum = 0.0_f32;
        let mut c_in_count = 0_usize;
        let mut c_in_correct = 0_usize;
        let mut c_out_count = 0_usize;
        let mut c_out_correct = 0_usize;

        for &(qi, item) in chunk {
            let (start, k) = offsets[qi];
            if k == 0 {
                continue;
            }
            c_chance_sum += 1.0 / (k as f32);
            let prompt_lower = prompt_texts[qi].to_ascii_lowercase();
            let q_ids = resolve_concepts_weighted(memory, &prompt_texts[qi], 4);
            let sign = if !item.is_fill_in_blank && has_negation_polarity(&item.prompt) {
                -1.0_f32
            } else {
                1.0_f32
            };

            let mut raw_wiki = vec![0.0_f32; k];
            let mut raw_cn = vec![0.0_f32; k];
            let mut raw_graph = vec![0.0_f32; k];
            let mut raw_cloze = vec![0.0_f32; k];
            let mut raw_late = vec![0.0_f32; k];
            let mut raw_plaus = vec![0.0_f32; k];
            let mut raw_ctx_full = vec![0.0_f32; k];
            let mut raw_gnd_diff = vec![0.0_f32; k];
            let mut raw_jepa2 = vec![0.0_f32; k];
            let mut has_rel_schema = false;

            for ci in 0..k {
                let flat_i = start + ci;
                let choice_span = if item.is_fill_in_blank {
                    &full_choice_texts[flat_i]
                } else {
                    &diff_choice_texts[flat_i]
                };

                if let Some(didx) = declarative_index {
                    if !item.is_fill_in_blank {
                        raw_wiki[ci] = didx.score_prose_coevidence(&prompt_texts[qi], choice_span);
                    }
                    raw_cn[ci] = didx.score_commonsense_support(
                        &prompt_texts[qi],
                        &prompt_lower,
                        choice_span,
                    );
                }

                let c_ids = resolve_concepts_weighted(memory, choice_span, 4);
                if !has_rel_schema
                    && (raw_cn[ci] > 0.05
                        || has_relational_path_or_schema(memory, graph_idx, &q_ids, &c_ids))
                {
                    has_rel_schema = true;
                }
                raw_graph[ci] =
                    compute_graph_and_concept_support(memory, graph_idx, &prompt_lower, &q_ids, &c_ids);

                raw_cloze[ci] = jepa_cloze
                    .as_ref()
                    .and_then(|v| v.get(flat_i).copied())
                    .unwrap_or(0.0);

                let ctx_full_cos = match (&ctx_prompts, &ctx_full) {
                    (Some(qp), Some(cf)) => cosine_similarity(&qp[qi], &cf[flat_i]),
                    _ => 0.0,
                };
                let ctx_diff_cos = match (&ctx_prompts, &ctx_diff) {
                    (Some(qp), Some(cd)) => cosine_similarity(&qp[qi], &cd[flat_i]),
                    _ => 0.0,
                };
                let gnd_diff_cos = match (&gnd_prompts, &gnd_diff) {
                    (Some(qp), Some(gd)) => cosine_similarity(&qp[qi], &gd[flat_i]),
                    _ => 0.0,
                };
                raw_ctx_full[ci] = ctx_full_cos;
                raw_gnd_diff[ci] = gnd_diff_cos;
                let maxsim = match (&tok_prompts, &tok_diff) {
                    (Some(tp), Some(td)) => late_interaction_maxsim(&tp[qi], &td[flat_i], graph_idx),
                    _ => 0.0,
                };
                raw_late[ci] = 0.45 * maxsim + 0.25 * ctx_full_cos + 0.15 * ctx_diff_cos + 0.15 * gnd_diff_cos;

                raw_plaus[ci] = plaus_scores
                    .as_ref()
                    .and_then(|v| v.get(flat_i).copied())
                    .unwrap_or(0.0);

                if let (Some(ref delib), Some(ref cd)) = (&jepa2_delib, &ctx_diff) {
                    let cv = &cd[flat_i];
                    let mut max_br = -1.0_f32;
                    for br in &delib.pred_branches[qi] {
                        max_br = max_br.max(cosine_similarity(br, cv));
                    }
                    raw_jepa2[ci] = 0.50 * max_br
                        + 0.30 * cosine_similarity(&delib.pred_next[qi], cv)
                        + 0.20 * cosine_similarity(&delib.context_state[qi], cv);
                }
            }

            let z_wiki = damped_zscore(&raw_wiki, 0.40);
            let z_cn = damped_zscore(&raw_cn, 0.25);
            let z_graph = damped_zscore(&raw_graph, 0.12);
            let z_cloze = damped_zscore(&raw_cloze, 0.05);
            let z_late = damped_zscore(&raw_late, 0.05);
            let z_plaus = damped_zscore(&raw_plaus, 0.15);
            let z_jepa2 = damped_zscore(&raw_jepa2, 0.12);

            let mut best_idx = 0_usize;
            let mut best_score = f32::NEG_INFINITY;
            for ci in 0..k {
                let score = if item.is_fill_in_blank {
                    0.32 * raw_cloze[ci]
                        + 0.28 * raw_ctx_full[ci]
                        + 0.18 * raw_gnd_diff[ci]
                        + 0.32 * raw_graph[ci]
                        + 0.08 * z_cn[ci]
                } else {
                    sign * (0.18 * z_wiki[ci]
                        + 0.28 * z_cn[ci]
                        + 0.22 * z_graph[ci]
                        + 0.16 * z_late[ci]
                        + 0.06 * z_plaus[ci]
                        + if jepa2_delib.is_some() { 0.10 * z_jepa2[ci] } else { 0.0 })
                        + 0.10 * z_cloze[ci]
                };
                if score.is_finite() && score > best_score {
                    best_score = score;
                    best_idx = ci;
                }
            }

            let is_correct = best_idx == item.gold_idx;
            if is_correct {
                c_correct += 1;
            }
            if !q_ids.is_empty() && has_rel_schema {
                c_in_count += 1;
                if is_correct {
                    c_in_correct += 1;
                }
            } else {
                c_out_count += 1;
                if is_correct {
                    c_out_correct += 1;
                }
            }
        }
        (
            c_correct,
            c_chance_sum,
            c_in_count,
            c_in_correct,
            c_out_count,
            c_out_correct,
        )
    };

    let indexed: Vec<(usize, &McqItem)> = items.iter().enumerate().collect();
    let workers = if items.len() >= 32 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(items.len())
            .max(1)
    } else {
        1
    };
    let (
        correct,
        chance_sum,
        in_ontology_count,
        in_ontology_correct,
        out_of_ontology_count,
        out_of_ontology_correct,
    ) = if workers <= 1 {
        score_chunk(&indexed)
    } else {
        let chunk_sz = indexed.len().div_ceil(workers);
        let parts: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = indexed
                .chunks(chunk_sz)
                .map(|chunk| scope.spawn(move || score_chunk(chunk)))
                .collect();
            handles
                .into_iter()
                .filter_map(|h| h.join().ok())
                .collect()
        });
        let mut acc = (0_usize, 0.0_f32, 0_usize, 0_usize, 0_usize, 0_usize);
        for p in parts {
            acc.0 += p.0;
            acc.1 += p.1;
            acc.2 += p.2;
            acc.3 += p.3;
            acc.4 += p.4;
            acc.5 += p.5;
        }
        acc
    };

    let total = items.len();
    McqBenchStats {
        name: name.to_string(),
        correct,
        total,
        accuracy: (correct as f32) / (total as f32),
        chance_baseline: chance_sum / (total as f32),
        used_contextual_text: ctx_prompts.is_some(),
        used_grounding_projector: gnd_prompts.is_some(),
        used_plausibility_head: plaus_scores.is_some(),
        used_jepa2_deliberation: jepa2_delib.is_some(),
        in_ontology_count,
        in_ontology_correct,
        out_of_ontology_count,
        out_of_ontology_correct,
    }
}

// ============================================================================
// LongMemEval (ICLR 2025) Pure Non-LLM Episodic Multi-Session Evaluator
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct LmeTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
struct LmeItem {
    question_id: String,
    question_type: String,
    question: String,
    answer: serde_json::Value,
    #[serde(default)]
    haystack_dates: Vec<String>,
    #[serde(default)]
    haystack_sessions: Vec<Vec<LmeTurn>>,
}

fn json_value_to_answer_string(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

/// Parses LongMemEval date string `"YYYY/MM/DD (Day) HH:MM"` into monotonic sortable hours.
fn parse_lme_date_hours(raw: &str) -> f64 {
    let mut parts = raw.split_whitespace();
    let date_part = parts.next().unwrap_or("");
    let d_nums: Vec<i64> = date_part
        .split('/')
        .filter_map(|p| p.parse::<i64>().ok())
        .collect();
    if d_nums.len() < 3 {
        return 0.0;
    }
    let (y, m, d) = (d_nums[0], d_nums[1], d_nums[2]);
    // Find HH:MM token (skipping "(Mon)")
    let time_part = parts.find(|tok| tok.contains(':')).unwrap_or("00:00");
    let t_nums: Vec<i64> = time_part
        .split(':')
        .filter_map(|p| p.parse::<i64>().ok())
        .collect();
    let (hh, mm) = (
        t_nums.first().copied().unwrap_or(0),
        t_nums.get(1).copied().unwrap_or(0),
    );
    let days = (y - 2000) * 365 + (m - 1) * 30 + d;
    (days as f64) * 24.0 + (hh as f64) + (mm as f64) / 60.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemporalPreference {
    None,
    Earliest,
    Latest,
}

fn detect_temporal_preference(question: &str) -> TemporalPreference {
    let lower = question.to_ascii_lowercase();
    if lower.contains("first ")
        || lower.contains("earliest")
        || lower.contains("originally")
        || lower.contains("initial ")
        || lower.contains("before ")
    {
        TemporalPreference::Earliest
    } else if lower.contains("latest")
        || lower.contains("currently")
        || lower.contains("most recent")
        || lower.contains("updated")
        || lower.contains(" now")
        || lower.contains("last ")
    {
        TemporalPreference::Latest
    } else {
        TemporalPreference::None
    }
}

/// Selects a deterministic stratified subset across all `question_type`s + `_abs` abstention items.
fn select_stratified_lme_indices(items: &[LmeItem], max_items: usize) -> Vec<usize> {
    if items.len() <= max_items {
        return (0..items.len()).collect();
    }
    let mut buckets: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, it) in items.iter().enumerate() {
        let key = if it.question_id.ends_with("_abs") {
            "__abstention__".to_string()
        } else {
            it.question_type.clone()
        };
        buckets.entry(key).or_default().push(idx);
    }
    let mut keys: Vec<String> = buckets.keys().cloned().collect();
    keys.sort();

    let mut selected = Vec::with_capacity(max_items);
    let mut cursor = 0_usize;
    while selected.len() < max_items {
        let mut added_any = false;
        for k in &keys {
            if let Some(list) = buckets.get(k) {
                if let Some(&idx) = list.get(cursor) {
                    selected.push(idx);
                    added_any = true;
                    if selected.len() >= max_items {
                        break;
                    }
                }
            }
        }
        if !added_any {
            break;
        }
        cursor += 1;
    }
    selected.sort_unstable();
    selected
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            break;
        }
        out.push(ch);
    }
    out
}

/// Evaluates `LongMemEval` (`longmemeval_oracle.json`) in a realistic 15-session multi-session
/// distractor haystack using pure non-LLM episodic retrieval, temporal ordering, and abstention.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_longmemeval(
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    text_multiview: bool,
    sense_head: Option<&SenseHead>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
    max_items: usize,
) -> Option<LongMemEvalStats> {
    let path = bench_dir.join("longmemeval").join("longmemeval_oracle.json");
    let raw = fs::read_to_string(&path).ok()?;
    let all_items: Vec<LmeItem> = serde_json::from_str(&raw).ok()?;
    if all_items.is_empty() {
        return None;
    }

    let selected_indices = select_stratified_lme_indices(&all_items, max_items);
    if selected_indices.is_empty() {
        return None;
    }

    // Build a pool of distractor sessions from all items (tagged by owner item index)
    let mut distractor_pool: Vec<(usize, f64, &Vec<LmeTurn>)> = Vec::new();
    for (item_idx, it) in all_items.iter().enumerate() {
        for (si, sess) in it.haystack_sessions.iter().enumerate() {
            if !sess.is_empty() {
                let ts = it
                    .haystack_dates
                    .get(si)
                    .map(|d| parse_lme_date_hours(d))
                    .unwrap_or(0.0);
                distractor_pool.push((item_idx, ts, sess));
            }
        }
    }

    // Track accumulators
    let mut answerable_count = 0_usize;
    let mut abstention_count = 0_usize;
    let mut recall5_hits = 0_usize;
    let mut ans5_hits = 0_usize;
    let mut ku_total = 0_usize;
    let mut ku_hits = 0_usize;
    let mut tr_total = 0_usize;
    let mut tr_hits = 0_usize;
    let mut abs_correct = 0_usize;
    let mut answerable_non_abstain = 0_usize;
    let mut track_map: HashMap<String, (usize, usize, usize)> = HashMap::new();

    // Fixed principled unsupervised confidence thresholds (calibrated strictly without label peeking)
    const ABSTENTION_EV_FLOOR: f32 = 0.35;
    const ABSTENTION_BG_MARGIN: f32 = 0.11;
    const NUM_DISTRACTOR_SESSIONS: usize = 12;

    for (eval_pos, &item_idx) in selected_indices.iter().enumerate() {
        let item = &all_items[item_idx];
        let is_abs = item.question_id.ends_with("_abs");
        let answer_str = json_value_to_answer_string(&item.answer);
        let ans_tokens: Vec<String> = extract_content_tokens(&answer_str);

        // Assemble isolated 15-session haystack: own sessions + 12 deterministic distractor sessions
        struct CandidateTurn<'a> {
            is_user: bool,
            text: &'a str,
            ts_hours: f64,
            is_ground_truth: bool,
            tokens: HashSet<String>,
        }

        let mut turns: Vec<CandidateTurn<'_>> = Vec::new();
        let mut own_timestamps: Vec<f64> = Vec::new();

        for (si, sess) in item.haystack_sessions.iter().enumerate() {
            let ts = item
                .haystack_dates
                .get(si)
                .map(|d| parse_lme_date_hours(d))
                .unwrap_or(si as f64);
            own_timestamps.push(ts);
            for turn in sess {
                let toks: HashSet<String> = extract_content_tokens(&turn.content)
                    .into_iter()
                    .collect();
                turns.push(CandidateTurn {
                    is_user: turn.role.eq_ignore_ascii_case("user"),
                    text: &turn.content,
                    ts_hours: ts,
                    // Ground truth only read by evaluator AFTER ranking!
                    is_ground_truth: turn.has_answer.unwrap_or(false),
                    tokens: toks,
                });
            }
        }

        if !distractor_pool.is_empty() {
            let mut picked = 0_usize;
            let stride = 37_usize;
            let mut probe = (eval_pos.wrapping_mul(131) + 17) % distractor_pool.len();
            let mut attempts = 0_usize;
            while picked < NUM_DISTRACTOR_SESSIONS && attempts < distractor_pool.len() {
                let (owner, ts, sess) = distractor_pool[probe];
                if owner != item_idx {
                    for turn in sess.iter().take(6) {
                        let toks: HashSet<String> = extract_content_tokens(&turn.content)
                            .into_iter()
                            .collect();
                        turns.push(CandidateTurn {
                            is_user: turn.role.eq_ignore_ascii_case("user"),
                            text: &turn.content,
                            ts_hours: ts,
                            is_ground_truth: false,
                            tokens: toks,
                        });
                    }
                    picked += 1;
                }
                probe = (probe + stride) % distractor_pool.len();
                attempts += 1;
            }
        }

        if turns.is_empty() {
            continue;
        }

        // Compute document frequency across this haystack for IDF-weighted overlap
        let mut df: HashMap<&str, usize> = HashMap::new();
        for t in &turns {
            for tok in &t.tokens {
                *df.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
        let n_docs = turns.len() as f32;

        let q_tokens = extract_content_tokens(&item.question);
        let q_concepts: HashSet<ConceptId> =
            resolve_concepts(memory, &item.question, 1).into_iter().collect();
        let temporal_pref = detect_temporal_preference(&item.question);

        // Pre-rank top-24 lexical/conceptual candidates before dense GPU encoding (keeps eval fast!)
        let mut lex_scores: Vec<(usize, f32)> = Vec::with_capacity(turns.len());
        let mut q_idf_total = 0.0_f32;
        for qt in &q_tokens {
            let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
            q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
        }
        let q_idf_denom = q_idf_total.max(1.0);

        for (ti, t) in turns.iter().enumerate() {
            let mut match_idf = 0.0_f32;
            for qt in &q_tokens {
                if t.tokens.contains(qt) {
                    let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
                    match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
                } else {
                    let sing = singularize_en_lemma(qt);
                    if sing != *qt && t.tokens.contains(&sing) {
                        let d = df.get(sing.as_str()).copied().unwrap_or(0) as f32;
                        match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2) * 0.85;
                    }
                }
            }
            let lex_ratio = (match_idf / q_idf_denom).clamp(0.0, 1.0);
            lex_scores.push((ti, lex_ratio));
        }

        lex_scores.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let lex_len = lex_scores.len().min(24);
        let (lex_top, lex_rest) = lex_scores.split_at(lex_len);
        let mut shortlist = lex_top.to_vec();
        // `M118` / `P0-D`: shortlist the top 24 by byte trigrams only when the query has no
        // explicit temporal-ordering preference (trigrams are timestamp-blind and hurt `TR` recall).
        let use_trigram = text_multiview && temporal_pref == TemporalPreference::None;
        let trigram_scores = use_trigram.then(|| {
            ByteTrigramIndex::build(turns.iter().map(|t| t.text)).scores(&item.question)
        });
        if let Some(scores) = &trigram_scores {
            let top = rrf_rank(std::slice::from_ref(scores));
            let top_nonzero: Vec<usize> = top
                .into_iter()
                .take(lex_len)
                .filter(|&ti| scores[ti] > 0.0)
                .collect();
            shortlist.extend(lex_rest.iter().filter(|(ti, _)| top_nonzero.contains(ti)));
        }
        let shortlist_len = shortlist.len();

        // Dense encode query + shortlisted turns in a single GPU batch
        let mut enc_texts = Vec::with_capacity(shortlist_len + 1);
        enc_texts.push(truncate_chars(&item.question, 256));
        for &(ti, _) in &shortlist {
            enc_texts.push(truncate_chars(turns[ti].text, 256));
        }
        let dense_vecs = encode_texts_contextual(&enc_texts, contextual_text, word_lookup, device)
            .or_else(|| encode_texts_grounding(&enc_texts, grounding, device, dim));

        // Normalize timestamps strictly over the word shortlist (`..lex_len`) so abstention stays
        // invariant to any appended trigram candidates (`M118`).
        let min_ts = shortlist[..lex_len]
            .iter()
            .map(|&(ti, _)| turns[ti].ts_hours)
            .fold(f64::INFINITY, f64::min);
        let max_ts = shortlist[..lex_len]
            .iter()
            .map(|&(ti, _)| turns[ti].ts_hours)
            .fold(f64::NEG_INFINITY, f64::max);
        let ts_span = (max_ts - min_ts).max(1.0);

        // (turn_idx, rank_score, pure_ev, lex_ratio, dense_pos)
        let mut ranked: Vec<(usize, f32, f32, f32, f32)> = Vec::with_capacity(shortlist_len);
        for (pos, &(ti, lex_ratio)) in shortlist.iter().enumerate() {
            let dense_cos = dense_vecs
                .as_ref()
                .map(|vs| cosine_similarity(&vs[0], &vs[pos + 1]).clamp(-1.0, 1.0))
                .unwrap_or(0.0);
            let dense_pos = dense_cos.max(0.0);

            // Concept overlap boost via AssociativeMemory
            let concept_bonus = if !q_concepts.is_empty() {
                let t_concepts = resolve_concepts(memory, &truncate_chars(turns[ti].text, 240), 1);
                let hits = t_concepts
                    .iter()
                    .filter(|cid| q_concepts.contains(cid))
                    .count();
                ((hits as f32) / (q_concepts.len() as f32)).min(1.0) * 0.12
            } else {
                0.0
            };

            let ts_norm = (((turns[ti].ts_hours - min_ts) / ts_span) as f32).clamp(0.0, 1.0);
            let temporal_bias = match temporal_pref {
                TemporalPreference::Earliest => (1.0 - ts_norm) * 0.06,
                TemporalPreference::Latest => ts_norm * 0.08,
                TemporalPreference::None => ts_norm * 0.025, // gentle recency bias for knowledge updates
            };
            let role_bias = if turns[ti].is_user { 0.03 } else { 0.0 };

            let pure_ev = 0.58 * lex_ratio + 0.30 * dense_pos + concept_bonus;
            let rank_score = pure_ev + temporal_bias + role_bias;
            ranked.push((ti, rank_score, pure_ev, lex_ratio, dense_pos));
        }

        let mut views: Vec<Vec<f32>> = vec![ranked.iter().map(|r| r.1).collect()];
        if let Some(scores) = &trigram_scores {
            views.push(shortlist.iter().map(|&(ti, _)| scores[ti]).collect());
        }
        let active_sense = sense_head.filter(|_| text_multiview);
        if let (Some(q_toks), Some(d_toks)) = (
            encode_queries_sense(
                std::iter::once(item.question.as_str()),
                contextual_text,
                active_sense,
                word_lookup,
                device,
            ),
            encode_texts_sense(
                shortlist.iter().map(|&(ti, _)| turns[ti].text),
                contextual_text,
                active_sense,
                word_lookup,
                device,
            ),
        ) {
            views.push(d_toks.iter().map(|t| maxsim(&q_toks[0], t)).collect());
        }
        let rrf_w = crate::text_multiview::longmemeval_rrf_weights(
            temporal_pref != TemporalPreference::None,
            views.len() >= if trigram_scores.is_some() { 3 } else { 2 },
        );
        let top5: Vec<usize> = if trigram_scores.is_some() {
            rrf_rank_weighted(&views, &rrf_w[..views.len().min(3)])
        } else if views.len() >= 2 {
            // Only dense + MaxSim views are present (temporal query with SenseHead opt-in).
            rrf_rank_weighted(&views, &[rrf_w[0], rrf_w[2]])
        } else {
            rrf_rank_weighted(&views, &[rrf_w[0]])
        }
        .into_iter()
        .take(5)
        .map(|pos| shortlist[pos].0)
        .collect();

        // Abstention keeps its calibrated evidence scale: the hybrid score over the word shortlist.
        ranked.truncate(lex_len);
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let top1_ev = ranked.first().map(|x| x.2).unwrap_or(0.0);
        let bg_contrast_fail = if ranked.len() >= 8 {
            let mut tail_ev: Vec<f32> = ranked[5..].iter().map(|x| x.2).collect();
            tail_ev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let bg_med = tail_ev[tail_ev.len() / 2];
            (top1_ev - bg_med) < ABSTENTION_BG_MARGIN
        } else {
            false
        };
        let predicted_abstain = top1_ev < ABSTENTION_EV_FLOOR || bg_contrast_fail;

        if is_abs {
            abstention_count += 1;
            if predicted_abstain {
                abs_correct += 1;
            }
            continue;
        }

        answerable_count += 1;
        if !predicted_abstain {
            answerable_non_abstain += 1;
        }

        let hit_r5 = top5.iter().any(|&ti| turns[ti].is_ground_truth);

        let top5_combined_lower: String = top5
            .iter()
            .map(|&ti| turns[ti].text.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        let hit_ans5 = if ans_tokens.is_empty() {
            let needle = answer_str.trim().to_ascii_lowercase();
            !needle.is_empty() && top5_combined_lower.contains(&needle)
        } else {
            let matched = ans_tokens
                .iter()
                .filter(|tok| top5_combined_lower.contains(tok.as_str()))
                .count();
            (matched as f32) / (ans_tokens.len() as f32) >= 0.50
        };

        if hit_r5 {
            recall5_hits += 1;
        }
        if hit_ans5 {
            ans5_hits += 1;
        }

        let tr_entry = track_map
            .entry(item.question_type.clone())
            .or_insert((0, 0, 0));
        tr_entry.0 += 1;
        if hit_r5 {
            tr_entry.1 += 1;
        }
        if hit_ans5 {
            tr_entry.2 += 1;
        }

        if item.question_type == "knowledge-update" {
            ku_total += 1;
            // Verify latest evidence session's updated answer is retrieved in Top-5
            let latest_own_ts = own_timestamps
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let latest_gt_in_top5 = top5
                .iter()
                .any(|&ti| turns[ti].is_ground_truth && (turns[ti].ts_hours >= latest_own_ts - 1e-3));
            if latest_gt_in_top5 && hit_ans5 {
                ku_hits += 1;
            }
        } else if item.question_type == "temporal-reasoning" {
            tr_total += 1;
            if hit_r5 {
                tr_hits += 1;
            }
        }
    }

    let total_evaluated = answerable_count + abstention_count;
    if total_evaluated == 0 {
        return None;
    }

    let recall_at_5 = if answerable_count > 0 {
        (recall5_hits as f32) / (answerable_count as f32)
    } else {
        0.0
    };
    let answer_in_top5_rate = if answerable_count > 0 {
        (ans5_hits as f32) / (answerable_count as f32)
    } else {
        0.0
    };
    let knowledge_update_acc = (ku_total > 0).then(|| (ku_hits as f32) / (ku_total as f32));
    let temporal_reasoning_acc = (tr_total > 0).then(|| (tr_hits as f32) / (tr_total as f32));
    let abstention_acc =
        (abstention_count > 0).then(|| (abs_correct as f32) / (abstention_count as f32));
    let balanced_abstention_acc = abstention_acc.map(|abs_r| {
        let ans_r = if answerable_count > 0 {
            (answerable_non_abstain as f32) / (answerable_count as f32)
        } else {
            0.0
        };
        0.5 * (abs_r + ans_r)
    });

    let mut tracks: Vec<LongMemEvalTrackStats> = track_map
        .into_iter()
        .map(|(track, (cnt, r5, a5))| LongMemEvalTrackStats {
            track,
            count: cnt,
            recall_at_5: if cnt > 0 { (r5 as f32) / (cnt as f32) } else { 0.0 },
            answer_in_top5_rate: if cnt > 0 { (a5 as f32) / (cnt as f32) } else { 0.0 },
        })
        .collect();
    tracks.sort_by(|a, b| a.track.cmp(&b.track));

    Some(LongMemEvalStats {
        total_evaluated,
        answerable_count,
        abstention_count,
        recall_at_5,
        answer_in_top5_rate,
        knowledge_update_acc,
        temporal_reasoning_acc,
        abstention_acc,
        balanced_abstention_acc,
        tracks,
    })
}

// ============================================================================
// LoCoMo LLM-Free Evidence-Turn Retrieval Harness (`M72`)
// ============================================================================

#[derive(Deserialize)]
struct LoCoMoTurnRaw {
    #[serde(default)]
    speaker: String,
    #[serde(default)]
    dia_id: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct LoCoMoQaRaw {
    #[serde(default)]
    question: String,
    #[serde(default)]
    evidence: Vec<String>,
    #[serde(default)]
    category: u8,
}

#[derive(Deserialize)]
struct LoCoMoConvRaw {
    #[serde(default)]
    conversation: serde_json::Value,
    #[serde(default)]
    qa: Vec<LoCoMoQaRaw>,
}

/// Parses semicolon-joined or whitespace-padded LoCoMo evidence `dia_id` entries.
fn parse_locomo_evidence(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for entry in raw {
        for part in entry.split(';') {
            let id = part.trim();
            if !id.is_empty() && !out.iter().any(|existing| existing == id) {
                out.push(id.to_string());
            }
        }
    }
    out
}

/// Evaluates LoCoMo (`locomo10.json`) strictly read-only using LLM-free evidence-turn recall@k.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_locomo(
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    text_multiview: bool,
    sense_head: Option<&SenseHead>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
    max_items: usize,
) -> Option<LoCoMoStats> {
    let path = bench_dir.join("locomo").join("locomo10.json");
    let raw = fs::read_to_string(&path).ok()?;
    let convs: Vec<LoCoMoConvRaw> = serde_json::from_str(&raw).ok()?;
    if convs.is_empty() || max_items == 0 {
        return None;
    }

    struct ParsedTurn {
        dia_id: String,
        full_text: String,
        tokens: HashSet<String>,
    }
    struct ParsedQa {
        question: String,
        evidence: Vec<String>,
        category: u8,
    }
    struct ParsedConv {
        turns: Vec<ParsedTurn>,
        qas: Vec<ParsedQa>,
    }

    let mut parsed_convs: Vec<ParsedConv> = Vec::with_capacity(convs.len());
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

        let mut turns = Vec::new();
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
                let tokens: HashSet<String> = extract_content_tokens(&full_text)
                    .into_iter()
                    .collect();
                turns.push(ParsedTurn {
                    dia_id: t.dia_id.trim().to_string(),
                    full_text,
                    tokens,
                });
            }
        }
        if turns.is_empty() {
            continue;
        }
        let qas: Vec<ParsedQa> = conv
            .qa
            .into_iter()
            .filter_map(|q| {
                let ev = parse_locomo_evidence(&q.evidence);
                if q.question.trim().is_empty() || ev.is_empty() {
                    return None;
                }
                Some(ParsedQa {
                    question: q.question,
                    evidence: ev,
                    category: q.category,
                })
            })
            .collect();
        if !qas.is_empty() {
            parsed_convs.push(ParsedConv { turns, qas });
        }
    }
    if parsed_convs.is_empty() {
        return None;
    }

    // Deterministic round-robin selection across conversations when `max_items < total`.
    let total_avail: usize = parsed_convs.iter().map(|c| c.qas.len()).sum();
    let mut selected_by_conv: Vec<Vec<usize>> = vec![Vec::new(); parsed_convs.len()];
    if max_items >= total_avail {
        for (ci, c) in parsed_convs.iter().enumerate() {
            selected_by_conv[ci].extend(0..c.qas.len());
        }
    } else {
        let mut taken = 0usize;
        let mut round = 0usize;
        while taken < max_items {
            let mut added = false;
            for (ci, c) in parsed_convs.iter().enumerate() {
                if taken >= max_items {
                    break;
                }
                if round < c.qas.len() {
                    selected_by_conv[ci].push(round);
                    taken += 1;
                    added = true;
                }
            }
            if !added {
                break;
            }
            round += 1;
        }
    }

    let mut total_items = 0usize;
    let mut non_adv_items = 0usize;
    let mut adv_items = 0usize;
    let mut r1_hits = 0usize;
    let mut r5_hits = 0usize;
    let mut r10_hits = 0usize;
    let mut full5_hits = 0usize;
    let mut cat_totals = [0usize; 6];
    let mut cat_r5_hits = [0usize; 6];
    let mut used_ctx = false;
    let mut used_gnd = false;
    let mut sparse_bytes = 0usize;
    let mut sparse_time = std::time::Duration::ZERO;

    for (ci, conv) in parsed_convs.iter().enumerate() {
        let q_indices = &selected_by_conv[ci];
        if q_indices.is_empty() {
            continue;
        }

        // Per-conversation document frequency table for IDF-weighted lexical overlap.
        let mut df: HashMap<&str, usize> = HashMap::new();
        for t in &conv.turns {
            for tok in &t.tokens {
                *df.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
        let n_docs = conv.turns.len() as f32;

        // Batch dense-encode all turns in the conversation once (reused across all questions).
        let turn_texts: Vec<String> = conv
            .turns
            .iter()
            .map(|t| truncate_chars(&t.full_text, 256))
            .collect();
        let q_texts: Vec<String> = q_indices
            .iter()
            .map(|&qi| truncate_chars(&conv.qas[qi].question, 256))
            .collect();

        let (turn_vecs, q_vecs) = if contextual_text.is_some() {
            let tv = encode_texts_contextual(&turn_texts, contextual_text, word_lookup, device);
            let qv = encode_texts_contextual(&q_texts, contextual_text, word_lookup, device);
            if tv.is_some() && qv.is_some() {
                used_ctx = true;
            }
            (tv, qv)
        } else if grounding.is_some() {
            let tv = encode_texts_grounding(&turn_texts, grounding, device, dim);
            let qv = encode_texts_grounding(&q_texts, grounding, device, dim);
            if tv.is_some() && qv.is_some() {
                used_gnd = true;
            }
            (tv, qv)
        } else {
            (None, None)
        };

        let trigrams = text_multiview
            .then(|| ByteTrigramIndex::build(conv.turns.iter().map(|t| t.full_text.as_str())));
        sparse_bytes = sparse_bytes.max(trigrams.as_ref().map_or(0, ByteTrigramIndex::size_bytes));
        let active_sense = sense_head.filter(|_| text_multiview);
        let turn_toks = encode_texts_sense(
            conv.turns.iter().map(|t| t.full_text.as_str()),
            contextual_text,
            active_sense,
            word_lookup,
            device,
        );
        let q_toks = encode_queries_sense(
            q_indices.iter().map(|&qi| conv.qas[qi].question.as_str()),
            contextual_text,
            active_sense,
            word_lookup,
            device,
        );

        let turn_concepts: Vec<HashSet<ConceptId>> = conv
            .turns
            .iter()
            .map(|t| {
                resolve_concepts(memory, &truncate_chars(&t.full_text, 240), 1)
                    .into_iter()
                    .collect()
            })
            .collect();

        for (q_pos, &qi) in q_indices.iter().enumerate() {
            let qa = &conv.qas[qi];
            let q_tokens = extract_content_tokens(&qa.question);
            let q_concepts: HashSet<ConceptId> =
                resolve_concepts(memory, &qa.question, 1).into_iter().collect();

            let mut q_idf_total = 0.0_f32;
            for qt in &q_tokens {
                let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
                q_idf_total += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
            }
            let q_idf_denom = q_idf_total.max(1.0);

            let mut hybrid: Vec<f32> = Vec::with_capacity(conv.turns.len());
            for (ti, t) in conv.turns.iter().enumerate() {
                let mut match_idf = 0.0_f32;
                for qt in &q_tokens {
                    if t.tokens.contains(qt) {
                        let d = df.get(qt.as_str()).copied().unwrap_or(0) as f32;
                        match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2);
                    } else {
                        let sing = singularize_en_lemma(qt);
                        if sing != *qt && t.tokens.contains(&sing) {
                            let d = df.get(sing.as_str()).copied().unwrap_or(0) as f32;
                            match_idf += ((n_docs + 1.0) / (d + 1.0)).ln().max(0.2) * 0.85;
                        }
                    }
                }
                let lex_ratio = (match_idf / q_idf_denom).clamp(0.0, 1.0);
                let dense_pos = match (&q_vecs, &turn_vecs) {
                    (Some(qv), Some(tv)) => {
                        cosine_similarity(&qv[q_pos], &tv[ti]).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                };
                let concept_bonus = if !q_concepts.is_empty() {
                    let hits = q_concepts
                        .iter()
                        .filter(|cid| turn_concepts[ti].contains(cid))
                        .count();
                    ((hits as f32) / (q_concepts.len() as f32)).min(1.0) * 0.12
                } else {
                    0.0
                };
                hybrid.push(0.65 * lex_ratio + 0.35 * dense_pos + concept_bonus);
            }
            let mut views = vec![hybrid];
            if let Some(index) = &trigrams {
                let start = Instant::now();
                views.push(index.scores(&qa.question));
                sparse_time += start.elapsed();
            }
            if let (Some(qt), Some(tt)) = (&q_toks, &turn_toks) {
                views.push(tt.iter().map(|t| maxsim(&qt[q_pos], t)).collect());
            }
            let rrf_weights: &[f32] = if views.len() >= 3 {
                &RRF_WEIGHTS_3VIEW
            } else {
                &RRF_WEIGHTS_2VIEW
            };
            let ranked = rrf_rank_weighted(&views, rrf_weights);
            let top_ids = |k: usize| -> HashSet<&str> {
                ranked.iter().take(k).map(|&ti| conv.turns[ti].dia_id.as_str()).collect()
            };
            let (top1, top5, top10) = (top_ids(1), top_ids(5), top_ids(10));

            let hit1 = qa.evidence.iter().any(|e| top1.contains(e.as_str()));
            let hit5 = qa.evidence.iter().any(|e| top5.contains(e.as_str()));
            let hit10 = qa.evidence.iter().any(|e| top10.contains(e.as_str()));
            let full5 = qa.evidence.iter().all(|e| top5.contains(e.as_str()));

            total_items += 1;
            let cat = (qa.category as usize).min(5);
            cat_totals[cat] += 1;
            if hit5 {
                cat_r5_hits[cat] += 1;
            }
            if qa.category == 5 {
                adv_items += 1;
            } else {
                non_adv_items += 1;
                if hit1 {
                    r1_hits += 1;
                }
                if hit5 {
                    r5_hits += 1;
                }
                if hit10 {
                    r10_hits += 1;
                }
                if full5 {
                    full5_hits += 1;
                }
            }
        }
    }

    if total_items == 0 {
        return None;
    }
    let ratio = |hits: usize, denom: usize| -> f32 {
        if denom == 0 {
            0.0
        } else {
            (hits as f32) / (denom as f32)
        }
    };

    Some(LoCoMoStats {
        conversations: parsed_convs.len(),
        total_items,
        non_adv_items,
        adv_items,
        recall_at_1: ratio(r1_hits, non_adv_items),
        recall_at_5: ratio(r5_hits, non_adv_items),
        recall_at_10: ratio(r10_hits, non_adv_items),
        full_recall_at_5: ratio(full5_hits, non_adv_items),
        cat1_single_hop_r5: ratio(cat_r5_hits[1], cat_totals[1]),
        cat2_temporal_r5: ratio(cat_r5_hits[2], cat_totals[2]),
        cat3_open_domain_r5: ratio(cat_r5_hits[3], cat_totals[3]),
        cat4_multi_hop_r5: ratio(cat_r5_hits[4], cat_totals[4]),
        cat5_adversarial_r5: ratio(cat_r5_hits[5], cat_totals[5]),
        used_contextual_text: used_ctx,
        used_grounding_projector: used_gnd,
        sparse_index_kib: sparse_bytes as f32 / 1024.0,
        sparse_query_us: sparse_time.as_secs_f32() * 1e6 / total_items as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{PartOfSpeech, SemanticCategory, deterministic_unit_vec, stable_hash};

    #[test]
    fn contrastive_span_and_negation_work_cleanly() {
        let choices = vec![
            "pour hot water into the glass".to_string(),
            "pour cold water into the glass".to_string(),
        ];
        assert_eq!(contrastive_choice_span(&choices, 0), "hot");
        assert_eq!(contrastive_choice_span(&choices, 1), "cold");
        assert!(has_negation_polarity("Which of these is NOT a planet?"));
        assert!(!has_negation_polarity("Which planet orbits closest to the sun?"));
    }

    #[test]
    fn mcq_scorer_uses_semantic_graph_read_only_without_mutating_memory() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();

        let v_ocean = deterministic_unit_vec(stable_hash(b"ocean"), dim);
        let v_whale = deterministic_unit_vec(stable_hash(b"whale"), dim);
        let v_desert = deterministic_unit_vec(stable_hash(b"desert"), dim);

        let c_ocean = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("ocean".to_string()),
                v_ocean,
                None,
                0,
            )
            .expect("register ocean");
        mem.bind_lexeme_hebbian("ocean", en.clone(), c_ocean, 0.95);
        let c_whale = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("whale".to_string()),
                v_whale,
                None,
                0,
            )
            .expect("register whale");
        mem.bind_lexeme_hebbian("whale", en.clone(), c_whale, 0.95);
        let c_desert = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("desert".to_string()),
                v_desert,
                None,
                0,
            )
            .expect("register desert");
        mem.bind_lexeme_hebbian("desert", en.clone(), c_desert, 0.95);

        mem.learn_definitional_relation(c_whale, SemanticRelationKind::LocatedIn, c_ocean, 0.25, 1);
        let concepts_before = mem.concept_count();

        let items = vec![McqItem {
            prompt: "Where does a whale live?".to_string(),
            choices: vec!["desert".to_string(), "ocean".to_string()],
            gold_idx: 1,
            is_fill_in_blank: false,
        }];
        let device = Device::flex();
        let stats = evaluate_mcq_items(
            "synthetic",
            &items,
            &mem,
            None,
            None,
            None,
            None,
            None,
            None,
            1,
            &device,
            dim,
        );
        assert_eq!(stats.correct, 1);
        assert_eq!(stats.total, 1);
        assert_eq!(mem.concept_count(), concepts_before);
    }

    #[test]
    fn loaders_parse_all_five_frontier_formats_including_numeric_lme_answer() {
        let tmp = std::env::temp_dir().join(format!("neuroaxis_suite_j_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("piqa")).expect("mkdir piqa");
        fs::create_dir_all(tmp.join("csqa")).expect("mkdir csqa");
        fs::create_dir_all(tmp.join("winogrande")).expect("mkdir winogrande");
        fs::create_dir_all(tmp.join("arc")).expect("mkdir arc");
        fs::create_dir_all(tmp.join("longmemeval")).expect("mkdir lme");

        fs::write(
            tmp.join("piqa/valid.jsonl"),
            r#"{"goal":"boil water","sol1":"freeze it","sol2":"heat it on a stove"}"#,
        )
        .expect("write piqa");
        fs::write(tmp.join("piqa/valid-labels.lst"), "1\n").expect("write piqa labels");

        fs::write(
            tmp.join("csqa/dev_rand_split.jsonl"),
            r#"{"answerKey":"B","question":{"stem":"Where do fish swim?","choices":[{"label":"A","text":"sand"},{"label":"B","text":"water"}]}}"#,
        )
        .expect("write csqa");

        fs::write(
            tmp.join("winogrande/dev.jsonl"),
            r#"{"sentence":"The trophy did not fit in the suitcase because _ was too big.","option1":"trophy","option2":"suitcase","answer":"1"}"#,
        )
        .expect("write winogrande");

        fs::write(
            tmp.join("arc/arc_easy_test.jsonl"),
            r#"{"id":"1","question":"Plants need sunlight for?","choices":{"text":["photosynthesis","rusting"],"label":["1","2"]},"answerKey":"1"}"#,
        )
        .expect("write arc");

        fs::write(
            tmp.join("longmemeval/longmemeval_oracle.json"),
            r#"[
              {
                "question_id": "q1",
                "question_type": "knowledge-update",
                "question": "What is my current favorite color?",
                "answer": "green",
                "haystack_dates": ["2023/01/01 (Sun) 10:00", "2023/05/01 (Mon) 12:00"],
                "haystack_sessions": [
                  [{"role":"user","content":"My favorite color is blue.","has_answer":false}],
                  [{"role":"user","content":"Actually my current favorite color is green now.","has_answer":true}]
                ]
              },
              {
                "question_id": "q2_abs",
                "question_type": "single-session-user",
                "question": "What is the name of my pet dragon?",
                "answer": 0,
                "haystack_dates": ["2023/02/01 (Wed) 09:00"],
                "haystack_sessions": [
                  [{"role":"user","content":"I bought groceries at the market today.","has_answer":false}]
                ]
              }
            ]"#,
        )
        .expect("write lme");

        assert_eq!(load_piqa(&tmp, 10).expect("piqa").len(), 1);
        assert_eq!(load_csqa(&tmp, 10).expect("csqa").len(), 1);
        assert_eq!(load_winogrande(&tmp, 10).expect("wino").len(), 1);
        assert_eq!(load_arc(&tmp, "arc_easy_test.jsonl", 10).expect("arc").len(), 1);

        let mem = AssociativeMemory::new(64);
        let device = Device::flex();
        let lme_default =
            evaluate_longmemeval(&mem, None, None, false, None, None, &tmp, &device, 64, 10)
                .expect("lme eval default");
        assert_eq!(lme_default.total_evaluated, 2);
        assert_eq!(lme_default.answerable_count, 1);
        let lme = evaluate_longmemeval(&mem, None, None, true, None, None, &tmp, &device, 64, 10)
            .expect("lme eval multiview");
        assert_eq!(lme.total_evaluated, 2);
        assert_eq!(lme.answerable_count, 1);
        assert_eq!(lme.abstention_count, 1);
        assert_eq!(lme.recall_at_5, 1.0);
        assert_eq!(lme.knowledge_update_acc, Some(1.0));
        assert_eq!(lme.abstention_acc, Some(1.0));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn longmemeval_abstention_uses_background_contrast_and_pure_evidence() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_suite_j_abs_contrast_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("longmemeval")).expect("mkdir lme");

        // 10-turn haystack: sharp match for answerable item, flat weak background for _abs item
        let mut distractor_turns = Vec::new();
        for i in 0..10 {
            distractor_turns.push(serde_json::json!({
                "role": "user",
                "content": format!("Yesterday I walked past the library and bought coffee number {i}."),
                "has_answer": false
            }));
        }
        let mut ans_turns = distractor_turns.clone();
        ans_turns.push(serde_json::json!({
            "role": "user",
            "content": "My telescope brand is Celestron and I use it for stargazing on Saturdays.",
            "has_answer": true
        }));

        let payload = serde_json::json!([
            {
                "question_id": "sharp_ans",
                "question_type": "single-session-user",
                "question": "What telescope brand do I use for stargazing?",
                "answer": "Celestron",
                "haystack_dates": ["2024/01/10 (Wed) 10:00"],
                "haystack_sessions": [ans_turns]
            },
            {
                "question_id": "flat_bg_abs",
                "question_type": "single-session-user",
                "question": "What coffee machine model did I repair yesterday at the library?",
                "answer": 0,
                "haystack_dates": ["2024/01/11 (Thu) 10:00"],
                "haystack_sessions": [distractor_turns]
            }
        ]);
        fs::write(
            tmp.join("longmemeval/longmemeval_oracle.json"),
            serde_json::to_string(&payload).expect("serialize"),
        )
        .expect("write lme");

        let mem = AssociativeMemory::new(64);
        let device = Device::flex();
        let lme_default =
            evaluate_longmemeval(&mem, None, None, false, None, None, &tmp, &device, 64, 10)
                .expect("lme eval default");
        assert_eq!(lme_default.recall_at_5, 1.0);
        assert_eq!(lme_default.abstention_acc, Some(1.0));
        let lme = evaluate_longmemeval(&mem, None, None, true, None, None, &tmp, &device, 64, 10)
            .expect("lme eval multiview");
        assert_eq!(lme.recall_at_5, 1.0);
        assert_eq!(lme.abstention_acc, lme_default.abstention_acc);
        assert_eq!(
            lme.balanced_abstention_acc,
            lme_default.balanced_abstention_acc
        );
        assert_eq!(lme.abstention_acc, Some(1.0));
        assert_eq!(lme.balanced_abstention_acc, Some(1.0));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn locomo_eval_parses_semicolon_evidence_and_is_read_only() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_locomo_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("locomo")).expect("mkdir locomo");

        let mut sess1 = Vec::new();
        for i in 1..=10 {
            sess1.push(serde_json::json!({
                "speaker": "Alice",
                "dia_id": format!("D1:{i}"),
                "text": format!("Today I walked past the grocery store and bought tea number {i}.")
            }));
        }
        sess1.push(serde_json::json!({
            "speaker": "Alice",
            "dia_id": "D1:11",
            "text": "My favorite astronomy telescope is a Celestron reflector."
        }));
        sess1.push(serde_json::json!({
            "speaker": "Bob",
            "dia_id": "D1:12",
            "text": "We went kayaking on the Danube river last Sunday."
        }));

        let payload = serde_json::json!([
            {
                "sample_id": "conv_0",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1_date_time": "10:00 am on 1 May, 2023",
                    "session_1": sess1
                },
                "qa": [
                    {
                        "question": "What astronomy telescope does Alice prefer?",
                        "evidence": ["D1:11"],
                        "category": 1
                    },
                    {
                        "question": "Which telescope and river kayaking trip were mentioned?",
                        "evidence": ["D1:11; D1:12"],
                        "category": 4
                    },
                    {
                        "question": "What motorcycle brand did Alice buy?",
                        "evidence": ["D1:11"],
                        "category": 5
                    }
                ]
            }
        ]);
        fs::write(
            tmp.join("locomo/locomo10.json"),
            serde_json::to_string(&payload).expect("serialize"),
        )
        .expect("write locomo");

        let mem = AssociativeMemory::new(64);
        let concepts_before = mem.concept_count();
        let synapses_before = mem.total_synapse_count();
        let device = Device::flex();
        let stats_default =
            evaluate_locomo(&mem, None, None, false, None, None, &tmp, &device, 64, 100)
                .expect("locomo eval default");
        assert_eq!(stats_default.recall_at_1, 1.0);
        assert_eq!(stats_default.recall_at_5, 1.0);
        let stats = evaluate_locomo(&mem, None, None, true, None, None, &tmp, &device, 64, 100)
            .expect("locomo eval multiview");

        assert_eq!(stats.conversations, 1);
        assert_eq!(stats.total_items, 3);
        assert_eq!(stats.non_adv_items, 2);
        assert_eq!(stats.adv_items, 1);
        assert_eq!(stats.recall_at_1, 1.0);
        assert_eq!(stats.recall_at_5, 1.0);
        assert_eq!(stats.recall_at_10, 1.0);
        assert_eq!(stats.full_recall_at_5, 1.0);
        assert_eq!(stats.cat1_single_hop_r5, 1.0);
        assert_eq!(stats.cat4_multi_hop_r5, 1.0);
        assert_eq!(mem.concept_count(), concepts_before);
        assert_eq!(mem.total_synapse_count(), synapses_before);

        let _ = fs::remove_dir_all(&tmp);
    }
}
