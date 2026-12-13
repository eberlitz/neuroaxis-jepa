//! Suite J: Frontier Commonsense, Science & Long-Term Memory Benchmarks (`PIQA`, `CommonsenseQA`,
//! `WinoGrande`, `ARC-Easy`, `ARC-Challenge`, and `LongMemEval`).
//!
//! Pure non-LLM discriminative cognitive evaluation using `noema`'s own `AssociativeMemory`
//! (ConceptNet 5 + WordNet typed relations & Hebbian synapses), `ContextualTextEncoder`
//! (Plane-1 self-attention + JEPA sentence coherence), `ConceptualGroundingModel`
//! (`DefinitionProjector`), and isolated in-memory timestamped episodic retrieval — zero
//! external LLMs, zero dataset-specific hardcoding, strictly read-only on the live mind.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::prelude::Device;
use noema_core::{
    ConceptId, LanguageTag, SemanticRelationKind, cosine_similarity, l2_normalize,
    singularize_en_lemma,
};
use noema_grounding::{
    ConceptualGroundingModel, ContextualTextEncoder, ContextualTextMeta, encode_raw_glosses_matrix,
};
use noema_memory::{AssociativeMemory, is_non_inducible_function_word};
use serde::{Deserialize, Serialize};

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

/// Aggregate Suite J frontier intelligence & long-term memory scorecard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierBenchmarksStats {
    pub piqa: Option<McqBenchStats>,
    pub csqa: Option<McqBenchStats>,
    pub winogrande: Option<McqBenchStats>,
    pub arc_easy: Option<McqBenchStats>,
    pub arc_challenge: Option<McqBenchStats>,
    pub longmemeval: Option<LongMemEvalStats>,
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
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
    max_mcq_per_bench: usize,
    max_longmemeval_items: usize,
) -> Option<FrontierBenchmarksStats> {
    let t0 = Instant::now();

    let piqa = load_piqa(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items(
            "PIQA",
            &items,
            memory,
            grounding,
            contextual_text,
            word_lookup,
            device,
            dim,
        )
    });
    let csqa = load_csqa(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items(
            "CommonsenseQA",
            &items,
            memory,
            grounding,
            contextual_text,
            word_lookup,
            device,
            dim,
        )
    });
    let winogrande = load_winogrande(bench_dir, max_mcq_per_bench).map(|items| {
        evaluate_mcq_items(
            "WinoGrande",
            &items,
            memory,
            grounding,
            contextual_text,
            word_lookup,
            device,
            dim,
        )
    });
    let arc_easy = load_arc(bench_dir, "arc_easy_test.jsonl", max_mcq_per_bench).map(|items| {
        evaluate_mcq_items(
            "ARC-Easy",
            &items,
            memory,
            grounding,
            contextual_text,
            word_lookup,
            device,
            dim,
        )
    });
    let arc_challenge =
        load_arc(bench_dir, "arc_challenge_test.jsonl", max_mcq_per_bench).map(|items| {
            evaluate_mcq_items(
                "ARC-Challenge",
                &items,
                memory,
                grounding,
                contextual_text,
                word_lookup,
                device,
                dim,
            )
        });
    let longmemeval = evaluate_longmemeval(
        memory,
        grounding,
        contextual_text,
        word_lookup,
        bench_dir,
        device,
        dim,
        max_longmemeval_items,
    );

    if piqa.is_none()
        && csqa.is_none()
        && winogrande.is_none()
        && arc_easy.is_none()
        && arc_challenge.is_none()
        && longmemeval.is_none()
    {
        return None;
    }

    let mcq_accs: Vec<f32> = [&piqa, &csqa, &winogrande, &arc_easy, &arc_challenge]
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
        longmemeval,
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

/// Resolves content tokens to up to `max_per_word` canonical `ConceptId`s in `AssociativeMemory`.
fn resolve_concepts(memory: &AssociativeMemory, text: &str, max_per_word: usize) -> Vec<ConceptId> {
    let en = LanguageTag::en();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tok in extract_content_tokens(text) {
        let mut found = false;
        if let Some(entries) = memory.lookup_lexeme(&en, &tok) {
            for &(cid, _) in entries.iter().take(max_per_word) {
                if seen.insert(cid) {
                    out.push(cid);
                }
            }
            found = !entries.is_empty();
        }
        if !found {
            let sing = singularize_en_lemma(&tok);
            if sing != tok {
                if let Some(entries) = memory.lookup_lexeme(&en, &sing) {
                    for &(cid, _) in entries.iter().take(max_per_word) {
                        if seen.insert(cid) {
                            out.push(cid);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Computes read-only ConceptNet 5 + WordNet semantic graph & concept-embedding support
/// between prompt concepts `q_ids` and choice concepts `c_ids`.
fn compute_graph_and_concept_support(
    memory: &AssociativeMemory,
    q_ids: &[ConceptId],
    c_ids: &[ConceptId],
) -> f32 {
    if q_ids.is_empty() || c_ids.is_empty() {
        return 0.0;
    }

    let c_set: HashSet<ConceptId> = c_ids.iter().copied().collect();
    let mut q_neighbors: HashMap<ConceptId, f32> = HashMap::new();
    let mut direct_rel_score = 0.0_f32;
    let mut direct_syn_score = 0.0_f32;

    for &q in q_ids {
        let rels = memory.relations_for(q);
        let deg_damp = 1.0 / (2.0 + rels.len() as f32).ln();
        for (kind, target, weight) in rels {
            let polarity = if kind == SemanticRelationKind::Antonym {
                -0.85
            } else {
                1.0
            };
            let w = weight.clamp(0.05, 2.0) * polarity * deg_damp;
            if c_set.contains(&target) {
                direct_rel_score += w * 1.4;
            }
            if polarity > 0.0 {
                let entry = q_neighbors.entry(target).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
            }
        }
        for &c in c_ids {
            let syn = memory.synapse_weight(q, c);
            if syn > 0.01 {
                direct_syn_score += syn.min(1.5) * 0.45;
            }
        }
    }

    // Check reverse 1-hop (c -> q) and 2-hop shared bridge (q -> m <- c)
    let q_set: HashSet<ConceptId> = q_ids.iter().copied().collect();
    let mut bridge_score = 0.0_f32;
    for &c in c_ids {
        let rels = memory.relations_for(c);
        let deg_damp = 1.0 / (2.0 + rels.len() as f32).ln();
        for (kind, target, weight) in rels {
            let polarity = if kind == SemanticRelationKind::Antonym {
                -0.85
            } else {
                1.0
            };
            let w = weight.clamp(0.05, 2.0) * polarity * deg_damp;
            if q_set.contains(&target) {
                direct_rel_score += w * 1.4;
            } else if polarity > 0.0 {
                if let Some(&qw) = q_neighbors.get(&target) {
                    bridge_score += (qw * w).sqrt() * 0.55;
                }
            }
        }
    }

    // Concept-embedding pairwise max-alignment (C -> Q)
    let q_embs: Vec<Vec<f32>> = q_ids
        .iter()
        .filter_map(|&id| memory.concept_embedding_vec(id))
        .collect();
    let c_embs: Vec<Vec<f32>> = c_ids
        .iter()
        .filter_map(|&id| memory.concept_embedding_vec(id))
        .collect();

    let emb_align = if !q_embs.is_empty() && !c_embs.is_empty() {
        let mut sum = 0.0_f32;
        for ce in &c_embs {
            let mut best = -1.0_f32;
            for qe in &q_embs {
                let cos = cosine_similarity(ce, qe);
                if cos > best {
                    best = cos;
                }
            }
            sum += best;
        }
        sum / (c_embs.len() as f32)
    } else {
        0.0
    };

    let norm_denom = (c_ids.len() as f32).sqrt().max(1.0);
    let graph_part = (direct_rel_score + direct_syn_score + bridge_score) / norm_denom;
    (graph_part.tanh() * 0.65) + (emb_align * 0.55)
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

/// Computes batched JEPA sentence coherence scores via `ContextualTextEncoder`.
fn compute_jepa_coherence(
    texts: &[String],
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    device: &Device,
) -> Option<Vec<f32>> {
    let (ctx_enc, _) = contextual_text?;
    let mut out = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(256) {
        let chunk_vec = chunk.to_vec();
        let scores = ctx_enc
            .compute_jepa_coherence_batch(
                &chunk_vec,
                |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                device,
            )
            .ok()?;
        out.extend(scores);
    }
    Some(out)
}

/// Evaluates a multiple-choice dataset purely via `noema`'s non-LLM cognitive stack.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_mcq_items(
    name: &str,
    items: &[McqItem],
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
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
        };
    }

    // Build flat text lists for efficient batched GPU encoding
    let mut prompt_texts = Vec::with_capacity(items.len());
    let mut full_choice_texts = Vec::new();
    let mut diff_choice_texts = Vec::new();
    let mut completed_texts = Vec::new();
    let mut offsets = Vec::with_capacity(items.len());

    for item in items {
        let p_text = if item.is_fill_in_blank {
            winogrande_predicate_context(&item.prompt, &item.choices)
        } else {
            item.prompt.clone()
        };
        prompt_texts.push(p_text);
        let start = full_choice_texts.len();
        for (ci, ch) in item.choices.iter().enumerate() {
            full_choice_texts.push(ch.clone());
            diff_choice_texts.push(contrastive_choice_span(&item.choices, ci));
            let completed = if item.is_fill_in_blank {
                item.prompt.replacen('_', ch, 1)
            } else {
                format!("{} {}", item.prompt, ch)
            };
            completed_texts.push(completed);
        }
        offsets.push((start, item.choices.len()));
    }

    let ctx_prompts = encode_texts_contextual(&prompt_texts, contextual_text, word_lookup, device);
    let ctx_full =
        encode_texts_contextual(&full_choice_texts, contextual_text, word_lookup, device);
    let ctx_diff =
        encode_texts_contextual(&diff_choice_texts, contextual_text, word_lookup, device);
    let jepa_coh = compute_jepa_coherence(&completed_texts, contextual_text, word_lookup, device);

    let gnd_prompts = encode_texts_grounding(&prompt_texts, grounding, device, dim);
    let gnd_diff = encode_texts_grounding(&diff_choice_texts, grounding, device, dim);

    let mut correct = 0_usize;
    let mut chance_sum = 0.0_f32;

    for (qi, item) in items.iter().enumerate() {
        let (start, k) = offsets[qi];
        if k == 0 {
            continue;
        }
        chance_sum += 1.0 / (k as f32);
        let q_ids = resolve_concepts(memory, &prompt_texts[qi], 2);
        let sign = if !item.is_fill_in_blank && has_negation_polarity(&item.prompt) {
            -1.0_f32
        } else {
            1.0_f32
        };

        let mut best_idx = 0_usize;
        let mut best_score = f32::NEG_INFINITY;

        for ci in 0..k {
            let flat_i = start + ci;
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
            let coh = jepa_coh
                .as_ref()
                .and_then(|v| v.get(flat_i).copied())
                .unwrap_or(0.0);
            let c_ids = resolve_concepts(memory, &diff_choice_texts[flat_i], 2);
            let graph_score = compute_graph_and_concept_support(memory, &q_ids, &c_ids);

            let raw_score = if item.is_fill_in_blank {
                0.35 * coh + 0.30 * ctx_full_cos + 0.20 * gnd_diff_cos + 0.35 * graph_score
            } else {
                sign * (0.32 * ctx_full_cos
                    + 0.22 * ctx_diff_cos
                    + 0.16 * gnd_diff_cos
                    + 0.35 * graph_score)
                    + 0.15 * coh
            };

            if raw_score.is_finite() && raw_score > best_score {
                best_score = raw_score;
                best_idx = ci;
            }
        }

        if best_idx == item.gold_idx {
            correct += 1;
        }
    }

    let total = items.len();
    McqBenchStats {
        name: name.to_string(),
        correct,
        total,
        accuracy: (correct as f32) / (total as f32),
        chance_baseline: chance_sum / (total as f32),
        used_contextual_text: ctx_prompts.is_some(),
        used_grounding_projector: gnd_prompts.is_some(),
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
        let shortlist_len = lex_scores.len().min(24);
        let shortlist: Vec<(usize, f32)> = lex_scores[..shortlist_len].to_vec();

        // Dense encode query + shortlisted turns in a single GPU batch
        let mut enc_texts = Vec::with_capacity(shortlist_len + 1);
        enc_texts.push(truncate_chars(&item.question, 256));
        for &(ti, _) in &shortlist {
            enc_texts.push(truncate_chars(turns[ti].text, 256));
        }
        let dense_vecs = encode_texts_contextual(&enc_texts, contextual_text, word_lookup, device)
            .or_else(|| encode_texts_grounding(&enc_texts, grounding, device, dim));

        // Normalize timestamps across shortlisted candidates for temporal tie-breaking
        let min_ts = shortlist
            .iter()
            .map(|&(ti, _)| turns[ti].ts_hours)
            .fold(f64::INFINITY, f64::min);
        let max_ts = shortlist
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

            let ts_norm = ((turns[ti].ts_hours - min_ts) / ts_span) as f32;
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

        let top5: Vec<usize> = ranked.iter().take(5).map(|&(ti, _, _, _, _)| ti).collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{PartOfSpeech, SemanticCategory, deterministic_unit_vec, stable_hash};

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
        let stats = evaluate_mcq_items("synthetic", &items, &mem, None, None, None, &device, dim);
        assert_eq!(stats.correct, 1);
        assert_eq!(stats.total, 1);
        assert_eq!(mem.concept_count(), concepts_before);
    }

    #[test]
    fn loaders_parse_all_five_frontier_formats_including_numeric_lme_answer() {
        let tmp = std::env::temp_dir().join(format!("noema_suite_j_test_{}", std::process::id()));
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
        let lme = evaluate_longmemeval(&mem, None, None, None, &tmp, &device, 64, 10)
            .expect("lme eval");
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
            "noema_suite_j_abs_contrast_{}",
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
        let lme = evaluate_longmemeval(&mem, None, None, None, &tmp, &device, 64, 10)
            .expect("lme eval");
        assert_eq!(lme.recall_at_5, 1.0);
        assert_eq!(lme.abstention_acc, Some(1.0));
        assert_eq!(lme.balanced_abstention_acc, Some(1.0));

        let _ = fs::remove_dir_all(&tmp);
    }
}
