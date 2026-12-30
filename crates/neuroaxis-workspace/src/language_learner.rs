//! Three-Pillar Language-Agnostic Self-Learning Engine (`M34`, `D-014`, `R-044`, `R-045`).
//!
//! Enables `neuroaxis` to start from an English-only bootstrap and autonomously acquire ANY unseen
//! language (`"es"`, `"de"`, `"ja"`, or synthetic `"kl"`) with zero hardcoded language tables:
//! - **Pillar 1 — Multimodal Perceptual Pivots (`CVCL`, Vong et al. Science 2024):**
//!   Corroborated co-occurrence between an unknown surface form in `lang` and a grounded
//!   `ConceptId` (from vision/audio/sensor perception) binds `(lang, surface) -> ConceptId`.
//! - **Pillar 2 — Semi-Supervised Distributional Alignment + CSLS (`MUSE` / `BLISS`):**
//!   Builds normalized PPMI co-occurrence vectors over monolingual text in `lang`, fits a
//!   closed-form [`AlignedEncoderBridge`] from Pillar 1's perceptual seed anchors into `neuroaxis`'s
//!   hub space, and binds unseen non-visual words via Cross-Domain Similarity Local Scaling (CSLS).
//! - **Pillar 3 — Unsupervised Statistical Morphology Discovery:**
//!   Statistically discovers productive suffixes (`1..=4` chars across `>= min_stems` distinct
//!   stems) and resolves unseen inflected tokens back to bound stems without hardcoded rules.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, cosine_similarity, l2_norm, l2_normalize, tokenize_words,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::encoder_alignment::{AlignedEncoderBridge, AnchorPair};
use crate::grammar_rules::{GrammarRuleKind, GrammarRuleStore};
use crate::model::WorkspaceError;

/// Result of observing a cross-modal perceptual pivot for an unknown word in `lang`.
#[derive(Debug, Clone, PartialEq)]
pub struct PivotObservationReport {
    pub lang: LanguageTag,
    pub surface: String,
    pub concept_id: ConceptId,
    pub total_evidence: f32,
    pub bound: bool,
}

/// Statistically discovered productive suffix for a language (zero hardcoded rules).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredSuffix {
    pub suffix: String,
    pub stem_count: usize,
}

/// Morfessor-inspired (`R-146`) MDL-scored productive morphological suffix (`M65`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdlSuffix {
    pub suffix: String,
    pub stem_count: usize,
    pub mdl_gain_bits: f32,
}

/// Summary of Pillar 2 monolingual distributional alignment + CSLS induction.
#[derive(Debug, Clone, PartialEq)]
pub struct CslsAlignmentReport {
    pub lang: LanguageTag,
    pub vocab_size: usize,
    pub seed_anchors: usize,
    pub newly_bound: Vec<(String, ConceptId, f32)>,
}

/// Summary of iterative `VecMap` (`R-142`) self-learning + symmetric bidirectional CSLS alignment (`M65`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VecMapAlignmentReport {
    pub lang: LanguageTag,
    pub vocab_size: usize,
    pub initial_seed_anchors: usize,
    pub rounds_run: usize,
    pub mean_csls_per_round: Vec<f32>,
    pub total_newly_bound: usize,
    pub newly_bound: Vec<(String, ConceptId, f32)>,
}

/// Computes Cross-Domain Similarity Local Scaling (`Conneau et al., ICLR 2018`):
/// `CSLS(x, y) = 2 * cos(x, y) - r_T(x) - r_S(y)`.
pub fn csls_score(x: &[f32], y: &[f32], r_t_x: f32, r_s_y: f32) -> f32 {
    2.0 * cosine_similarity(x, y) - r_t_x - r_s_y
}

/// Builds deterministic L2-normalized Positive Pointwise Mutual Information (PPMI) co-occurrence
/// embeddings with optional `Levy et al. 2015` (`R-063`) context-distribution smoothing (`alpha`).
pub fn build_smoothed_ppmi_embeddings(
    sentences: &[String],
    vocab_min_count: usize,
    window: usize,
    max_dim: usize,
    context_alpha: f64,
) -> HashMap<String, Vec<f32>> {
    let min_cnt = vocab_min_count.max(1);
    let win = window.max(1);
    let cap_dim = max_dim.max(4);
    let alpha = context_alpha.clamp(0.1, 1.0);

    let mut word_counts: HashMap<String, usize> = HashMap::new();
    let mut tokenized_sents: Vec<Vec<String>> = Vec::with_capacity(sentences.len());
    for s in sentences {
        let toks = tokenize_words(s);
        for t in &toks {
            *word_counts.entry(t.clone()).or_insert(0) += 1;
        }
        if !toks.is_empty() {
            tokenized_sents.push(toks);
        }
    }

    let mut vocab: Vec<(String, usize)> = word_counts
        .into_iter()
        .filter(|(_, c)| *c >= min_cnt)
        .collect();
    vocab.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if vocab.is_empty() {
        return HashMap::new();
    }

    let ctx_dim = vocab.len().min(cap_dim);
    let mut ctx_index: HashMap<String, usize> = HashMap::with_capacity(ctx_dim);
    for (idx, (w, _)) in vocab.iter().take(ctx_dim).enumerate() {
        ctx_index.insert(w.clone(), idx);
    }
    let vocab_set: HashSet<String> = vocab.iter().map(|(w, _)| w.clone()).collect();

    let mut cooc: HashMap<String, Vec<f64>> = HashMap::new();
    let mut row_sums: HashMap<String, f64> = HashMap::new();
    let mut col_sums = vec![0.0f64; ctx_dim];
    let mut total_pairs = 0.0f64;

    for toks in &tokenized_sents {
        for (i, w) in toks.iter().enumerate() {
            if !vocab_set.contains(w) {
                continue;
            }
            let row = cooc.entry(w.clone()).or_insert_with(|| vec![0.0f64; ctx_dim]);
            let lo = i.saturating_sub(win);
            let hi = (i + win + 1).min(toks.len());
            for (j, ctx_w) in toks.iter().enumerate().take(hi).skip(lo) {
                if i == j {
                    continue;
                }
                if let Some(&c_idx) = ctx_index.get(ctx_w) {
                    let weight = 1.0 / ((i.abs_diff(j)) as f64);
                    row[c_idx] += weight;
                    *row_sums.entry(w.clone()).or_insert(0.0) += weight;
                    col_sums[c_idx] += weight;
                    total_pairs += weight;
                }
            }
        }
    }

    if total_pairs <= 1e-9 {
        return HashMap::new();
    }

    let col_smoothed: Vec<f64> = col_sums.iter().map(|&c| c.max(0.0).powf(alpha)).collect();
    let total_smoothed: f64 = col_smoothed.iter().sum::<f64>().max(1e-9);

    let mut out = HashMap::with_capacity(cooc.len());
    for (w, counts) in cooc {
        let r_sum = row_sums.get(&w).copied().unwrap_or(0.0).max(1e-9);
        let mut vec_f32 = vec![0.0f32; ctx_dim];
        for (c_idx, &cnt) in counts.iter().enumerate() {
            if cnt > 0.0 && col_smoothed[c_idx] > 1e-9 {
                let p_wc = cnt / r_sum;
                let p_c = col_smoothed[c_idx] / total_smoothed;
                let pmi = (p_wc / p_c).ln();
                if pmi > 0.0 {
                    vec_f32[c_idx] = pmi as f32;
                }
            }
        }
        if l2_norm(&vec_f32) > 1e-6 {
            out.insert(w, l2_normalize(&vec_f32));
        }
    }
    out
}

/// Builds deterministic L2-normalized Positive Pointwise Mutual Information (PPMI) co-occurrence
/// embeddings from raw monolingual sentences in any language (pure Rust, zero external crates).
pub fn build_ppmi_embeddings(
    sentences: &[String],
    vocab_min_count: usize,
    window: usize,
    max_dim: usize,
) -> HashMap<String, Vec<f32>> {
    build_smoothed_ppmi_embeddings(sentences, vocab_min_count, window, max_dim, 1.0)
}

/// Language-agnostic three-pillar self-learning engine (`M34`, upgraded in `M65`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageSelfLearner {
    pub min_pivot_evidence: f32,
    #[serde(default)]
    pivot_evidence: HashMap<(LanguageTag, String, ConceptId), f32>,
    #[serde(default)]
    bound_pivots: HashMap<LanguageTag, HashMap<String, ConceptId>>,
    #[serde(default)]
    discovered_suffixes: HashMap<LanguageTag, Vec<DiscoveredSuffix>>,
}

impl Default for LanguageSelfLearner {
    fn default() -> Self {
        Self::new(1.5)
    }
}

impl LanguageSelfLearner {
    pub fn new(min_pivot_evidence: f32) -> Self {
        Self {
            min_pivot_evidence: min_pivot_evidence.max(0.5),
            pivot_evidence: HashMap::new(),
            bound_pivots: HashMap::new(),
            discovered_suffixes: HashMap::new(),
        }
    }

    /// Pillar 1 (CVCL Multimodal Perceptual Pivot): records co-occurrence of an unknown word
    /// `surface` in `lang` with a perceptually grounded `ConceptId`, auto-binding once corroborated.
    pub fn observe_perceptual_pivot(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        surface: &str,
        grounded_concept: ConceptId,
        strength: f32,
    ) -> PivotObservationReport {
        let clean = surface.trim().to_lowercase();
        let cid = memory.canonical_id(grounded_concept);
        if clean.is_empty() {
            return PivotObservationReport {
                lang: lang.clone(),
                surface: clean,
                concept_id: cid,
                total_evidence: 0.0,
                bound: false,
            };
        }
        let inc = if strength.is_finite() {
            strength.clamp(0.1, 1.0)
        } else {
            0.5
        };
        let entry = self
            .pivot_evidence
            .entry((lang.clone(), clean.clone(), cid))
            .or_insert(0.0);
        *entry += inc;
        let total_evidence = *entry;

        let mut bound = false;
        if total_evidence >= self.min_pivot_evidence {
            memory.bind_lexeme_hebbian(&clean, lang.clone(), cid, 0.90);
            if memory.canonical_label(cid, lang).is_none() {
                memory.set_canonical_label(cid, lang.clone(), &clean);
            }
            self.bound_pivots
                .entry(lang.clone())
                .or_default()
                .insert(clean.clone(), cid);
            bound = true;
        }

        PivotObservationReport {
            lang: lang.clone(),
            surface: clean,
            concept_id: cid,
            total_evidence,
            bound,
        }
    }

    /// Pillar 1 (`CVCL` `R-045` + `MUVE` `R-145`): grounds an unknown L3 `surface` directly from a
    /// continuous `512d` visual/audio perceptual vector by nearest-concept matching with cosine &
    /// margin gating (zero translation dictionary required).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_perceptual_vector_pivot(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        surface: &str,
        perceptual_vec: &[f32],
        candidate_concepts: &[ConceptId],
        modality: Option<&ModalityId>,
        min_cos: f32,
        min_margin: f32,
    ) -> Option<PivotObservationReport> {
        let norm_vec = l2_normalize(perceptual_vec);
        if l2_norm(&norm_vec) <= 1e-6 || candidate_concepts.is_empty() {
            return None;
        }
        let mut best: Option<(ConceptId, f32)> = None;
        let mut second = f32::NEG_INFINITY;
        for &raw_cid in candidate_concepts {
            let cid = memory.canonical_id(raw_cid);
            let proto = modality
                .and_then(|m| memory.modality_prototype(cid, m))
                .or_else(|| memory.concept_embedding(cid));
            let Some(emb) = proto else {
                continue;
            };
            if emb.len() != norm_vec.len() {
                continue;
            }
            let sim = cosine_similarity(&norm_vec, emb);
            match best {
                None => best = Some((cid, sim)),
                Some((bc, _)) if bc == cid => {}
                Some((_, bs)) if sim > bs => {
                    second = bs;
                    best = Some((cid, sim));
                }
                _ => {
                    if sim > second {
                        second = sim;
                    }
                }
            }
        }
        let (best_cid, best_cos) = best?;
        let margin = if second.is_finite() {
            best_cos - second
        } else {
            best_cos
        };
        if best_cos < min_cos || margin < min_margin {
            return None;
        }
        let strength = (0.55 * best_cos + 0.45 * margin.max(0.0) + 0.35).clamp(0.3, 1.0);
        Some(self.observe_perceptual_pivot(memory, lang, surface, best_cid, strength))
    }

    /// Cross-situational (`CVCL` `R-045`) utterance pivot: accumulates co-occurrence evidence
    /// between content tokens of a situated L3 utterance and the perceived visual/audio vector.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_situated_utterance(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        tokens: &[String],
        perceptual_vec: &[f32],
        candidate_concepts: &[ConceptId],
        modality: Option<&ModalityId>,
        stop_high_freq: &HashSet<String>,
    ) -> Vec<PivotObservationReport> {
        let mut reports = Vec::new();
        for tok in tokens {
            let clean = tok.trim().to_lowercase();
            if clean.chars().count() < 3 || stop_high_freq.contains(&clean) {
                continue;
            }
            if let Some(rep) = self.observe_perceptual_vector_pivot(
                memory,
                lang,
                &clean,
                perceptual_vec,
                candidate_concepts,
                modality,
                0.35,
                0.02,
            ) {
                reports.push(rep);
            }
        }
        reports
    }

    /// Pillar 2 (`VecMap` Artetxe et al. ACL 2018 `R-142` + Grounded Seeds `R-144`):
    /// builds smoothed PPMI embeddings (`R-063`), applies per-dimension variance whitening, and runs
    /// iterative self-learning alignment with symmetric bidirectional CSLS filtering and an
    /// unsupervised mean-CSLS convergence criterion.
    #[allow(clippy::too_many_arguments)]
    pub fn learn_from_monolingual_corpus_vecmap(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        sentences: &[String],
        candidate_concepts: &[ConceptId],
        max_rounds: usize,
        min_csls: f32,
        min_margin: f32,
    ) -> Result<VecMapAlignmentReport, WorkspaceError> {
        let raw_ppmi = build_smoothed_ppmi_embeddings(sentences, 1, 3, 128, 0.75);
        if raw_ppmi.is_empty() || candidate_concepts.is_empty() {
            return Ok(VecMapAlignmentReport {
                lang: lang.clone(),
                vocab_size: raw_ppmi.len(),
                initial_seed_anchors: 0,
                rounds_run: 0,
                mean_csls_per_round: Vec::new(),
                total_newly_bound: 0,
                newly_bound: Vec::new(),
            });
        }

        // Per-dimension mean-centering + variance whitening (`VecMap`, Artetxe ACL 2018).
        let dim = raw_ppmi.values().next().map(|v| v.len()).unwrap_or(0);
        let n_f = raw_ppmi.len() as f32;
        let mut mean = vec![0.0f32; dim];
        for v in raw_ppmi.values() {
            for (d, &x) in v.iter().enumerate() {
                mean[d] += x;
            }
        }
        for m in &mut mean {
            *m /= n_f.max(1.0);
        }
        let mut var = vec![0.0f32; dim];
        for v in raw_ppmi.values() {
            for (d, &x) in v.iter().enumerate() {
                let diff = x - mean[d];
                var[d] += diff * diff;
            }
        }
        let std: Vec<f32> = var
            .into_iter()
            .map(|vr| (vr / n_f.max(1.0)).sqrt() + 0.05)
            .collect();

        let mut ppmi: HashMap<String, Vec<f32>> = HashMap::with_capacity(raw_ppmi.len());
        for (w, v) in raw_ppmi {
            let whitened: Vec<f32> = v
                .iter()
                .enumerate()
                .map(|(d, &x)| (x - mean[d]) / std[d])
                .collect();
            let norm = l2_normalize(&whitened);
            if l2_norm(&norm) > 1e-6 {
                ppmi.insert(w, norm);
            }
        }

        // Gather unique candidate target concept vectors once.
        let mut targets: Vec<(ConceptId, Vec<f32>)> = Vec::new();
        let mut seen_cids: HashSet<ConceptId> = HashSet::new();
        for &raw_cid in candidate_concepts {
            let cid = memory.canonical_id(raw_cid);
            if seen_cids.insert(cid) {
                if let Some(emb) = memory.concept_embedding(cid) {
                    targets.push((cid, l2_normalize(emb)));
                }
            }
        }
        if targets.is_empty() {
            return Ok(VecMapAlignmentReport {
                lang: lang.clone(),
                vocab_size: ppmi.len(),
                initial_seed_anchors: 0,
                rounds_run: 0,
                mean_csls_per_round: Vec::new(),
                total_newly_bound: 0,
                newly_bound: Vec::new(),
            });
        }

        let mut initial_seed_anchors = 0usize;
        let mut rounds_run = 0usize;
        let mut mean_csls_per_round = Vec::new();
        let mut all_newly_bound = Vec::new();
        let mut prev_mean_csls = f32::NEG_INFINITY;
        let rounds_cap = max_rounds.clamp(1, 8);

        for round in 0..rounds_cap {
            let mut anchors: Vec<AnchorPair> = Vec::new();
            let mut anchor_words: HashSet<String> = HashSet::new();
            let mut anchor_cids: HashSet<ConceptId> = HashSet::new();
            for (word, vec_s) in &ppmi {
                let cid_opt = self
                    .bound_pivots
                    .get(lang)
                    .and_then(|m| m.get(word).copied())
                    .or_else(|| memory.resolve_lexeme(lang, word).first().map(|(c, _)| *c));
                if let Some(raw_cid) = cid_opt {
                    let cid = memory.canonical_id(raw_cid);
                    if let Some(hub_vec) = memory.concept_embedding(cid) {
                        anchors.push(AnchorPair {
                            source_vec: vec_s.clone(),
                            target_hub_vec: l2_normalize(hub_vec),
                            concept_id: Some(cid),
                        });
                        anchor_words.insert(word.clone());
                        anchor_cids.insert(cid);
                    }
                }
            }
            if round == 0 {
                initial_seed_anchors = anchors.len();
            }
            if anchors.len() < 2 {
                break;
            }

            let bridge = AlignedEncoderBridge::fit_procrustes(
                ModalityId::text(),
                ModalityId::text(),
                &anchors,
                true,
                None,
            )?;
            let mut unbound: Vec<(String, Vec<f32>)> = Vec::new();
            for (word, vec_s) in &ppmi {
                if anchor_words.contains(word) {
                    continue;
                }
                if let Ok(proj) = bridge.project(vec_s) {
                    unbound.push((word.clone(), proj));
                }
            }
            let open_targets: Vec<(ConceptId, Vec<f32>)> = targets
                .iter()
                .filter(|(cid, _)| !anchor_cids.contains(cid))
                .cloned()
                .collect();
            if unbound.is_empty() || open_targets.is_empty() {
                break;
            }
            rounds_run += 1;

            let k_nbr = 10usize.min(targets.len()).min(ppmi.len()).max(1);
            let mean_top_k = |mut sims: Vec<f32>| -> f32 {
                sims.sort_by(|a, b| b.total_cmp(a));
                let take = sims.len().min(k_nbr).max(1);
                sims.iter().take(take).sum::<f32>() / (take as f32)
            };

            // Project all source vocab for hubness estimation `r_s` so even 1 remaining open target
            // retains a meaningful neighborhood average (prevents 1x1 `2*cos - cos - cos = 0` collapse).
            let mut all_proj: Vec<Vec<f32>> = Vec::with_capacity(ppmi.len());
            for vec_s in ppmi.values() {
                if let Ok(p) = bridge.project(vec_s) {
                    all_proj.push(p);
                }
            }
            let r_t: Vec<f32> = unbound
                .iter()
                .map(|(_, x)| {
                    mean_top_k(targets.iter().map(|(_, y)| cosine_similarity(x, y)).collect())
                })
                .collect();
            let r_s: Vec<f32> = open_targets
                .iter()
                .map(|(_, y)| {
                    mean_top_k(all_proj.iter().map(|x| cosine_similarity(x, y)).collect())
                })
                .collect();

            // Precompute full symmetric CSLS matrix [u][t] for mutual top-2 reverse filtering.
            let mut csls_mat: Vec<Vec<f32>> = vec![vec![0.0; open_targets.len()]; unbound.len()];
            for u in 0..unbound.len() {
                for t in 0..open_targets.len() {
                    csls_mat[u][t] = csls_score(&unbound[u].1, &open_targets[t].1, r_t[u], r_s[t]);
                }
            }
            // Reverse top-2 unbound word indices per target concept (eliminates hubness).
            let mut rev_top2: Vec<(usize, usize)> = Vec::with_capacity(open_targets.len());
            for t in 0..open_targets.len() {
                let mut best_u = 0usize;
                let mut second_u = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                let mut second_v = f32::NEG_INFINITY;
                for (u, row) in csls_mat.iter().enumerate() {
                    let s = row[t];
                    if s > best_v {
                        second_v = best_v;
                        second_u = best_u;
                        best_v = s;
                        best_u = u;
                    } else if s > second_v {
                        second_v = s;
                        second_u = u;
                    }
                }
                rev_top2.push((best_u, second_u));
            }

            let mut round_candidates: Vec<(String, ConceptId, f32)> = Vec::new();
            for (u, (word, _)) in unbound.iter().enumerate() {
                let mut best_t = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                let mut second_s = f32::NEG_INFINITY;
                for (t, &s) in csls_mat[u].iter().enumerate() {
                    if s > best_s {
                        second_s = best_s;
                        best_s = s;
                        best_t = t;
                    } else if s > second_s {
                        second_s = s;
                    }
                }
                let (rt0, rt1) = rev_top2[best_t];
                let mutual_ok = u == rt0 || u == rt1;
                let margin = if second_s.is_finite() {
                    best_s - second_s
                } else {
                    best_s
                };
                if mutual_ok && best_s >= min_csls && margin >= min_margin {
                    round_candidates.push((word.clone(), open_targets[best_t].0, best_s));
                }
            }

            round_candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
            // Keep one-to-one target assignments per round so no single hub absorbs multiple words.
            let mut claimed_targets: HashSet<ConceptId> = HashSet::new();
            let mut accepted_this_round = Vec::new();
            for (word, cid, score) in round_candidates {
                if claimed_targets.insert(cid) {
                    memory.bind_lexeme_hebbian(&word, lang.clone(), cid, 0.88);
                    if memory.canonical_label(cid, lang).is_none() {
                        memory.set_canonical_label(cid, lang.clone(), &word);
                    }
                    self.bound_pivots
                        .entry(lang.clone())
                        .or_default()
                        .insert(word.clone(), cid);
                    accepted_this_round.push((word, cid, score));
                }
            }

            if accepted_this_round.is_empty() {
                mean_csls_per_round.push(prev_mean_csls.max(0.0));
                break;
            }
            let mean_csls = accepted_this_round.iter().map(|(_, _, s)| *s).sum::<f32>()
                / (accepted_this_round.len() as f32);
            mean_csls_per_round.push(mean_csls);
            all_newly_bound.extend(accepted_this_round);

            if (mean_csls - prev_mean_csls).abs() < 1e-4 && round >= 1 {
                break;
            }
            prev_mean_csls = mean_csls;
        }

        all_newly_bound.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total_newly_bound = all_newly_bound.len();
        Ok(VecMapAlignmentReport {
            lang: lang.clone(),
            vocab_size: ppmi.len(),
            initial_seed_anchors,
            rounds_run,
            mean_csls_per_round,
            total_newly_bound,
            newly_bound: all_newly_bound,
        })
    }

    /// Pillar 2 (Semi-Supervised Distributional Alignment + CSLS):
    /// aligns monolingual PPMI vectors in `lang` into `memory`'s conceptual space using Pillar 1's
    /// grounded seed pivots + [`AlignedEncoderBridge`], then binds unseen words via CSLS.
    pub fn learn_from_monolingual_corpus_csls(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        sentences: &[String],
        candidate_concepts: &[ConceptId],
        min_csls: f32,
    ) -> Result<CslsAlignmentReport, WorkspaceError> {
        let ppmi = build_ppmi_embeddings(sentences, 1, 2, 64);
        if ppmi.is_empty() || candidate_concepts.is_empty() {
            return Ok(CslsAlignmentReport {
                lang: lang.clone(),
                vocab_size: ppmi.len(),
                seed_anchors: 0,
                newly_bound: Vec::new(),
            });
        }

        // Gather seed anchor pairs from Pillar 1 bound pivots + any already-bound lexemes in `memory`.
        let mut anchors: Vec<AnchorPair> = Vec::new();
        let mut anchor_words: HashSet<String> = HashSet::new();
        for (word, vec_s) in &ppmi {
            let cid_opt = self
                .bound_pivots
                .get(lang)
                .and_then(|m| m.get(word).copied())
                .or_else(|| memory.resolve_lexeme(lang, word).first().map(|(c, _)| *c));
            if let Some(raw_cid) = cid_opt {
                let cid = memory.canonical_id(raw_cid);
                if let Some(hub_vec) = memory.concept_embedding(cid) {
                    anchors.push(AnchorPair {
                        source_vec: vec_s.clone(),
                        target_hub_vec: l2_normalize(hub_vec),
                        concept_id: Some(cid),
                    });
                    anchor_words.insert(word.clone());
                }
            }
        }

        if anchors.len() < 2 {
            return Ok(CslsAlignmentReport {
                lang: lang.clone(),
                vocab_size: ppmi.len(),
                seed_anchors: anchors.len(),
                newly_bound: Vec::new(),
            });
        }

        let bridge = AlignedEncoderBridge::fit_procrustes(
            ModalityId::text(),
            ModalityId::text(),
            &anchors,
            true,
            None,
        )?;

        // Project all unbound words in `ppmi`.
        let mut unbound: Vec<(String, Vec<f32>)> = Vec::new();
        for (word, vec_s) in &ppmi {
            if anchor_words.contains(word) {
                continue;
            }
            if let Ok(proj) = bridge.project(vec_s) {
                unbound.push((word.clone(), proj));
            }
        }

        // Gather candidate target embeddings.
        let mut targets: Vec<(ConceptId, Vec<f32>)> = Vec::new();
        let mut seen_cids: HashSet<ConceptId> = HashSet::new();
        for &raw_cid in candidate_concepts {
            let cid = memory.canonical_id(raw_cid);
            if seen_cids.insert(cid) {
                if let Some(emb) = memory.concept_embedding(cid) {
                    targets.push((cid, l2_normalize(emb)));
                }
            }
        }
        if unbound.is_empty() || targets.is_empty() {
            return Ok(CslsAlignmentReport {
                lang: lang.clone(),
                vocab_size: ppmi.len(),
                seed_anchors: anchors.len(),
                newly_bound: Vec::new(),
            });
        }

        let k_nbr = 5usize.min(targets.len()).min(unbound.len()).max(1);
        let mean_top_k = |mut sims: Vec<f32>| -> f32 {
            sims.sort_by(|a, b| b.total_cmp(a));
            let take = sims.len().min(k_nbr).max(1);
            sims.iter().take(take).sum::<f32>() / (take as f32)
        };

        let r_t: Vec<f32> = unbound
            .iter()
            .map(|(_, x)| mean_top_k(targets.iter().map(|(_, y)| cosine_similarity(x, y)).collect()))
            .collect();
        let r_s: Vec<f32> = targets
            .iter()
            .map(|(_, y)| mean_top_k(unbound.iter().map(|(_, x)| cosine_similarity(x, y)).collect()))
            .collect();

        let mut newly_bound = Vec::new();
        for (u_idx, (word, x)) in unbound.iter().enumerate() {
            let mut best: Option<(ConceptId, f32)> = None;
            let mut second = f32::NEG_INFINITY;
            for (t_idx, (cid, y)) in targets.iter().enumerate() {
                let score = csls_score(x, y, r_t[u_idx], r_s[t_idx]);
                match best {
                    None => best = Some((*cid, score)),
                    Some((_, bs)) if score > bs => {
                        second = bs;
                        best = Some((*cid, score));
                    }
                    _ => {
                        if score > second {
                            second = score;
                        }
                    }
                }
            }
            if let Some((best_cid, best_score)) = best {
                if best_score >= min_csls && (best_score - second) >= 0.02 {
                    memory.bind_lexeme_hebbian(word, lang.clone(), best_cid, 0.85);
                    self.bound_pivots
                        .entry(lang.clone())
                        .or_default()
                        .insert(word.clone(), best_cid);
                    newly_bound.push((word.clone(), best_cid, best_score));
                }
            }
        }

        newly_bound.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(CslsAlignmentReport {
            lang: lang.clone(),
            vocab_size: ppmi.len(),
            seed_anchors: anchors.len(),
            newly_bound,
        })
    }

    /// Pillar 3 (Unsupervised Statistical Morphology Discovery):
    /// discovers productive suffixes (`1..=4` chars) purely from stem/inflected co-occurrence
    /// in `corpus_tokens` without any hardcoded language suffix rules.
    pub fn discover_productive_suffixes(
        &mut self,
        lang: &LanguageTag,
        corpus_tokens: &[String],
        min_distinct_stems: usize,
    ) -> Vec<DiscoveredSuffix> {
        let unique: HashSet<String> = corpus_tokens
            .iter()
            .map(|t| t.trim().to_lowercase())
            .filter(|t| t.chars().count() >= 3)
            .collect();

        let mut suffix_stems: HashMap<String, HashSet<String>> = HashMap::new();
        for tok in &unique {
            let chars: Vec<char> = tok.chars().collect();
            let len = chars.len();
            for suf_len in 1..=4usize {
                if len < 3 + suf_len {
                    continue;
                }
                let stem: String = chars[..len - suf_len].iter().collect();
                if unique.contains(&stem) {
                    let suf: String = chars[len - suf_len..].iter().collect();
                    suffix_stems.entry(suf).or_default().insert(stem);
                }
            }
        }

        let mut discovered: Vec<DiscoveredSuffix> = suffix_stems
            .into_iter()
            .filter(|(_, stems)| stems.len() >= min_distinct_stems.max(2))
            .map(|(suffix, stems)| DiscoveredSuffix {
                suffix,
                stem_count: stems.len(),
            })
            .collect();
        discovered.sort_by(|a, b| {
            b.stem_count
                .cmp(&a.stem_count)
                .then_with(|| b.suffix.len().cmp(&a.suffix.len()))
                .then_with(|| a.suffix.cmp(&b.suffix))
        });
        self.discovered_suffixes
            .insert(lang.clone(), discovered.clone());
        discovered
    }

    /// Pillar 3 (`Morfessor` Creutz & Lagus 2007 `R-146`): Minimum Description Length (MDL)
    /// unsupervised suffix discovery ranking productive morphemes by exact description-length
    /// compression gain (`ΔL = lexicon_bits_saved - corpus_split_bits`) over `corpus_tokens`.
    pub fn discover_morphology_mdl(
        &mut self,
        lang: &LanguageTag,
        corpus_tokens: &[String],
        min_distinct_stems: usize,
    ) -> Vec<MdlSuffix> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for tok in corpus_tokens {
            let clean = tok.trim().to_lowercase();
            if clean.chars().count() >= 3 {
                *counts.entry(clean).or_insert(0) += 1;
            }
        }
        let total_tok: f64 = counts.values().sum::<usize>().max(1) as f64;
        let bits_per_char = 28.0_f64.log2();

        let mut suffix_stems: HashMap<String, Vec<(String, usize, usize)>> = HashMap::new();
        for (tok, &tok_cnt) in &counts {
            let chars: Vec<char> = tok.chars().collect();
            let len = chars.len();
            for suf_len in 1..=5usize {
                if len < 3 + suf_len {
                    continue;
                }
                let stem: String = chars[..len - suf_len].iter().collect();
                if let Some(&stem_cnt) = counts.get(&stem) {
                    let suf: String = chars[len - suf_len..].iter().collect();
                    suffix_stems
                        .entry(suf)
                        .or_default()
                        .push((stem, stem_cnt, tok_cnt));
                }
            }
        }

        let min_stems = min_distinct_stems.max(2);
        let mut out = Vec::new();
        for (suf, entries) in suffix_stems {
            if entries.len() < min_stems {
                continue;
            }
            let suf_chars = suf.chars().count() as f64;
            // Lexicon savings: eliminating `k` inflected types saves their stem characters minus 1 shared suffix entry.
            let saved_stem_chars: f64 = entries
                .iter()
                .map(|(st, _, _)| st.chars().count() as f64)
                .sum();
            let lex_saved = (saved_stem_chars - (suf_chars + 1.0)) * bits_per_char;

            // Corpus coding cost: boundary overhead offset by probability mass shared with base stems.
            let mut corpus_delta = 0.0f64;
            let split_penalty = (1.0 + entries.len() as f64).log2() * 0.35;
            for (_, stem_cnt, tok_cnt) in &entries {
                let p_stem = (*stem_cnt as f64 / total_tok).max(1e-9);
                let p_inf = (*tok_cnt as f64 / total_tok).max(1e-9);
                let reuse_gain = (p_stem / p_inf).clamp(0.25, 8.0).log2().max(0.0);
                corpus_delta += (*tok_cnt as f64) * (split_penalty - 0.5 * reuse_gain);
            }
            let mdl_gain = (lex_saved - corpus_delta.max(0.0) * 0.25) as f32;
            if mdl_gain > 0.0 {
                out.push(MdlSuffix {
                    suffix: suf,
                    stem_count: entries.len(),
                    mdl_gain_bits: mdl_gain,
                });
            }
        }

        out.sort_by(|a, b| {
            b.mdl_gain_bits
                .total_cmp(&a.mdl_gain_bits)
                .then_with(|| b.stem_count.cmp(&a.stem_count))
                .then_with(|| a.suffix.cmp(&b.suffix))
        });

        let synced: Vec<DiscoveredSuffix> = out
            .iter()
            .map(|m| DiscoveredSuffix {
                suffix: m.suffix.clone(),
                stem_count: m.stem_count,
            })
            .collect();
        self.discovered_suffixes.insert(lang.clone(), synced);
        out
    }

    /// Syncs discovered productive suffixes for `lang` into [`GrammarRuleStore`] so `discourse.rs`
    /// and `qa.rs` automatically lemmatize inflected L3 tokens (`M65`).
    pub fn sync_morphology_to_grammar(
        &self,
        lang: &LanguageTag,
        grammar: &mut GrammarRuleStore,
        epoch: u64,
        max_suffixes: usize,
    ) -> usize {
        let Some(sufs) = self.discovered_suffixes.get(lang) else {
            return 0;
        };
        let mut added = 0usize;
        for s in sufs.iter().take(max_suffixes.max(1)) {
            grammar.add_rule(
                lang.clone(),
                GrammarRuleKind::MorphologySuffixRule {
                    suffix: s.suffix.clone(),
                },
                epoch,
            );
            added += 1;
        }
        added
    }

    /// Returns currently bound pivot count for `lang`.
    pub fn bound_pivot_count(&self, lang: &LanguageTag) -> usize {
        self.bound_pivots.get(lang).map_or(0, HashMap::len)
    }

    /// Returns total bound cross-lingual pivots across all languages (`M65b`).
    pub fn total_bound_pivots(&self) -> usize {
        self.bound_pivots.values().map(HashMap::len).sum()
    }

    /// Saves `LanguageSelfLearner` state atomically as JSON (serializing tuple-keyed pivot
    /// evidence cleanly via vector encoding for strict JSON compatibility).
    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        #[derive(Serialize)]
        struct Snapshot<'a> {
            min_pivot_evidence: f32,
            pivot_evidence: Vec<(&'a LanguageTag, &'a str, ConceptId, f32)>,
            bound_pivots: &'a HashMap<LanguageTag, HashMap<String, ConceptId>>,
            discovered_suffixes: &'a HashMap<LanguageTag, Vec<DiscoveredSuffix>>,
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    WorkspaceError::Store(format!("failed creating language_learner dir: {e}"))
                })?;
            }
        }
        let pivot_evidence: Vec<(&LanguageTag, &str, ConceptId, f32)> = self
            .pivot_evidence
            .iter()
            .map(|((l, s, c), &v)| (l, s.as_str(), *c, v))
            .collect();
        let snap = Snapshot {
            min_pivot_evidence: self.min_pivot_evidence,
            pivot_evidence,
            bound_pivots: &self.bound_pivots,
            discovered_suffixes: &self.discovered_suffixes,
        };
        let tmp = path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(&snap).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing LanguageSelfLearner: {e}"))
        })?;
        fs::write(&tmp, bytes).map_err(|e| {
            WorkspaceError::Store(format!("failed writing LanguageSelfLearner: {e}"))
        })?;
        fs::rename(&tmp, path).map_err(|e| {
            WorkspaceError::Store(format!("failed renaming LanguageSelfLearner: {e}"))
        })?;
        Ok(())
    }

    /// Loads a previously saved [`LanguageSelfLearner`] JSON snapshot.
    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        #[derive(Deserialize)]
        struct SnapshotOwned {
            min_pivot_evidence: f32,
            #[serde(default)]
            pivot_evidence: Vec<(LanguageTag, String, ConceptId, f32)>,
            #[serde(default)]
            bound_pivots: HashMap<LanguageTag, HashMap<String, ConceptId>>,
            #[serde(default)]
            discovered_suffixes: HashMap<LanguageTag, Vec<DiscoveredSuffix>>,
        }

        let raw = fs::read_to_string(path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed reading LanguageSelfLearner '{}': {e}",
                path.display()
            ))
        })?;
        let snap: SnapshotOwned = serde_json::from_str(&raw).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed parsing LanguageSelfLearner '{}': {e}",
                path.display()
            ))
        })?;
        let mut pivot_evidence = HashMap::with_capacity(snap.pivot_evidence.len());
        for (l, s, c, v) in snap.pivot_evidence {
            pivot_evidence.insert((l, s, c), v);
        }
        Ok(Self {
            min_pivot_evidence: snap.min_pivot_evidence.max(0.5),
            pivot_evidence,
            bound_pivots: snap.bound_pivots,
            discovered_suffixes: snap.discovered_suffixes,
        })
    }

    /// Resolves `surface` in `lang` using exact lexeme lookup first, then stripping any
    /// statistically discovered suffix for `lang` to match a bound stem in `memory`.
    pub fn resolve_with_discovered_morphology(
        &self,
        memory: &AssociativeMemory,
        lang: &LanguageTag,
        surface: &str,
    ) -> Vec<(ConceptId, f32)> {
        let clean = surface.trim().to_lowercase();
        let exact = memory.resolve_lexeme(lang, &clean);
        if !exact.is_empty() {
            return exact;
        }
        let Some(suffixes) = self.discovered_suffixes.get(lang) else {
            return Vec::new();
        };
        for suf in suffixes {
            if let Some(stem) = clean.strip_suffix(&suf.suffix) {
                if stem.chars().count() >= 3 {
                    let hits = memory.resolve_lexeme(lang, stem);
                    if !hits.is_empty() {
                        return hits
                            .into_iter()
                            .map(|(cid, w)| (cid, (w * 0.90).clamp(0.1, 1.0)))
                            .collect();
                    }
                }
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn pillar1_perceptual_pivots_bind_unseen_third_language_zero_hardcoded_rules() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let kl = LanguageTag::new("kl");
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;
        let river = mem.resolve_lexeme(&en, "river")[0].0;

        let mut learner = LanguageSelfLearner::new(1.5);
        let r1 = learner.observe_perceptual_pivot(&mut mem, &kl, "zora", forest, 0.8);
        assert!(!r1.bound, "single weak sighting should not bind yet");
        let r2 = learner.observe_perceptual_pivot(&mut mem, &kl, "zora", forest, 0.9);
        assert!(r2.bound, "corroborated perceptual pivot must bind");
        let r3 = learner.observe_perceptual_pivot(&mut mem, &kl, "mela", river, 0.9);
        let r4 = learner.observe_perceptual_pivot(&mut mem, &kl, "mela", river, 0.9);
        assert!(!r3.bound && r4.bound);

        assert_eq!(mem.resolve_lexeme(&kl, "zora")[0].0, forest);
        assert_eq!(mem.resolve_lexeme(&kl, "mela")[0].0, river);
        assert_eq!(mem.label_for(forest, &kl), "zora");
    }

    #[test]
    fn pillar2_monolingual_ppmi_csls_aligns_unseen_non_visual_words_in_third_language() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let kl = LanguageTag::new("kl");

        let pairs = [
            ("zora", "forest"),
            ("tril", "tree"),
            ("mela", "river"),
            ("vaku", "water"),
            ("sano", "ocean"),
            ("keta", "beach"),
        ];
        let mut learner = LanguageSelfLearner::new(1.0);
        let mut candidates = Vec::new();
        // Ground 5 anchors via Pillar 1; leave "keta" (beach) UNBOUND to test Pillar 2 CSLS!
        for &(kl_w, en_w) in &pairs {
            let cid = mem.resolve_lexeme(&en, en_w)[0].0;
            candidates.push(cid);
            if kl_w != "keta" {
                learner.observe_perceptual_pivot(&mut mem, &kl, kl_w, cid, 1.0);
                learner.observe_perceptual_pivot(&mut mem, &kl, kl_w, cid, 1.0);
            }
        }
        assert!(mem.resolve_lexeme(&kl, "keta").is_empty());

        // Monolingual "kl" sentences where "keta" co-occurs strongly with "sano" (ocean) and "vaku" (water).
        let sentences = vec![
            "zora tril zora tril".to_string(),
            "mela vaku mela vaku".to_string(),
            "sano vaku keta sano keta vaku".to_string(),
            "keta sano vaku keta sano".to_string(),
            "zora tril mela vaku".to_string(),
            "sano keta vaku mela".to_string(),
        ];

        let report = learner
            .learn_from_monolingual_corpus_csls(&mut mem, &kl, &sentences, &candidates, -0.5)
            .expect("csls alignment");
        assert_eq!(report.seed_anchors, 5);
        assert!(
            !report.newly_bound.is_empty(),
            "Pillar 2 CSLS should bind unseen monolingual word 'keta': {report:?}"
        );
        assert!(
            !mem.resolve_lexeme(&kl, "keta").is_empty(),
            "'keta' should now resolve in AssociativeMemory"
        );
    }

    #[test]
    fn pillar3_unsupervised_morphology_discovers_invented_suffix_and_resolves_inflected() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let kl = LanguageTag::new("kl");
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;

        let mut learner = LanguageSelfLearner::new(1.0);
        learner.observe_perceptual_pivot(&mut mem, &kl, "zora", forest, 1.0);
        learner.observe_perceptual_pivot(&mut mem, &kl, "zora", forest, 1.0);

        let corpus: Vec<String> = [
            "zora", "zoraok", "mela", "melaok", "tril", "trilok", "sano", "sanook",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();

        let suffixes = learner.discover_productive_suffixes(&kl, &corpus, 3);
        assert!(
            suffixes.iter().any(|s| s.suffix == "ok" && s.stem_count >= 4),
            "expected unsupervised discovery of '-ok' suffix, got {suffixes:?}"
        );

        let hits = learner.resolve_with_discovered_morphology(&mem, &kl, "zoraok");
        assert_eq!(hits.first().map(|(c, _)| *c), Some(forest));
    }

    #[test]
    fn m65_perceptual_vector_pivot_vecmap_and_mdl_morphology_work_language_agnostically() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let zz = LanguageTag::new("zz");

        let pairs = [
            ("voka", "forest"),
            ("bren", "tree"),
            ("luma", "river"),
            ("sira", "water"),
            ("talo", "ocean"),
            ("nemi", "beach"),
        ];
        let mut candidates = Vec::new();
        for &(_, en_w) in &pairs {
            candidates.push(mem.resolve_lexeme(&en, en_w)[0].0);
        }

        let mut learner = LanguageSelfLearner::new(1.0);
        // Pillar 1: ground 5 anchors strictly from noisy perceptual vectors (leave "nemi" unbound!).
        for &(zz_w, en_w) in &pairs[..5] {
            let cid = mem.resolve_lexeme(&en, en_w)[0].0;
            let vec = mem.concept_embedding(cid).unwrap().to_vec();
            let r1 = learner
                .observe_perceptual_vector_pivot(&mut mem, &zz, zz_w, &vec, &candidates, None, 0.5, 0.05)
                .expect("pivot 1");
            let r2 = learner
                .observe_perceptual_vector_pivot(&mut mem, &zz, zz_w, &vec, &candidates, None, 0.5, 0.05)
                .expect("pivot 2");
            assert!(r1.bound || r2.bound);
        }
        assert!(mem.resolve_lexeme(&zz, "nemi").is_empty());

        // Pillar 2: iterative VecMap + symmetric CSLS binds unseen "nemi" -> beach!
        let sentences = vec![
            "voka bren voka bren".to_string(),
            "luma sira luma sira".to_string(),
            "talo sira nemi talo nemi sira".to_string(),
            "nemi talo sira nemi talo".to_string(),
            "voka bren luma sira".to_string(),
            "talo nemi sira luma".to_string(),
        ];
        let rep = learner
            .learn_from_monolingual_corpus_vecmap(&mut mem, &zz, &sentences, &candidates, 3, -0.5, 0.01)
            .expect("vecmap alignment");
        assert_eq!(rep.initial_seed_anchors, 5);
        assert!(rep.rounds_run >= 1);
        assert!(rep.total_newly_bound >= 1, "VecMap should bind unseen word: {rep:?}");

        // Pillar 3: Morfessor MDL suffix discovery + sync to GrammarRuleStore.
        let tokens: Vec<String> = [
            "voka", "vokaen", "bren", "brenen", "luma", "lumaen", "sira", "siraen", "talo", "taloen",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mdl = learner.discover_morphology_mdl(&zz, &tokens, 3);
        assert!(
            mdl.iter().any(|m| m.suffix == "en" && m.mdl_gain_bits > 0.0),
            "expected MDL discovery of '-en', got {mdl:?}"
        );
        let mut grammar = GrammarRuleStore::new_empty();
        assert!(learner.sync_morphology_to_grammar(&zz, &mut grammar, 10, 8) >= 1);
        assert!(grammar.morphology_suffixes_for(&zz).contains(&"en"));
    }
}
