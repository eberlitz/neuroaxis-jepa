//! Three-Pillar Language-Agnostic Self-Learning Engine (`M34`, `D-014`, `R-044`, `R-045`).
//!
//! Enables `noema` to start from an English-only bootstrap and autonomously acquire ANY unseen
//! language (`"es"`, `"de"`, `"ja"`, or synthetic `"kl"`) with zero hardcoded language tables:
//! - **Pillar 1 — Multimodal Perceptual Pivots (`CVCL`, Vong et al. Science 2024):**
//!   Corroborated co-occurrence between an unknown surface form in `lang` and a grounded
//!   `ConceptId` (from vision/audio/sensor perception) binds `(lang, surface) -> ConceptId`.
//! - **Pillar 2 — Semi-Supervised Distributional Alignment + CSLS (`MUSE` / `BLISS`):**
//!   Builds normalized PPMI co-occurrence vectors over monolingual text in `lang`, fits a
//!   closed-form [`AlignedEncoderBridge`] from Pillar 1's perceptual seed anchors into `noema`'s
//!   hub space, and binds unseen non-visual words via Cross-Domain Similarity Local Scaling (CSLS).
//! - **Pillar 3 — Unsupervised Statistical Morphology Discovery:**
//!   Statistically discovers productive suffixes (`1..=4` chars across `>= min_stems` distinct
//!   stems) and resolves unseen inflected tokens back to bound stems without hardcoded rules.

use std::collections::{HashMap, HashSet};

use noema_core::{
    ConceptId, LanguageTag, cosine_similarity, l2_norm, l2_normalize, tokenize_words,
};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::encoder_alignment::{AlignedEncoderBridge, AnchorPair};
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

/// Summary of Pillar 2 monolingual distributional alignment + CSLS induction.
#[derive(Debug, Clone, PartialEq)]
pub struct CslsAlignmentReport {
    pub lang: LanguageTag,
    pub vocab_size: usize,
    pub seed_anchors: usize,
    pub newly_bound: Vec<(String, ConceptId, f32)>,
}

/// Computes Cross-Domain Similarity Local Scaling (`Conneau et al., ICLR 2018`):
/// `CSLS(x, y) = 2 * cos(x, y) - r_T(x) - r_S(y)`.
pub fn csls_score(x: &[f32], y: &[f32], r_t_x: f32, r_s_y: f32) -> f32 {
    2.0 * cosine_similarity(x, y) - r_t_x - r_s_y
}

/// Builds deterministic L2-normalized Positive Pointwise Mutual Information (PPMI) co-occurrence
/// embeddings from raw monolingual sentences in any language (pure Rust, zero external crates).
pub fn build_ppmi_embeddings(
    sentences: &[String],
    vocab_min_count: usize,
    window: usize,
    max_dim: usize,
) -> HashMap<String, Vec<f32>> {
    let min_cnt = vocab_min_count.max(1);
    let win = window.max(1);
    let cap_dim = max_dim.max(4);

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

    let mut out = HashMap::with_capacity(cooc.len());
    for (w, counts) in cooc {
        let r_sum = row_sums.get(&w).copied().unwrap_or(0.0).max(1e-9);
        let mut vec_f32 = vec![0.0f32; ctx_dim];
        for (c_idx, &cnt) in counts.iter().enumerate() {
            if cnt > 0.0 && col_sums[c_idx] > 1e-9 {
                let pmi = ((cnt * total_pairs) / (r_sum * col_sums[c_idx])).ln();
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

/// Language-agnostic three-pillar self-learning engine (`M34`).
#[derive(Debug, Clone)]
pub struct LanguageSelfLearner {
    pub min_pivot_evidence: f32,
    pivot_evidence: HashMap<(LanguageTag, String, ConceptId), f32>,
    bound_pivots: HashMap<LanguageTag, HashMap<String, ConceptId>>,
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

        let bridge = AlignedEncoderBridge::fit(&anchors, 1e-2, true)?;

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
    use noema_memory::seed_english_lexicon;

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
}
