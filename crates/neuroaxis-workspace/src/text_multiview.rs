//! Text Encoder C (`M118`): a sparse byte-trigram BM25 index over raw text, plus parameter-free
//! Reciprocal Rank Fusion (`R-276`) of the dense, late-interaction and sparse rankings.
//!
//! Trigrams see exact names, timestamps and inflected morphology that subword or whole-word views
//! miss, and need no tokenizer, vocabulary or language-specific table.

use std::collections::{BTreeMap, HashMap};

use burn::prelude::Device;
use neuroaxis_core::{ConceptId, LanguageTag};
use neuroaxis_grounding::features::tokenize_ordered_words;
use neuroaxis_grounding::{ContextualTextV2Handle, GroundingError};

/// Token-level late-interaction MaxSim (`ColBERT`) over L2-normalized contextual `512d` embeddings.
pub fn maxsim(query_toks: &[Vec<f32>], doc_toks: &[Vec<f32>]) -> f32 {
    if query_toks.is_empty() || doc_toks.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for q in query_toks {
        let mut best = f32::NEG_INFINITY;
        for d in doc_toks {
            let dot: f32 = q.iter().zip(d.iter()).map(|(a, b)| a * b).sum();
            if dot > best {
                best = dot;
            }
        }
        if best.is_finite() {
            sum += best;
        }
    }
    sum / query_toks.len() as f32
}
use neuroaxis_memory::AssociativeMemory;

use crate::text_train::build_clean_sense_profile_for_lang;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
/// Rank-smoothing constant from Cormack et al. 2009 (`R-276`).
const RRF_K: f32 = 60.0;

/// Calibrated weights `(w_dense, w_trigram, w_maxsim)` for 3-view RRF fusion (from the
/// non-eval `oasst1` multi-turn hybrid validation grid search; never tuned on test splits).
pub const RRF_WEIGHTS_3VIEW: [f32; 3] = [1.0, 1.0, 0.30];
/// Calibrated weights `(w_dense, w_trigram)` for 2-view RRF fusion (non-temporal queries).
pub const RRF_WEIGHTS_2VIEW: [f32; 2] = [1.0, 1.0];
/// Softened trigram weight `(w_dense, w_trigram)` for `LongMemEval` non-temporal queries so
/// sparse lexical overlap aids recall without drowning out dense/concept evidence (`P0-D`).
pub const RRF_WEIGHTS_2VIEW_SOFT: [f32; 2] = [1.0, 0.35];
/// Temporal-gated weights `(w_dense, w_trigram)` when a query specifies earliest/latest ordering.
/// Byte trigrams carry no timestamp signal and hurt `LongMemEval` temporal recall (`D-111`, `P0-D`).
pub const RRF_WEIGHTS_2VIEW_TEMPORAL: [f32; 2] = [1.0, 0.0];

/// Returns the sparse byte-trigram RRF weight for a `LongMemEval` query given whether it carries
/// an explicit temporal-ordering preference (`Earliest` / `Latest`).
#[inline]
pub fn longmemeval_rrf_weights(has_temporal_pref: bool, has_maxsim_view: bool) -> [f32; 3] {
    if has_temporal_pref {
        // Neither byte trigrams nor timestamp-blind MaxSim carry temporal-ordering signal.
        [RRF_WEIGHTS_2VIEW_TEMPORAL[0], RRF_WEIGHTS_2VIEW_TEMPORAL[1], 0.0]
    } else if has_maxsim_view {
        [
            RRF_WEIGHTS_3VIEW[0],
            RRF_WEIGHTS_2VIEW_SOFT[1],
            RRF_WEIGHTS_3VIEW[2],
        ]
    } else {
        [RRF_WEIGHTS_2VIEW_SOFT[0], RRF_WEIGHTS_2VIEW_SOFT[1], 0.0]
    }
}

/// Byte trigrams of every lowercased alphanumeric word, space-padded so word edges are visible.
/// Ordered, so float scores add up identically on every run.
fn byte_trigrams(text: &str) -> BTreeMap<[u8; 3], u32> {
    let mut counts = BTreeMap::new();
    let lower = text.to_lowercase();
    for word in lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        let padded = format!(" {word} ");
        for tri in padded.as_bytes().windows(3) {
            *counts.entry([tri[0], tri[1], tri[2]]).or_insert(0) += 1;
        }
    }
    counts
}

/// In-memory inverted index `byte trigram -> (document, term frequency)`.
#[derive(Debug, Clone, Default)]
pub struct ByteTrigramIndex {
    postings: HashMap<[u8; 3], Vec<(u32, u32)>>,
    doc_lens: Vec<f32>,
    mean_len: f32,
}

impl ByteTrigramIndex {
    pub fn build<'a>(docs: impl IntoIterator<Item = &'a str>) -> Self {
        let mut index = Self::default();
        for (doc, text) in docs.into_iter().enumerate() {
            let counts = byte_trigrams(text);
            index.doc_lens.push(counts.values().sum::<u32>() as f32);
            for (tri, tf) in counts {
                index.postings.entry(tri).or_default().push((doc as u32, tf));
            }
        }
        index.mean_len =
            (index.doc_lens.iter().sum::<f32>() / index.doc_lens.len().max(1) as f32).max(1.0);
        index
    }

    /// BM25 score of every indexed document, in insertion order.
    pub fn scores(&self, query: &str) -> Vec<f32> {
        let mut scores = vec![0.0f32; self.doc_lens.len()];
        let n = self.doc_lens.len() as f32;
        for tri in byte_trigrams(query).keys() {
            let Some(postings) = self.postings.get(tri) else {
                continue;
            };
            let df = postings.len() as f32;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(doc, tf) in postings {
                let tf = tf as f32;
                let len_norm = 1.0 - BM25_B + BM25_B * self.doc_lens[doc as usize] / self.mean_len;
                scores[doc as usize] += idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * len_norm);
            }
        }
        scores
    }

    /// Approximate heap footprint.
    pub fn size_bytes(&self) -> usize {
        let entry = size_of::<([u8; 3], Vec<(u32, u32)>)>() + 1;
        self.postings.capacity() * entry
            + self
                .postings
                .values()
                .map(|p| p.capacity() * size_of::<(u32, u32)>())
                .sum::<usize>()
            + self.doc_lens.capacity() * size_of::<f32>()
    }
}

/// Plane-2 zoom (`M146-4`): re-reads text token by token through `ContextualTextEncoderV2`'s
/// native `top4_mean_lin_v4` token head (replacing legacy standalone `SenseHead`).
#[derive(Clone, Copy)]
pub struct TextZoom<'a> {
    pub encoder: &'a ContextualTextV2Handle,
    pub device: &'a Device,
}

impl TextZoom<'_> {
    /// MaxSim of `query` against each doc using native contextual `512d` token spans.
    pub fn score_texts<'v>(
        &self,
        query: &str,
        docs: &[&str],
        _lookup: impl Fn(&str) -> Option<&'v [f32]>,
    ) -> Result<Vec<f32>, GroundingError> {
        let q_words = tokenize_ordered_words(query);
        let q_tok: Vec<Vec<f32>> = self
            .encoder
            .encode_token_embeddings(&q_words, self.device)?
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        let mut scores = Vec::with_capacity(docs.len());
        for d in docs {
            let d_words = tokenize_ordered_words(d);
            let d_tok: Vec<Vec<f32>> = self
                .encoder
                .encode_token_embeddings(&d_words, self.device)?
                .into_iter()
                .map(|(_, v)| v)
                .collect();
            scores.push(maxsim(&q_tok, &d_tok));
        }
        Ok(scores)
    }

    /// MaxSim of each `(tokens, masked target)` context (cropped to a local syntactic window around
    /// the target) against the language-aware clean profile of every candidate sense of `surface`.
    pub fn score_senses<'v>(
        &self,
        memory: &AssociativeMemory,
        lang: &LanguageTag,
        surface: &str,
        contexts: &[(Vec<String>, Option<usize>)],
        senses: &[ConceptId],
        _lookup: impl Fn(&str) -> Option<&'v [f32]>,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        const WINDOW_RADIUS: usize = 6;
        let mut ctx_toks = Vec::with_capacity(contexts.len());
        for (raw_toks, mpos) in contexts {
            let cleaned: Vec<String> = raw_toks
                .iter()
                .map(|t| {
                    t.trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase()
                })
                .collect();
            let window = if let Some(pos) = *mpos {
                if !cleaned.is_empty() {
                    let clamped = pos.min(cleaned.len() - 1);
                    let start = clamped.saturating_sub(WINDOW_RADIUS);
                    let end = (clamped + WINDOW_RADIUS + 1).min(cleaned.len());
                    cleaned[start..end].to_vec()
                } else {
                    cleaned
                }
            } else {
                cleaned
            };
            let toks: Vec<Vec<f32>> = self
                .encoder
                .encode_token_embeddings(&window, self.device)?
                .into_iter()
                .map(|(_, v)| v)
                .collect();
            ctx_toks.push(toks);
        }
        let mut prof_toks = Vec::with_capacity(senses.len());
        for &cid in senses {
            let profile = build_clean_sense_profile_for_lang(memory, cid, lang, Some(surface));
            let words = tokenize_ordered_words(&profile);
            let toks: Vec<Vec<f32>> = self
                .encoder
                .encode_token_embeddings(&words, self.device)?
                .into_iter()
                .map(|(_, v)| v)
                .collect();
            prof_toks.push(toks);
        }
        Ok(ctx_toks
            .iter()
            .map(|c| prof_toks.iter().map(|p| maxsim(c, p)).collect())
            .collect())
    }
}

/// Fuses per-view scores of the same candidates by weighted reciprocal rank and returns candidate
/// indices, best first. Equal scores share a rank, so candidates a view cannot tell apart gain
/// nothing from their order. Ties after fusion fall back to the first view, then to candidate order.
pub fn rrf_rank_weighted(views: &[Vec<f32>], weights: &[f32]) -> Vec<usize> {
    let Some(first) = views.first() else {
        return Vec::new();
    };
    let mut fused = vec![0.0f32; first.len()];
    for (idx, view) in views.iter().enumerate() {
        let w = weights.get(idx).copied().unwrap_or(1.0);
        if w <= 0.0 {
            continue;
        }
        let mut sorted = view.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        for (score, total) in view.iter().zip(&mut fused) {
            let rank = 1 + sorted.partition_point(|s| s.total_cmp(score).is_gt());
            *total += w / (RRF_K + rank as f32);
        }
    }
    let mut order: Vec<usize> = (0..fused.len()).collect();
    order.sort_by(|&a, &b| {
        fused[b]
            .total_cmp(&fused[a])
            .then_with(|| first[b].total_cmp(&first[a]))
    });
    order
}

/// Fuses per-view scores with equal weight (`1.0` each).
pub fn rrf_rank(views: &[Vec<f32>]) -> Vec<usize> {
    let weights = vec![1.0f32; views.len()];
    rrf_rank_weighted(views, &weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigram_index_matches_names_times_and_portuguese_morphology() {
        let docs = [
            "We talked about the weather for a while.",
            "Meet Katarzyna at 7:55 near the station.",
            "As gaivotas voavam sobre o cais.",
        ];
        let index = ByteTrigramIndex::build(docs);
        let best = |q: &str| rrf_rank(&[index.scores(q)])[0];
        assert_eq!(best("Katarzina?"), 1, "misspelled name");
        assert_eq!(best("what happens at 7:55"), 1, "timestamp");
        assert_eq!(best("gaivota voando"), 2, "inflected Portuguese");
        assert_eq!(index.scores("zzz"), vec![0.0; 3]);
        assert!(ByteTrigramIndex::build([]).scores("x").is_empty());
    }

    #[test]
    fn rrf_rewards_agreement_and_shares_ranks_on_ties() {
        // Candidate 1 is second in both views; 0 and 2 each win one view and come last in the other.
        let a = vec![0.9, 0.8, 0.1, 0.2];
        let b = vec![0.1, 0.8, 0.9, 0.2];
        assert_eq!(rrf_rank(&[a.clone(), b.clone()])[0], 1);
        // With heavy weight on view 0, view 0's winner takes #1 instead of the compromise candidate.
        assert_eq!(rrf_rank_weighted(&[a.clone(), b], &[1.0, 0.1])[0], 0);
        // A view that cannot separate the candidates leaves the other view's order intact.
        assert_eq!(rrf_rank(&[a, vec![0.0; 4]]), vec![0, 1, 3, 2]);
        assert!(rrf_rank(&[]).is_empty());
    }

    #[test]
    fn temporal_gate_disables_trigrams_on_ordering_queries() {
        let temporal = longmemeval_rrf_weights(true, false);
        assert_eq!(temporal, [1.0, 0.0, 0.0]);
        let temporal_3v = longmemeval_rrf_weights(true, true);
        assert_eq!(temporal_3v, [1.0, 0.0, 0.0]);
        let non_temporal = longmemeval_rrf_weights(false, false);
        assert!(non_temporal[1] > 0.0 && non_temporal[1] < 1.0);
        let non_temporal_3v = longmemeval_rrf_weights(false, true);
        assert!(non_temporal_3v[1] > 0.0 && non_temporal_3v[2] > 0.0);

        // With w_tri = 0.0, dense temporal order is preserved strictly even when trigrams disagree.
        let dense_temporal = vec![0.9, 0.7, 0.4, 0.1];
        let trigram_noise = vec![0.0, 0.2, 0.5, 1.0];
        assert_eq!(
            rrf_rank_weighted(&[dense_temporal, trigram_noise], &temporal[..2]),
            vec![0, 1, 2, 3]
        );
    }
}
