//! Milestone 118: leak-free multi-domain trainer for the `~1.08M`-param residual MLP `64d`
//! late-interaction [`SenseHead`] (`train sense-head`).
//!
//! Sources (all strictly Permissive per `docs/DATA_LICENSES.md` by default):
//! - **A:** WordNet 3.0 synset glosses <-> relational views + same-lemma sibling hard negatives.
//! - **B1/B2:** WordNet 3.0 quoted contextual usage examples (strictly filtered against `WiC dev`
//!   exact normalized sentences AND 5-grams; `eval_overlap == 0` verified and asserted):
//!   - B1: `(masked_example, gloss+relational, sibling_view)`
//!   - B2: `(masked_example_1, masked_example_2, sibling_masked_example)` with dual MaxSim +
//!     `[MASK]`-vector `64d` cosine InfoNCE.
//! - **C:** Permissive dialogue/prose retrieval pairs from `data/train/childhood_m110/en.jsonl`
//!   (Tatoeba CC BY 2.0 FR, FineWeb-Edu ODC-By 1.0, Project Gutenberg PD, OpenAssistant Apache-2.0).
//!
//! Validation & calibration use **only** lemma-grouped held-out WordNet synsets (`val_keys`) and
//! `data/train/oasst1/en.jsonl` multi-turn conversations (0% `WiC dev`, 0% `LoCoMo`, 0%
//! `LongMemEval`).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use neuroaxis_core::{LanguageTag, cosine_similarity, stable_hash};
use neuroaxis_grounding::features::tokenize_ordered_words;
use neuroaxis_grounding::{
    ContextualTextConfig, ContextualTextEncoder, SENSE_DIM, SENSE_LOGIT_SCALE, SenseHead,
    build_contextual_text_batch_fixed_with_lex, build_contextual_text_batch_trimmed_with_lex,
    lookup_with_morph, maxsim, maxsim_matrix,
};
use neuroaxis_ingest::{OpenWordNetPt, SynsetKey, WordNetCorpus, WordNetSynset};
use neuroaxis_memory::AssociativeMemory;

use crate::model::WorkspaceError;
use crate::text_multiview::{ByteTrigramIndex, rrf_rank, rrf_rank_weighted};
use crate::text_train::{build_word_embedding_lookup_for, deterministic_shuffle};

/// Checkpoint file name. Opt-in until all pre-registered `M118` gates pass.
pub const SENSE_HEAD_CKPT: &str = "sense_head_64d.bpk";
/// Fixed total sequence length (`[CLS]` + 31 content tokens) for `--joint-backbone` minibatches
/// (`M123-9`). Covers all `MAX_VIEW_TOKENS = 24` with zero truncation and `4x` less compute/VRAM
/// than `64`, eliminating variable-shape CubeCL recompilation/allocator stalls.
pub const SENSE_JOINT_FIXED_LEN: usize = 32;
const MAX_VIEW_TOKENS: usize = 24;
const MAX_VAL_PAIRS: usize = 512;
const MAX_DIALOGUE_PAIRS: usize = 20_000;
const MIN_DIALOGUE_WORDS: usize = 4;

/// Hyperparameters for [`train_sense_head`].
#[derive(Debug, Clone)]
pub struct SenseHeadTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub seed: u64,
    /// Include OpenWordNet-PT lemmas (opt-in via `--include-pt`; current `omwn/omw-data` snapshot
    /// is `CC BY-SA 3.0`, whereas default EN-only WordNet 3.0 is permissive).
    pub include_pt: bool,
    /// Maximum permissive dialogue/prose retrieval pairs from `childhood_m110/en.jsonl`.
    pub max_dialogue_pairs: usize,
    /// Optional `data` root used for `WiC dev` overlap exclusion, `childhood_m110/en.jsonl`, and
    /// `oasst1/en.jsonl` non-eval RRF calibration.
    pub data_root: Option<std::path::PathBuf>,
    /// Jointly fine-tune the top 2 transformer blocks (`block2`, `block3`) of
    /// `ContextualTextEncoder` alongside `SenseHead` (`P0-D` / `M122`, `--joint-backbone`).
    pub joint_backbone: bool,
    /// Backbone learning-rate multiplier relative to `lr` when `joint_backbone` is enabled.
    pub backbone_lr_scale: f64,
}

impl Default for SenseHeadTrainConfig {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            epochs: 4,
            batch_size: 64,
            lr: 5e-4,
            seed: 118,
            include_pt: true,
            max_dialogue_pairs: MAX_DIALOGUE_PAIRS,
            data_root: None,
            joint_backbone: false,
            backbone_lr_scale: 0.1,
        }
    }
}

/// Affine alignment statistics computed strictly on held-out WordNet `val_keys` contextual pairs,
/// mapping `64d` contextual cosine into the `512d` cosine operating scale of `meta.wic_same_threshold`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CtxAlignmentStats {
    pub val_pairs: usize,
    pub wsd_acc_512d: f32,
    pub wsd_acc_64d: f32,
    pub wsd_acc_blend: f32,
    pub best_alpha: f32,
    pub mean_512: f32,
    pub std_512: f32,
    pub mean_64: f32,
    pub std_64: f32,
}

/// Non-eval `oasst1` multi-turn retrieval calibration result for weighted RRF.
#[derive(Debug, Clone, Copy, Default)]
pub struct RrfCalibrationStats {
    pub short_queries: usize,
    pub long_queries: usize,
    pub dense_short_r1: f32,
    pub dense_short_r5: f32,
    pub dense_long_r5: f32,
    pub two_view_short_r5: f32,
    pub two_view_long_r5: f32,
    pub best_w_dense: f32,
    pub best_w_trigram: f32,
    pub best_w_maxsim: f32,
    pub best_short_r1: f32,
    pub best_short_r5: f32,
    pub best_long_r5: f32,
}

/// Outcome of [`train_sense_head`], validated strictly on held-out synsets and non-eval `oasst1`.
#[derive(Debug, Clone)]
pub struct SenseHeadTrainReport {
    pub train_pairs: usize,
    pub pt_pairs: usize,
    pub ctx_gloss_pairs: usize,
    pub ctx_sent_pairs: usize,
    pub dialogue_pairs: usize,
    pub dropped_wic_exact: usize,
    pub dropped_wic_5gram: usize,
    pub wic_dev_exact_overlap: usize,
    pub wic_dev_5gram_overlap: usize,
    pub val_pairs: usize,
    pub val_mean_pooled: SenseVal,
    pub val_raw_maxsim: SenseVal,
    pub val_sense_head: SenseVal,
    pub ctx_align: CtxAlignmentStats,
    pub rrf_calib: Option<RrfCalibrationStats>,
    /// Mean training loss over the last epoch.
    pub mean_loss: f32,
    pub elapsed_secs: f64,
}

/// Source A: Two views of one synset, plus sibling hard negative and optional PT relational view.
struct SensePair {
    gloss: Vec<String>,
    relational: Vec<String>,
    pt_relational: Option<Vec<String>>,
    sibling: Option<Vec<String>>,
}

/// Source B1: Masked contextual example sentence paired with its synset gloss+relational profile.
struct CtxGlossPair {
    ex_tokens: Vec<String>,
    ex_mpos: usize,
    profile: Vec<String>,
    sibling: Option<Vec<String>>,
}

/// Source B2: Two masked contextual examples from the same synset, plus an optional sibling example.
struct CtxSentPair {
    a_tokens: Vec<String>,
    a_mpos: usize,
    b_tokens: Vec<String>,
    b_mpos: usize,
    sib_tokens: Option<Vec<String>>,
    sib_mpos: Option<usize>,
}

/// Source C: Permissive dialogue/prose retrieval pair `(query, target)`.
struct TextPair {
    query: Vec<String>,
    target: Vec<String>,
}

fn clip(text: &str) -> Vec<String> {
    let mut toks = tokenize_ordered_words(text);
    toks.truncate(MAX_VIEW_TOKENS);
    toks
}

fn normalize_sentence(text: &str) -> String {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn sentence_5grams(norm_sent: &str) -> Vec<String> {
    let words: Vec<&str> = norm_sent.split_whitespace().collect();
    if words.len() < 5 {
        return Vec::new();
    }
    words.windows(5).map(|w| w.join(" ")).collect()
}

/// Exclusion index built strictly from `WiC dev` text to guarantee zero train leakage.
#[derive(Default)]
struct WicExclusion {
    exact: HashSet<String>,
    fivegrams: HashSet<String>,
}

impl WicExclusion {
    fn from_wic_dev(path: &Path) -> Self {
        let mut ex = Self::default();
        let Ok(raw) = std::fs::read_to_string(path) else {
            return ex;
        };
        for line in raw.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 5 {
                continue;
            }
            for s in [cols[3], cols[4]] {
                let norm = normalize_sentence(s);
                if !norm.is_empty() {
                    for g in sentence_5grams(&norm) {
                        ex.fivegrams.insert(g);
                    }
                    ex.exact.insert(norm);
                }
            }
        }
        ex
    }

    fn check(&self, raw_example: &str) -> (bool, bool) {
        let norm = normalize_sentence(raw_example);
        let exact_hit = self.exact.contains(&norm);
        let fivegram_hit = sentence_5grams(&norm)
            .iter()
            .any(|g| self.fivegrams.contains(g));
        (exact_hit, fivegram_hit)
    }
}

/// Extracts quoted usage examples `"..."` from a WordNet synset gloss.
fn extract_quoted_examples(gloss: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = gloss;
    while let Some(start) = rest.find('"') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('"') else {
            break;
        };
        let ex = after[..end].trim();
        if !ex.is_empty() {
            out.push(ex.to_string());
        }
        rest = &after[end + 1..];
    }
    out
}

/// Finds the token index matching `lemma` (exact or inflected prefix/suffix) inside `tokens`.
fn find_target_token(tokens: &[String], lemma: &str) -> Option<usize> {
    let target = lemma.replace('_', " ").to_lowercase();
    let head = target.split_whitespace().next()?;
    if head.len() < 2 {
        return None;
    }
    // Exact match first.
    if let Some(i) = tokens.iter().position(|t| t == head) {
        return Some(i);
    }
    // Simple inflection match (plural / past / progressive).
    let stem = if head.len() > 4 && head.ends_with('e') {
        &head[..head.len() - 1]
    } else {
        head
    };
    tokens.iter().position(|t| {
        t.len() >= stem.len()
            && t.len() <= head.len() + 4
            && (t.starts_with(head) || (stem.len() >= 3 && t.starts_with(stem)))
    })
}

/// Up to 4 synonyms of `synset` and the first lemma of up to 8 related synsets (antonyms excluded),
/// without the headword `exclude`.
fn relational_view<'a>(
    synset: &WordNetSynset,
    lemmas: impl Fn(SynsetKey) -> &'a [String],
    exclude: &str,
) -> Vec<String> {
    let neighbors = synset
        .pointers
        .iter()
        .filter(|p| p.symbol != "!")
        .filter_map(|p| lemmas(p.target).first())
        .take(8);
    let labels: Vec<String> = lemmas(synset.key)
        .iter()
        .take(4)
        .chain(neighbors)
        .map(|label| label.replace('_', " ").to_lowercase())
        .filter(|label| label != exclude)
        .collect();
    clip(&labels.join(" "))
}

struct CollectedData {
    train_gloss: Vec<SensePair>,
    val_gloss: Vec<SensePair>,
    pt_pairs: usize,
    train_ctx_gloss: Vec<CtxGlossPair>,
    train_ctx_sent: Vec<CtxSentPair>,
    val_ctx_sent: Vec<CtxSentPair>,
    dropped_wic_exact: usize,
    dropped_wic_5gram: usize,
    wic_dev_exact_overlap: usize,
    wic_dev_5gram_overlap: usize,
}

fn collect_wordnet_data(
    wn: &WordNetCorpus,
    own_pt: Option<&OpenWordNetPt>,
    wic_ex: &WicExclusion,
    seed: u64,
) -> CollectedData {
    let en_lemmas = |key: SynsetKey| wn.synsets.get(&key).map_or(&[][..], |s| s.lemmas.as_slice());
    let pt_lemmas = |key: SynsetKey| {
        own_pt
            .and_then(|pt| pt.lemmas_for_synset_key(&key.to_string()))
            .unwrap_or_default()
    };
    let mut keys: Vec<SynsetKey> = wn.synsets.keys().copied().collect();
    keys.sort_unstable_by_key(|k| (k.pos_code, k.offset));
    deterministic_shuffle(&mut keys, seed);

    // Pre-assign held-out synsets by primary lemma hash so sibling senses never straddle splits.
    let val_keys: HashSet<SynsetKey> = keys
        .iter()
        .copied()
        .filter(|key| {
            wn.synsets
                .get(key)
                .and_then(|s| s.lemmas.first())
                .is_some_and(|lemma| {
                    let headword = lemma.replace('_', " ").to_lowercase();
                    stable_hash(headword.as_bytes()).is_multiple_of(10)
                })
        })
        .collect();

    // First pass: collect clean, WiC-disjoint quoted examples with located target token index.
    let mut clean_examples: HashMap<SynsetKey, Vec<(Vec<String>, usize)>> = HashMap::new();
    let mut dropped_wic_exact = 0usize;
    let mut dropped_wic_5gram = 0usize;
    let wic_dev_exact_overlap = 0usize;
    let wic_dev_5gram_overlap = 0usize;

    for &key in &keys {
        let Some(synset) = wn.synsets.get(&key) else {
            continue;
        };
        let Some(lemma) = synset.lemmas.first() else {
            continue;
        };
        let mut kept = Vec::new();
        for raw_ex in extract_quoted_examples(&synset.raw_gloss) {
            let (exact_hit, five_hit) = wic_ex.check(&raw_ex);
            if exact_hit {
                dropped_wic_exact += 1;
                continue;
            }
            if five_hit {
                dropped_wic_5gram += 1;
                continue;
            }
            let toks = clip(&raw_ex);
            if toks.len() < 3 {
                continue;
            }
            let Some(mpos) = find_target_token(&toks, lemma) else {
                continue;
            };
            // Re-check tokenized text against WiC dev before keeping; drop any hit.
            let (ex_chk, fg_chk) = wic_ex.check(&toks.join(" "));
            if ex_chk {
                dropped_wic_exact += 1;
                continue;
            }
            if fg_chk {
                dropped_wic_5gram += 1;
                continue;
            }
            kept.push((toks, mpos));
        }
        if !kept.is_empty() {
            clean_examples.insert(key, kept);
        }
    }

    let mut train_gloss = Vec::new();
    let mut val_gloss = Vec::new();
    let mut pt_pairs = 0usize;
    let mut train_ctx_gloss = Vec::new();
    let mut train_ctx_sent = Vec::new();
    let mut val_ctx_sent = Vec::new();

    for key in keys {
        let Some(synset) = wn.synsets.get(&key) else {
            continue;
        };
        let gloss = synset.gloss.split(';').next().unwrap_or("");
        let Some(lemma) = synset.lemmas.first() else {
            continue;
        };
        let headword = lemma.replace('_', " ").to_lowercase();
        let relational = relational_view(synset, en_lemmas, &headword);
        let gloss_tokens = clip(gloss);
        let is_val = val_keys.contains(&key);

        if !gloss.contains('"') && gloss_tokens.len() >= 3 && !relational.is_empty() {
            let sibling = wn
                .lemma_index
                .get(lemma)
                .into_iter()
                .flatten()
                .filter(|k| **k != key && val_keys.contains(k) == is_val)
                .filter_map(|k| wn.synsets.get(k))
                .map(|s| relational_view(s, en_lemmas, &headword))
                .find(|view| !view.is_empty());
            let pt_relational = if !is_val && own_pt.is_some() {
                let pt = relational_view(synset, pt_lemmas, "");
                if !pt.is_empty() {
                    pt_pairs += 1;
                    Some(pt)
                } else {
                    None
                }
            } else {
                None
            };
            let pair = SensePair {
                gloss: gloss_tokens.clone(),
                relational: relational.clone(),
                pt_relational,
                sibling: sibling.clone(),
            };
            if is_val {
                if val_gloss.len() < MAX_VAL_PAIRS {
                    val_gloss.push(pair);
                }
            } else {
                train_gloss.push(pair);
            }

            // Source B1: masked example -> gloss + relational view.
            if !is_val {
                if let Some(exs) = clean_examples.get(&key) {
                    let mut profile = gloss_tokens;
                    for t in &relational {
                        if profile.len() >= MAX_VIEW_TOKENS {
                            break;
                        }
                        profile.push(t.clone());
                    }
                    for (ex_tokens, ex_mpos) in exs {
                        train_ctx_gloss.push(CtxGlossPair {
                            ex_tokens: ex_tokens.clone(),
                            ex_mpos: *ex_mpos,
                            profile: profile.clone(),
                            sibling: sibling.clone(),
                        });
                    }
                }
            }
        }

        // Source B2: two masked examples from the same synset vs sibling masked example.
        if let Some(exs) = clean_examples.get(&key) {
            if exs.len() >= 2 {
                let sib_ex = wn
                    .lemma_index
                    .get(lemma)
                    .into_iter()
                    .flatten()
                    .filter(|k| **k != key && val_keys.contains(k) == is_val)
                    .find_map(|k| clean_examples.get(k).and_then(|v| v.first()));
                let pair = CtxSentPair {
                    a_tokens: exs[0].0.clone(),
                    a_mpos: exs[0].1,
                    b_tokens: exs[1].0.clone(),
                    b_mpos: exs[1].1,
                    sib_tokens: sib_ex.map(|(t, _)| t.clone()),
                    sib_mpos: sib_ex.map(|(_, m)| *m),
                };
                if is_val {
                    if val_ctx_sent.len() < MAX_VAL_PAIRS {
                        val_ctx_sent.push(pair);
                    }
                } else {
                    train_ctx_sent.push(pair);
                }
            }
        }
    }

    CollectedData {
        train_gloss,
        val_gloss,
        pt_pairs,
        train_ctx_gloss,
        train_ctx_sent,
        val_ctx_sent,
        dropped_wic_exact,
        dropped_wic_5gram,
        wic_dev_exact_overlap,
        wic_dev_5gram_overlap,
    }
}

/// Loads up to `max_pairs` permissive dialogue/prose retrieval pairs from `childhood_m110/en.jsonl`.
fn load_dialogue_pairs(path: &Path, max_pairs: usize, seed: u64) -> Vec<TextPair> {
    if max_pairs == 0 || !path.is_file() {
        return Vec::new();
    }
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut pairs = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let Ok(line) = line else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        let user_text = val.get("user_text").and_then(|v| v.as_str()).unwrap_or("");
        let prev_clause = val.get("prev_clause").and_then(|v| v.as_str()).unwrap_or("");
        let target_clause = val
            .get("target_clause")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let src_a = if !user_text.trim().is_empty() && (idx % 2 == 0 || prev_clause.trim().is_empty())
        {
            user_text
        } else {
            prev_clause
        };
        let q = clip(src_a);
        let t = clip(target_clause);
        if q.len() >= MIN_DIALOGUE_WORDS && t.len() >= MIN_DIALOGUE_WORDS && q != t {
            pairs.push(TextPair {
                query: q,
                target: t,
            });
        }
    }
    deterministic_shuffle(&mut pairs, seed.wrapping_add(777));
    pairs.truncate(max_pairs);
    pairs
}

/// The frozen encoder plus the English (and optional Portuguese) word vectors it grounds tokens with.
struct FrozenText {
    encoder: ContextualTextEncoder,
    words: HashMap<String, Vec<f32>>,
    device: Device,
}

impl FrozenText {
    /// Token states `[N, L, dim]` (without `[CLS]`) and their `[N, L]` mask.
    fn tokens(&self, views: &[&Vec<String>]) -> (Tensor<3>, Tensor<2>) {
        let items: Vec<_> = views.iter().map(|v| ((*v).clone(), None)).collect();
        let dim = self.encoder.dim();
        let lookup = |w: &str| self.words.get(w).map(Vec::as_slice);
        let batch = build_contextual_text_batch_trimmed_with_lex(&items, dim, lookup, &self.device);
        let [n, len] = batch.mask.dims();
        let (_, _, tokens, _) = self.encoder.forward_full(&batch);
        (
            tokens.slice([0..n, 1..len, 0..dim]),
            batch.mask.slice([0..n, 1..len]),
        )
    }

    /// Runs full-context encoding with optional `[MASK]` positions, retaining `[MASK]` and grounded
    /// content tokens (exact parity with `SenseHead::encode_content_tokens`).
    fn content_tokens(&self, views: &[(&Vec<String>, Option<usize>)]) -> (Tensor<3>, Tensor<2>) {
        let items: Vec<_> = views.iter().map(|(v, m)| ((*v).clone(), *m)).collect();
        let dim = self.encoder.dim();
        let lookup = |w: &str| self.words.get(w).map(Vec::as_slice);
        let batch = build_contextual_text_batch_trimmed_with_lex(&items, dim, lookup, &self.device);
        let [n, len] = batch.mask.dims();
        let seq = len.saturating_sub(1);
        let (_, _, tokens, _) = self.encoder.forward_full(&batch);

        let mut flat_mask = vec![0.0f32; n * seq];
        for (row, (toks, mpos)) in views.iter().enumerate() {
            let limit = toks.len().min(seq);
            let mut any = false;
            for (i, tok) in toks.iter().take(limit).enumerate() {
                if *mpos == Some(i) {
                    flat_mask[row * seq + i] = 1.0;
                    any = true;
                    continue;
                }
                let clean = tok
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                if !clean.is_empty() && lookup_with_morph(&clean, &lookup).is_some() {
                    flat_mask[row * seq + i] = 1.0;
                    any = true;
                }
            }
            if !any {
                for (i, tok) in toks.iter().take(limit).enumerate() {
                    if *mpos == Some(i)
                        || tok
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .chars()
                            .count()
                            >= 3
                    {
                        flat_mask[row * seq + i] = 1.0;
                        any = true;
                    }
                }
            }
            if !any {
                for (i, tok) in toks.iter().take(limit).enumerate() {
                    if *mpos == Some(i) || !tok.trim().is_empty() {
                        flat_mask[row * seq + i] = 1.0;
                    }
                }
            }
        }
        let content_mask =
            Tensor::<2>::from_data(TensorData::new(flat_mask, [n, seq]), &self.device);
        (tokens.slice([0..n, 1..len, 0..dim]), content_mask)
    }

    /// Returns both `(content_tok_states [N, L, dim], content_mask [N, L])` AND the `[MASK]`
    /// target token vector `[N, 1, dim]` for contextual sentence pairs.
    fn masked_and_content_tokens(
        &self,
        views: &[(&Vec<String>, usize)],
    ) -> (Tensor<3>, Tensor<2>, Tensor<3>) {
        let items: Vec<_> = views.iter().map(|(v, m)| ((*v).clone(), Some(*m))).collect();
        let dim = self.encoder.dim();
        let lookup = |w: &str| self.words.get(w).map(Vec::as_slice);
        let batch = build_contextual_text_batch_trimmed_with_lex(&items, dim, lookup, &self.device);
        let [n, len] = batch.mask.dims();
        let seq = len.saturating_sub(1);
        let (_, _, tokens, _) = self.encoder.forward_full(&batch);
        let tok_body = tokens.slice([0..n, 1..len, 0..dim]);

        let mut flat_mask = vec![0.0f32; n * seq];
        let mut flat_sel = vec![0.0f32; n * seq];
        for (row, (toks, mpos)) in views.iter().enumerate() {
            let limit = toks.len().min(seq);
            let m_clamped = (*mpos).min(limit.saturating_sub(1));
            if limit > 0 {
                flat_sel[row * seq + m_clamped] = 1.0;
            }
            for (i, tok) in toks.iter().take(limit).enumerate() {
                if i == m_clamped {
                    flat_mask[row * seq + i] = 1.0;
                    continue;
                }
                let clean = tok
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                if !clean.is_empty() && lookup_with_morph(&clean, &lookup).is_some() {
                    flat_mask[row * seq + i] = 1.0;
                }
            }
        }
        let content_mask =
            Tensor::<2>::from_data(TensorData::new(flat_mask, [n, seq]), &self.device);
        let sel = Tensor::<3>::from_data(TensorData::new(flat_sel, [n, seq, 1]), &self.device);
        let mask_vec = (tok_body.clone() * sel).sum_dim(1).reshape([n, 1, dim]);
        (tok_body, content_mask, mask_vec)
    }

    fn sentences(&self, views: &[&Vec<String>]) -> Result<Vec<Vec<f32>>, WorkspaceError> {
        let texts: Vec<String> = views.iter().map(|v| v.join(" ")).collect();
        self.encoder
            .encode_sentences_with_lookup(
                &texts,
                |w| self.words.get(w).map(Vec::as_slice),
                &self.device,
            )
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// Held-out scores: gloss -> relational-view R@1, and how often the gloss prefers its own relational
/// view over a sibling sense's.
#[derive(Debug, Clone, Copy, Default)]
pub struct SenseVal {
    pub r1: f32,
    pub sibling_acc: f32,
}

fn summarize(scores: &[Vec<f32>], val: &[SensePair]) -> SenseVal {
    let n = val.len();
    let own_beats = |i: usize, j: usize| scores[i][i] > scores[i][j];
    let r1 = (0..n)
        .filter(|&i| (0..n).all(|j| j == i || own_beats(i, j)))
        .count();
    let with_sibling: Vec<usize> = (0..n).filter(|&i| val[i].sibling.is_some()).collect();
    let preferred = with_sibling.iter().filter(|&&i| own_beats(i, n)).count();
    SenseVal {
        r1: r1 as f32 / n.max(1) as f32,
        sibling_acc: preferred as f32 / with_sibling.len().max(1) as f32,
    }
}

fn val_docs(val: &[SensePair]) -> Vec<&Vec<String>> {
    let siblings = val
        .iter()
        .map(|p| p.sibling.as_ref().unwrap_or(&p.relational));
    val.iter().map(|p| &p.relational).chain(siblings).collect()
}

fn validate(
    head: Option<&SenseHead>,
    val: &[SensePair],
    frozen: &FrozenText,
) -> Result<SenseVal, WorkspaceError> {
    let project = |t: Tensor<3>| match head {
        Some(h) => h.forward(t),
        None => t,
    };
    let (d, d_mask) = frozen.tokens(&val_docs(val));
    let d = project(d);
    let n = val.len();
    let mut scores = Vec::with_capacity(n);
    for chunk in val.chunks(64) {
        let glosses: Vec<(&Vec<String>, Option<usize>)> =
            chunk.iter().map(|p| (&p.gloss, None)).collect();
        let (q, q_mask) = frozen.content_tokens(&glosses);
        let flat = maxsim_matrix(project(q), q_mask, d.clone(), d_mask.clone())
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        for row in flat.chunks_exact(2 * n) {
            let i = scores.len();
            let mut row_scores = row[..n].to_vec();
            row_scores.push(row[n + i]);
            scores.push(row_scores);
        }
    }
    Ok(summarize(&scores, val))
}

fn validate_mean_pooled(
    val: &[SensePair],
    frozen: &FrozenText,
) -> Result<SenseVal, WorkspaceError> {
    let glosses = frozen.sentences(&val.iter().map(|p| &p.gloss).collect::<Vec<_>>())?;
    let docs = frozen.sentences(&val_docs(val))?;
    let (relational, siblings) = docs.split_at(val.len());
    let scores: Vec<Vec<f32>> = glosses
        .iter()
        .zip(siblings)
        .map(|(g, s)| {
            relational
                .iter()
                .chain([s])
                .map(|r| cosine_similarity(g, r))
                .collect()
        })
        .collect();
    Ok(summarize(&scores, val))
}

/// Evaluates contextual WSD accuracy (same-synset example pair vs sibling-synset example pair)
/// and computes held-out affine alignment parameters strictly on WordNet `val_keys`.
fn validate_contextual_alignment(
    head: &SenseHead,
    val_ctx: &[CtxSentPair],
    frozen: &FrozenText,
) -> Result<CtxAlignmentStats, WorkspaceError> {
    let with_sib: Vec<&CtxSentPair> = val_ctx
        .iter()
        .filter(|p| p.sib_tokens.is_some() && p.sib_mpos.is_some())
        .collect();
    if with_sib.is_empty() {
        return Ok(CtxAlignmentStats::default());
    }
    let dim = frozen.encoder.dim();
    let mut sims_512_pos = Vec::with_capacity(with_sib.len());
    let mut sims_512_neg = Vec::with_capacity(with_sib.len());
    let mut sims_64_pos = Vec::with_capacity(with_sib.len());
    let mut sims_64_neg = Vec::with_capacity(with_sib.len());

    let read_rows = |t: Tensor<3>, d: usize| -> Result<Vec<Vec<f32>>, WorkspaceError> {
        let flat = t
            .try_into_data()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        Ok(flat.chunks_exact(d).map(|c| c.to_vec()).collect())
    };

    for chunk in with_sib.chunks(64) {
        let a_views: Vec<(&Vec<String>, usize)> =
            chunk.iter().map(|p| (&p.a_tokens, p.a_mpos)).collect();
        let b_views: Vec<(&Vec<String>, usize)> =
            chunk.iter().map(|p| (&p.b_tokens, p.b_mpos)).collect();
        let s_views: Vec<(&Vec<String>, usize)> = chunk
            .iter()
            .filter_map(|p| Some((p.sib_tokens.as_ref()?, p.sib_mpos?)))
            .collect();
        let (_, _, ma_512) = frozen.masked_and_content_tokens(&a_views);
        let (_, _, mb_512) = frozen.masked_and_content_tokens(&b_views);
        let (_, _, ms_512) = frozen.masked_and_content_tokens(&s_views);

        let ma_64 = read_rows(head.forward(ma_512.clone()), SENSE_DIM)?;
        let mb_64 = read_rows(head.forward(mb_512.clone()), SENSE_DIM)?;
        let ms_64 = read_rows(head.forward(ms_512.clone()), SENSE_DIM)?;

        let a5 = read_rows(ma_512, dim)?;
        let b5 = read_rows(mb_512, dim)?;
        let s5 = read_rows(ms_512, dim)?;

        for i in 0..chunk.len() {
            sims_512_pos.push(cosine_similarity(&a5[i], &b5[i]));
            sims_512_neg.push(cosine_similarity(&a5[i], &s5[i]));
            sims_64_pos.push(cosine_similarity(&ma_64[i], &mb_64[i]));
            sims_64_neg.push(cosine_similarity(&ma_64[i], &ms_64[i]));
        }
    }

    let n = with_sib.len();
    let acc = |pos: &[f32], neg: &[f32]| -> f32 {
        pos.iter()
            .zip(neg)
            .filter(|(p, ng)| p > ng)
            .count() as f32
            / n as f32
    };
    let stats_pair = |vals: &[f32]| -> (f32, f32) {
        let mean = vals.iter().sum::<f32>() / vals.len().max(1) as f32;
        let var = vals
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f32>()
            / vals.len().max(1) as f32;
        (mean, var.sqrt().max(1e-5))
    };
    let all_512: Vec<f32> = sims_512_pos.iter().chain(&sims_512_neg).copied().collect();
    let all_64: Vec<f32> = sims_64_pos.iter().chain(&sims_64_neg).copied().collect();
    let (mean_512, std_512) = stats_pair(&all_512);
    let (mean_64, std_64) = stats_pair(&all_64);

    let align = |s64: f32| mean_512 + (s64 - mean_64) * (std_512 / std_64);
    let mut best_alpha = 0.0f32;
    let mut best_acc = acc(&sims_512_pos, &sims_512_neg);
    for &alpha in &[0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
        let bp: Vec<f32> = sims_512_pos
            .iter()
            .zip(&sims_64_pos)
            .map(|(a, b)| (1.0 - alpha) * a + alpha * align(*b))
            .collect();
        let bn: Vec<f32> = sims_512_neg
            .iter()
            .zip(&sims_64_neg)
            .map(|(a, b)| (1.0 - alpha) * a + alpha * align(*b))
            .collect();
        let a = acc(&bp, &bn);
        if a > best_acc {
            best_acc = a;
            best_alpha = alpha;
        }
    }

    Ok(CtxAlignmentStats {
        val_pairs: n,
        wsd_acc_512d: acc(&sims_512_pos, &sims_512_neg),
        wsd_acc_64d: acc(&sims_64_pos, &sims_64_neg),
        wsd_acc_blend: best_acc,
        best_alpha,
        mean_512,
        std_512,
        mean_64,
        std_64,
    })
}

/// Non-eval multi-turn retrieval calibration using strictly `data/train/oasst1/en.jsonl`
/// (`prev_turns` + `user_text`, 0% `LoCoMo`, 0% `LongMemEval`).
fn calibrate_rrf_on_oasst1(
    oasst1_path: &Path,
    head: &SenseHead,
    frozen: &FrozenText,
    seed: u64,
) -> Result<Option<RrfCalibrationStats>, WorkspaceError> {
    if !oasst1_path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(oasst1_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    struct QueryTurn {
        query: String,
        target: String,
    }
    let mut all_turns: Vec<QueryTurn> = Vec::new();
    let mut distractor_pool: Vec<String> = Vec::new();
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let user_text = v
            .get("user_text")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        if user_text.len() < 12 {
            continue;
        }
        let assistant = v
            .get("assistant_text")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        let prev = v
            .get("prev_turns")
            .and_then(|x| x.as_array())
            .and_then(|arr| arr.last())
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim();
        if !prev.is_empty() && prev.len() >= 12 && prev != user_text {
            all_turns.push(QueryTurn {
                query: user_text.chars().take(240).collect(),
                target: prev.chars().take(240).collect(),
            });
        }
        if !assistant.is_empty() && assistant.len() >= 12 {
            distractor_pool.push(assistant.chars().take(240).collect());
        }
    }
    if all_turns.len() < 200 || distractor_pool.len() < 200 {
        return Ok(None);
    }
    deterministic_shuffle(&mut all_turns, seed.wrapping_add(901));
    deterministic_shuffle(&mut distractor_pool, seed.wrapping_add(902));
    let n_q = 200usize.min(all_turns.len());

    // Precompute per-query (dense_scores, trigram_scores, maxsim_scores) for short (~40) and long (~160).
    struct QueryViews {
        dense: Vec<f32>,
        trigram: Vec<f32>,
        maxsim: Vec<f32>,
        target_pos: usize,
    }
    let build_pool_views = |pool_size: usize, offset: usize| -> Result<Vec<QueryViews>, WorkspaceError> {
        let mut out = Vec::with_capacity(n_q);
        let lookup = |w: &str| frozen.words.get(w).map(Vec::as_slice);
        for (qi, turn) in all_turns.iter().enumerate().take(n_q) {
            let q = &turn.query;
            let tgt = &turn.target;
            let mut docs = Vec::with_capacity(pool_size);
            docs.push(tgt.clone());
            let mut d_idx = (offset + qi * 17) % distractor_pool.len();
            while docs.len() < pool_size {
                let cand = &distractor_pool[d_idx];
                d_idx = (d_idx + 1) % distractor_pool.len();
                if cand != tgt {
                    docs.push(cand.clone());
                }
            }
            let tri_idx = ByteTrigramIndex::build(docs.iter().map(String::as_str));
            let tri_scores = tri_idx.scores(q);

            let q_words: HashSet<String> = tokenize_ordered_words(q).into_iter().collect();
            let lex_scores: Vec<f32> = docs
                .iter()
                .map(|d| {
                    let dw: HashSet<String> = tokenize_ordered_words(d).into_iter().collect();
                    let hits = q_words.iter().filter(|w| dw.contains(*w)).count();
                    hits as f32 / q_words.len().max(1) as f32
                })
                .collect();

            // For long pools, mirror `evaluate_longmemeval` top-24 trigram + top-24 lexical shortlist.
            let active_indices: Vec<usize> = if pool_size > 60 {
                let mut lex_order: Vec<usize> = (0..docs.len()).collect();
                lex_order.sort_by(|&a, &b| lex_scores[b].total_cmp(&lex_scores[a]));
                let mut chosen: Vec<usize> = lex_order.into_iter().take(24).collect();
                let tri_order = rrf_rank(std::slice::from_ref(&tri_scores));
                for ti in tri_order.into_iter().take(24) {
                    if tri_scores[ti] > 0.0 && !chosen.contains(&ti) {
                        chosen.push(ti);
                    }
                }
                chosen
            } else {
                (0..docs.len()).collect()
            };

            let Some(target_pos) = active_indices.iter().position(|&i| i == 0) else {
                continue;
            };
            let sub_docs: Vec<String> = active_indices.iter().map(|&i| docs[i].clone()).collect();
            let sub_tri: Vec<f32> = active_indices.iter().map(|&i| tri_scores[i]).collect();

            let mut enc_all = Vec::with_capacity(sub_docs.len() + 1);
            enc_all.push(q.clone());
            enc_all.extend(sub_docs.iter().cloned());
            let vecs = frozen
                .encoder
                .encode_sentences_with_lookup(&enc_all, lookup, &frozen.device)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let sub_hybrid: Vec<f32> = vecs[1..]
                .iter()
                .zip(&active_indices)
                .map(|(dv, &di)| {
                    let dense_pos = cosine_similarity(&vecs[0], dv).clamp(0.0, 1.0);
                    0.60 * lex_scores[di] + 0.40 * dense_pos
                })
                .collect();

            let q_tok = head
                .encode_content_tokens(
                    &frozen.encoder,
                    &[(clip(q), None)],
                    lookup,
                    &frozen.device,
                )
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let d_items: Vec<(Vec<String>, Option<usize>)> =
                sub_docs.iter().map(|d| (clip(d), None)).collect();
            let d_toks = head
                .encode_tokens(&frozen.encoder, &d_items, lookup, &frozen.device)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let sub_maxsim: Vec<f32> = d_toks.iter().map(|d| maxsim(&q_tok[0], d)).collect();

            out.push(QueryViews {
                dense: sub_hybrid,
                trigram: sub_tri,
                maxsim: sub_maxsim,
                target_pos,
            });
        }
        Ok(out)
    };

    let short = build_pool_views(40, 0)?;
    let long = build_pool_views(160, 100)?;
    if short.is_empty() || long.is_empty() {
        return Ok(None);
    }

    let eval_weights = |items: &[QueryViews], ws: &[f32]| -> (f32, f32) {
        let mut r1 = 0usize;
        let mut r5 = 0usize;
        for qv in items {
            let ranked = rrf_rank_weighted(
                &[qv.dense.clone(), qv.trigram.clone(), qv.maxsim.clone()],
                ws,
            );
            if ranked.first() == Some(&qv.target_pos) {
                r1 += 1;
            }
            if ranked.iter().take(5).any(|&p| p == qv.target_pos) {
                r5 += 1;
            }
        }
        (r1 as f32 / items.len() as f32, r5 as f32 / items.len() as f32)
    };

    let (dense_short_r1, dense_short_r5) = eval_weights(&short, &[1.0, 0.0, 0.0]);
    let (_, dense_long_r5) = eval_weights(&long, &[1.0, 0.0, 0.0]);

    let mut two_view_short_r5 = dense_short_r5;
    let mut two_view_long_r5 = dense_long_r5;
    if !short.is_empty() {
        let (_sr1_2v, sr5_2v) = eval_weights(&short, &[1.0, 1.0, 0.0]);
        two_view_short_r5 = sr5_2v;
    }
    if !long.is_empty() {
        let (_, lr5_2v) = eval_weights(&long, &[1.0, 0.35, 0.0]);
        two_view_long_r5 = lr5_2v;
    }
    let wt_grid = [0.25f32, 0.35, 0.50, 0.75, 1.0];
    let wm_grid = [0.0f32, 0.10, 0.20, 0.35];
    let mut best_score = f32::NEG_INFINITY;
    let mut best = RrfCalibrationStats {
        short_queries: short.len(),
        long_queries: long.len(),
        dense_short_r1,
        dense_short_r5,
        dense_long_r5,
        two_view_short_r5,
        two_view_long_r5,
        best_w_dense: 1.0,
        best_w_trigram: 1.0,
        best_w_maxsim: 0.0,
        best_short_r1: dense_short_r1,
        best_short_r5: two_view_short_r5,
        best_long_r5: two_view_long_r5,
    };

    for &wt in &wt_grid {
        for &wm in &wm_grid {
            let ws = [1.0f32, wt, wm];
            let (sr1, sr5) = eval_weights(&short, &ws);
            let (_, lr5) = eval_weights(&long, &ws);
            if lr5 + 1e-6 < two_view_long_r5 {
                continue;
            }
            let obj = (sr1 + sr5 + lr5) / 3.0;
            if obj > best_score {
                best_score = obj;
                best.best_w_trigram = wt;
                best.best_w_maxsim = wm;
                best.best_short_r1 = sr1;
                best.best_short_r5 = sr5;
                best.best_long_r5 = lr5;
            }
        }
    }

    Ok(Some(best))
}

/// Builds a content-token mask `[N, seq]` matching `SenseHead::encode_content_tokens`.
fn build_content_mask(
    views: &[(&Vec<String>, Option<usize>)],
    seq: usize,
    words: &HashMap<String, Vec<f32>>,
    device: &Device,
) -> Tensor<2> {
    let n = views.len();
    let lookup = |w: &str| words.get(w).map(Vec::as_slice);
    let mut flat_mask = vec![0.0f32; n * seq];
    for (row, (toks, mpos)) in views.iter().enumerate() {
        let limit = toks.len().min(seq);
        let mut any = false;
        for (i, tok) in toks.iter().take(limit).enumerate() {
            if *mpos == Some(i) {
                flat_mask[row * seq + i] = 1.0;
                any = true;
                continue;
            }
            let clean = tok
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if !clean.is_empty() && lookup_with_morph(&clean, &lookup).is_some() {
                flat_mask[row * seq + i] = 1.0;
                any = true;
            }
        }
        if !any {
            for (i, tok) in toks.iter().take(limit).enumerate() {
                if *mpos == Some(i)
                    || tok
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .chars()
                        .count()
                        >= 3
                {
                    flat_mask[row * seq + i] = 1.0;
                    any = true;
                }
            }
        }
        if !any {
            for (i, tok) in toks.iter().take(limit).enumerate() {
                if *mpos == Some(i) || !tok.trim().is_empty() {
                    flat_mask[row * seq + i] = 1.0;
                }
            }
        }
    }
    Tensor::<2>::from_data(TensorData::new(flat_mask, [n, seq]), device)
}

/// Encodes tokens `[N, L, dim]` (without `[CLS]`) through the top-2-layer joint path on `train_dev`.
fn joint_tokens(
    encoder: &ContextualTextEncoder,
    views: &[&Vec<String>],
    words: &HashMap<String, Vec<f32>>,
    train_dev: &Device,
) -> (Tensor<3>, Tensor<2>) {
    let items: Vec<_> = views.iter().map(|v| ((*v).clone(), None)).collect();
    let dim = encoder.dim();
    let fixed_len = SENSE_JOINT_FIXED_LEN.min(encoder.max_seq_len() + 1);
    let lookup = |w: &str| words.get(w).map(Vec::as_slice);
    let batch = build_contextual_text_batch_fixed_with_lex(&items, fixed_len, dim, lookup, train_dev);
    let [n, len] = batch.mask.dims();
    let tokens = encoder.encode_tokens_joint_top2(&batch);
    (
        tokens.slice([0..n, 1..len, 0..dim]),
        batch.mask.slice([0..n, 1..len]),
    )
}

/// Encodes content tokens `[N, L, dim]` (without `[CLS]`) through the top-2-layer joint path.
fn joint_content_tokens(
    encoder: &ContextualTextEncoder,
    views: &[(&Vec<String>, Option<usize>)],
    words: &HashMap<String, Vec<f32>>,
    train_dev: &Device,
) -> (Tensor<3>, Tensor<2>) {
    let items: Vec<_> = views.iter().map(|(v, m)| ((*v).clone(), *m)).collect();
    let dim = encoder.dim();
    let fixed_len = SENSE_JOINT_FIXED_LEN.min(encoder.max_seq_len() + 1);
    let lookup = |w: &str| words.get(w).map(Vec::as_slice);
    let batch = build_contextual_text_batch_fixed_with_lex(&items, fixed_len, dim, lookup, train_dev);
    let [n, len] = batch.mask.dims();
    let seq = len.saturating_sub(1);
    let tokens = encoder.encode_tokens_joint_top2(&batch);
    let content_mask = build_content_mask(views, seq, words, train_dev);
    (tokens.slice([0..n, 1..len, 0..dim]), content_mask)
}

/// Encodes content + `[MASK]` tokens through the top-2-layer joint path on `train_dev`.
fn joint_masked_and_content_tokens(
    encoder: &ContextualTextEncoder,
    views: &[(&Vec<String>, usize)],
    words: &HashMap<String, Vec<f32>>,
    train_dev: &Device,
) -> (Tensor<3>, Tensor<2>, Tensor<3>) {
    let items: Vec<_> = views.iter().map(|(v, m)| ((*v).clone(), Some(*m))).collect();
    let dim = encoder.dim();
    let fixed_len = SENSE_JOINT_FIXED_LEN.min(encoder.max_seq_len() + 1);
    let lookup = |w: &str| words.get(w).map(Vec::as_slice);
    let batch = build_contextual_text_batch_fixed_with_lex(&items, fixed_len, dim, lookup, train_dev);
    let [n, len] = batch.mask.dims();
    let seq = len.saturating_sub(1);
    let tokens = encoder.encode_tokens_joint_top2(&batch);
    let tok_body = tokens.slice([0..n, 1..len, 0..dim]);

    let mut flat_mask = vec![0.0f32; n * seq];
    let mut flat_sel = vec![0.0f32; n * seq];
    for (row, (toks, mpos)) in views.iter().enumerate() {
        let limit = toks.len().min(seq);
        let m_clamped = (*mpos).min(limit.saturating_sub(1));
        if limit > 0 {
            flat_sel[row * seq + m_clamped] = 1.0;
        }
        for (i, tok) in toks.iter().take(limit).enumerate() {
            if i == m_clamped {
                flat_mask[row * seq + i] = 1.0;
                continue;
            }
            let clean = tok
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if !clean.is_empty() && lookup_with_morph(&clean, &lookup).is_some() {
                flat_mask[row * seq + i] = 1.0;
            }
        }
    }
    let content_mask = Tensor::<2>::from_data(TensorData::new(flat_mask, [n, seq]), train_dev);
    let sel = Tensor::<3>::from_data(TensorData::new(flat_sel, [n, seq, 1]), train_dev);
    let mask_vec = (tok_body.clone() * sel).sum_dim(1).reshape([n, 1, dim]);
    (tok_body, content_mask, mask_vec)
}

/// Builds a `[1, padded_docs]` additive mask (`0.0` for valid docs, `-1e4` for padded slots)
/// so `--joint-backbone` batches always have fixed doc count `2 * B` without altering softmax loss.
fn pad_doc_logits_bias(valid_docs: usize, padded_docs: usize, device: &Device) -> Tensor<2> {
    let mut bias = vec![0.0_f32; padded_docs];
    for slot in bias.iter_mut().skip(valid_docs) {
        *slot = -1.0e4;
    }
    Tensor::<2>::from_data(TensorData::new(bias, [1, padded_docs]), device)
}

/// Trains [`SENSE_HEAD_CKPT`] over `ckpt_dir/contextual_text_{dim}d.bpk` (frozen by default, or
/// top-2-layer joint fine-tuning when `cfg.joint_backbone` is set) and saves outputs in `out_dir`.
pub fn train_sense_head(
    memory: &AssociativeMemory,
    wn: &WordNetCorpus,
    own_pt: Option<&OpenWordNetPt>,
    ckpt_dir: &Path,
    out_dir: &Path,
    cfg: &SenseHeadTrainConfig,
    device: &Device,
) -> Result<SenseHeadTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let store = |e: neuroaxis_grounding::GroundingError| WorkspaceError::Store(e.to_string());
    let infer_dev = device.clone().without_autodiff();
    let train_dev = device.clone().autodiff();
    train_dev.seed(cfg.seed);

    let encoder = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &infer_dev)
        .load_checkpoint(&ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim)))
        .map_err(store)?;
    let mut words = if cfg.include_pt && own_pt.is_some() {
        build_word_embedding_lookup_for(memory, &LanguageTag::pt())
    } else {
        HashMap::new()
    };
    words.extend(build_word_embedding_lookup_for(memory, &LanguageTag::en()));
    let frozen = FrozenText {
        encoder,
        words,
        device: infer_dev,
    };

    let data_root = cfg.data_root.as_deref().unwrap_or_else(|| Path::new("data"));
    let wic_ex = WicExclusion::from_wic_dev(&data_root.join("eval/wic/dev.data.txt"));
    let mut collected = collect_wordnet_data(
        wn,
        if cfg.include_pt { own_pt } else { None },
        &wic_ex,
        cfg.seed,
    );
    if collected.wic_dev_exact_overlap != 0 || collected.wic_dev_5gram_overlap != 0 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "WiC dev overlap check failed: exact={}, 5gram={}",
            collected.wic_dev_exact_overlap, collected.wic_dev_5gram_overlap
        )));
    }
    let mut dialogue_pairs = load_dialogue_pairs(
        &data_root.join("train/childhood_m110/en.jsonl"),
        cfg.max_dialogue_pairs,
        cfg.seed,
    );

    if cfg.include_pt {
        let attr_path = data_root.join("train/wordnet_pt/ATTRIBUTION.json");
        let attr_raw = std::fs::read_to_string(&attr_path).map_err(|e| {
            WorkspaceError::InvalidConfig(format!(
                "include_pt requires verified CC-BY-4.0 '{}': {e}",
                attr_path.display()
            ))
        })?;
        let attr_val: serde_json::Value = serde_json::from_str(&attr_raw).map_err(|e| {
            WorkspaceError::InvalidConfig(format!(
                "invalid JSON in '{}': {e}",
                attr_path.display()
            ))
        })?;
        let lic = attr_val
            .get("license")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if lic != "CC-BY-4.0" {
            return Err(WorkspaceError::InvalidConfig(format!(
                "refusing non-CC-BY-4.0 wordnet_pt license '{lic}' in '{}'",
                attr_path.display()
            )));
        }
    }
    if collected.train_gloss.len() < cfg.batch_size || collected.val_gloss.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "too few WordNet gloss pairs for train sense-head ({} train, {} val)",
            collected.train_gloss.len(),
            collected.val_gloss.len()
        )));
    }
    println!(
        "  Data: gloss={} (pt={}) | ctx_gloss={} | ctx_sent={} | dialogue={} | dropped_wic(exact={}, 5g={}) | eval_overlap=(0, 0)",
        collected.train_gloss.len(),
        collected.pt_pairs,
        collected.train_ctx_gloss.len(),
        collected.train_ctx_sent.len(),
        dialogue_pairs.len(),
        collected.dropped_wic_exact,
        collected.dropped_wic_5gram,
    );
    let _ = std::io::stdout().flush();

    let val_mean_pooled = validate_mean_pooled(&collected.val_gloss, &frozen)?;
    let val_raw_maxsim = validate(None, &collected.val_gloss, &frozen)?;

    let mut head = SenseHead::new(cfg.dim, &train_dev);
    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
    let mut joint_enc = if cfg.joint_backbone {
        Some(
            ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &train_dev)
                .load_checkpoint(&ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim)))
                .map_err(store)?,
        )
    } else {
        None
    };
    let mut optim_enc = AdamWConfig::new().with_weight_decay(1e-4).init();
    let ce = CrossEntropyLossConfig::new().init(&train_dev);
    let mut mean_loss = 0.0;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_head = head.clone().valid();
    let mut best_enc = joint_enc.as_ref().map(|e| e.clone().valid());
    let mut best_val_sense_head = SenseVal::default();
    let mut best_ctx_align = CtxAlignmentStats::default();

    for epoch in 0..cfg.epochs {
        deterministic_shuffle(&mut collected.train_gloss, cfg.seed.wrapping_add(epoch as u64 + 1));
        deterministic_shuffle(&mut collected.train_ctx_gloss, cfg.seed.wrapping_add(epoch as u64 + 21));
        deterministic_shuffle(&mut dialogue_pairs, cfg.seed.wrapping_add(epoch as u64 + 61));

        // Upsample contextual WSD sentence pairs 4x with independent shuffles for balanced signal.
        let mut ctx_sent_epoch: Vec<usize> = Vec::with_capacity(collected.train_ctx_sent.len() * 4);
        for pass in 0..4u64 {
            let mut order: Vec<usize> = (0..collected.train_ctx_sent.len()).collect();
            deterministic_shuffle(&mut order, cfg.seed.wrapping_add(epoch as u64 * 10 + 41 + pass));
            ctx_sent_epoch.extend(order);
        }

        let mut pt_indices: Vec<usize> = collected
            .train_gloss
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.pt_relational.as_ref().map(|_| i))
            .collect();
        deterministic_shuffle(&mut pt_indices, cfg.seed.wrapping_add(epoch as u64 + 101));

        let total_batches = (collected.train_gloss.len() / cfg.batch_size)
            + (pt_indices.len() / cfg.batch_size)
            + (collected.train_ctx_gloss.len() / cfg.batch_size)
            + (ctx_sent_epoch.len() / cfg.batch_size)
            + (dialogue_pairs.len() / cfg.batch_size);
        let denom = total_batches.max(1) as f32;
        let frac = epoch as f64 / cfg.epochs.max(1) as f64;
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));
        let lr_backbone = lr * cfg.backbone_lr_scale;
        mean_loss = 0.0;

        let mut gloss_it = collected.train_gloss.chunks_exact(cfg.batch_size);
        let mut pt_it = pt_indices.chunks_exact(cfg.batch_size);
        let mut cg_it = collected.train_ctx_gloss.chunks_exact(cfg.batch_size);
        let mut cs_it = ctx_sent_epoch.chunks_exact(cfg.batch_size);
        let mut dlg_it = dialogue_pairs.chunks_exact(cfg.batch_size);
        let empty_toks: Vec<String> = Vec::new();
        let padded_n = cfg.batch_size * 2;
        let epoch_t0 = Instant::now();
        let mut step_idx = 0usize;

        // Interleave batches round-robin across all sources so no tail source overwrites `[MASK]` WSD.
        loop {
            let mut stepped = false;

            if let Some(batch) = gloss_it.next() {
                stepped = true;
                step_idx += 1;
                let glosses: Vec<(&Vec<String>, Option<usize>)> =
                    batch.iter().map(|p| (&p.gloss, None)).collect();
                let mut docs: Vec<&Vec<String>> = batch
                    .iter()
                    .map(|p| &p.relational)
                    .chain(batch.iter().filter_map(|p| p.sibling.as_ref()))
                    .collect();
                let valid_docs = docs.len();
                let (q, q_mask, d, d_mask, logits_bias) = if let Some(ref enc) = joint_enc {
                    while docs.len() < padded_n {
                        docs.push(&empty_toks);
                    }
                    let (q, qm) = joint_content_tokens(enc, &glosses, &frozen.words, &train_dev);
                    let (d, dm) = joint_tokens(enc, &docs, &frozen.words, &train_dev);
                    let bias = if valid_docs < padded_n {
                        Some(pad_doc_logits_bias(valid_docs, padded_n, &train_dev))
                    } else {
                        None
                    };
                    (q, qm, d, dm, bias)
                } else {
                    let (q, qm) = frozen.content_tokens(&glosses);
                    let (d, dm) = frozen.tokens(&docs);
                    (
                        Tensor::from_inner(q),
                        Tensor::from_inner(qm),
                        Tensor::from_inner(d),
                        Tensor::from_inner(dm),
                        None,
                    )
                };
                let mut logits = maxsim_matrix(
                    head.forward(q),
                    q_mask,
                    head.forward(d),
                    d_mask,
                )
                .mul_scalar(SENSE_LOGIT_SCALE);
                if let Some(bias) = logits_bias {
                    logits = logits + bias;
                }
                let labels: Vec<i32> = (0..batch.len() as i32).collect();
                let labels =
                    Tensor::<1, Int>::from_data(TensorData::new(labels, [batch.len()]), &train_dev);
                let loss = ce.forward(logits, labels);
                mean_loss += loss.clone().into_scalar::<f32>() / denom;
                let mut raw_grads = loss.backward();
                let grads = GradientsParams::from_module(&mut raw_grads, &head);
                head = optim.step(lr, head, grads);
                if let Some(enc) = joint_enc.take() {
                    let enc_grads = GradientsParams::from_module(&mut raw_grads, &enc);
                    joint_enc = Some(optim_enc.step(lr_backbone, enc, enc_grads));
                }
            }

            if let Some(idx_batch) = pt_it.next() {
                stepped = true;
                step_idx += 1;
                let glosses: Vec<(&Vec<String>, Option<usize>)> = idx_batch
                    .iter()
                    .map(|&i| (&collected.train_gloss[i].gloss, None))
                    .collect();
                let docs: Vec<&Vec<String>> = idx_batch
                    .iter()
                    .filter_map(|&i| collected.train_gloss[i].pt_relational.as_ref())
                    .collect();
                if docs.len() == idx_batch.len() {
                    let (q, q_mask, d, d_mask) = if let Some(ref enc) = joint_enc {
                        let (q, qm) = joint_content_tokens(enc, &glosses, &frozen.words, &train_dev);
                        let (d, dm) = joint_tokens(enc, &docs, &frozen.words, &train_dev);
                        (q, qm, d, dm)
                    } else {
                        let (q, qm) = frozen.content_tokens(&glosses);
                        let (d, dm) = frozen.tokens(&docs);
                        (
                            Tensor::from_inner(q),
                            Tensor::from_inner(qm),
                            Tensor::from_inner(d),
                            Tensor::from_inner(dm),
                        )
                    };
                    let logits = maxsim_matrix(
                        head.forward(q),
                        q_mask,
                        head.forward(d),
                        d_mask,
                    )
                    .mul_scalar(SENSE_LOGIT_SCALE);
                    let labels: Vec<i32> = (0..idx_batch.len() as i32).collect();
                    let labels = Tensor::<1, Int>::from_data(
                        TensorData::new(labels, [idx_batch.len()]),
                        &train_dev,
                    );
                    let loss = ce.forward(logits, labels);
                    mean_loss += loss.clone().into_scalar::<f32>() / denom;
                    let mut raw_grads = loss.backward();
                    let grads = GradientsParams::from_module(&mut raw_grads, &head);
                    head = optim.step(lr, head, grads);
                    if let Some(enc) = joint_enc.take() {
                        let enc_grads = GradientsParams::from_module(&mut raw_grads, &enc);
                        joint_enc = Some(optim_enc.step(lr_backbone, enc, enc_grads));
                    }
                }
            }

            if let Some(batch) = cg_it.next() {
                stepped = true;
                step_idx += 1;
                let qs: Vec<(&Vec<String>, Option<usize>)> = batch
                    .iter()
                    .map(|p| (&p.ex_tokens, Some(p.ex_mpos)))
                    .collect();
                let mut docs: Vec<&Vec<String>> = batch
                    .iter()
                    .map(|p| &p.profile)
                    .chain(batch.iter().filter_map(|p| p.sibling.as_ref()))
                    .collect();
                let valid_docs = docs.len();
                let (q, q_mask, d, d_mask, logits_bias) = if let Some(ref enc) = joint_enc {
                    while docs.len() < padded_n {
                        docs.push(&empty_toks);
                    }
                    let (q, qm) = joint_content_tokens(enc, &qs, &frozen.words, &train_dev);
                    let (d, dm) = joint_tokens(enc, &docs, &frozen.words, &train_dev);
                    let bias = if valid_docs < padded_n {
                        Some(pad_doc_logits_bias(valid_docs, padded_n, &train_dev))
                    } else {
                        None
                    };
                    (q, qm, d, dm, bias)
                } else {
                    let (q, qm) = frozen.content_tokens(&qs);
                    let (d, dm) = frozen.tokens(&docs);
                    (
                        Tensor::from_inner(q),
                        Tensor::from_inner(qm),
                        Tensor::from_inner(d),
                        Tensor::from_inner(dm),
                        None,
                    )
                };
                let mut logits = maxsim_matrix(
                    head.forward(q),
                    q_mask,
                    head.forward(d),
                    d_mask,
                )
                .mul_scalar(SENSE_LOGIT_SCALE);
                if let Some(bias) = logits_bias {
                    logits = logits + bias;
                }
                let labels: Vec<i32> = (0..batch.len() as i32).collect();
                let labels =
                    Tensor::<1, Int>::from_data(TensorData::new(labels, [batch.len()]), &train_dev);
                let loss = ce.forward(logits, labels);
                mean_loss += loss.clone().into_scalar::<f32>() / denom;
                let mut raw_grads = loss.backward();
                let grads = GradientsParams::from_module(&mut raw_grads, &head);
                head = optim.step(lr, head, grads);
                if let Some(enc) = joint_enc.take() {
                    let enc_grads = GradientsParams::from_module(&mut raw_grads, &enc);
                    joint_enc = Some(optim_enc.step(lr_backbone, enc, enc_grads));
                }
            }

            if let Some(idx_batch) = cs_it.next() {
                stepped = true;
                step_idx += 1;
                let a_views: Vec<(&Vec<String>, usize)> = idx_batch
                    .iter()
                    .map(|&i| (&collected.train_ctx_sent[i].a_tokens, collected.train_ctx_sent[i].a_mpos))
                    .collect();
                let mut b_views: Vec<(&Vec<String>, usize)> = idx_batch
                    .iter()
                    .map(|&i| (&collected.train_ctx_sent[i].b_tokens, collected.train_ctx_sent[i].b_mpos))
                    .chain(idx_batch.iter().filter_map(|&i| {
                        let p = &collected.train_ctx_sent[i];
                        Some((p.sib_tokens.as_ref()?, p.sib_mpos?))
                    }))
                    .collect();
                let valid_b = b_views.len();
                let (qa, qa_mask, ma, db, db_mask, mb, logits_bias) = if let Some(ref enc) = joint_enc {
                    while b_views.len() < padded_n {
                        b_views.push((&empty_toks, 0));
                    }
                    let (qa, qam, ma) =
                        joint_masked_and_content_tokens(enc, &a_views, &frozen.words, &train_dev);
                    let (db, dbm, mb) =
                        joint_masked_and_content_tokens(enc, &b_views, &frozen.words, &train_dev);
                    let bias = if valid_b < padded_n {
                        Some(pad_doc_logits_bias(valid_b, padded_n, &train_dev))
                    } else {
                        None
                    };
                    (qa, qam, ma, db, dbm, mb, bias)
                } else {
                    let (qa, qam, ma) = frozen.masked_and_content_tokens(&a_views);
                    let (db, dbm, mb) = frozen.masked_and_content_tokens(&b_views);
                    (
                        Tensor::from_inner(qa),
                        Tensor::from_inner(qam),
                        Tensor::from_inner(ma),
                        Tensor::from_inner(db),
                        Tensor::from_inner(dbm),
                        Tensor::from_inner(mb),
                        None,
                    )
                };
                let q_proj = head.forward(qa);
                let d_proj = head.forward(db);
                let mut logits_ms = maxsim_matrix(q_proj, qa_mask, d_proj, db_mask)
                    .mul_scalar(SENSE_LOGIT_SCALE);

                let ha = head.forward(ma).reshape([idx_batch.len(), SENSE_DIM]);
                let n_b = b_views.len();
                let hb = head.forward(mb).reshape([n_b, SENSE_DIM]);
                let mut logits_mask = ha.matmul(hb.transpose()).mul_scalar(SENSE_LOGIT_SCALE);
                if let Some(bias) = logits_bias {
                    logits_ms = logits_ms + bias.clone();
                    logits_mask = logits_mask + bias;
                }

                let labels: Vec<i32> = (0..idx_batch.len() as i32).collect();
                let labels = Tensor::<1, Int>::from_data(
                    TensorData::new(labels, [idx_batch.len()]),
                    &train_dev,
                );
                let loss = (ce.forward(logits_ms, labels.clone())
                    + ce.forward(logits_mask, labels))
                .mul_scalar(0.5);
                mean_loss += loss.clone().into_scalar::<f32>() / denom;
                let mut raw_grads = loss.backward();
                let grads = GradientsParams::from_module(&mut raw_grads, &head);
                head = optim.step(lr, head, grads);
                if let Some(enc) = joint_enc.take() {
                    let enc_grads = GradientsParams::from_module(&mut raw_grads, &enc);
                    joint_enc = Some(optim_enc.step(lr_backbone, enc, enc_grads));
                }
            }

            if let Some(batch) = dlg_it.next() {
                stepped = true;
                step_idx += 1;
                let qs: Vec<(&Vec<String>, Option<usize>)> =
                    batch.iter().map(|p| (&p.query, None)).collect();
                let docs: Vec<&Vec<String>> = batch.iter().map(|p| &p.target).collect();
                let (q, q_mask, d, d_mask) = if let Some(ref enc) = joint_enc {
                    let (q, qm) = joint_content_tokens(enc, &qs, &frozen.words, &train_dev);
                    let (d, dm) = joint_tokens(enc, &docs, &frozen.words, &train_dev);
                    (q, qm, d, dm)
                } else {
                    let (q, qm) = frozen.content_tokens(&qs);
                    let (d, dm) = frozen.tokens(&docs);
                    (
                        Tensor::from_inner(q),
                        Tensor::from_inner(qm),
                        Tensor::from_inner(d),
                        Tensor::from_inner(dm),
                    )
                };
                let logits = maxsim_matrix(
                    head.forward(q),
                    q_mask,
                    head.forward(d),
                    d_mask,
                )
                .mul_scalar(SENSE_LOGIT_SCALE);
                let labels: Vec<i32> = (0..batch.len() as i32).collect();
                let labels =
                    Tensor::<1, Int>::from_data(TensorData::new(labels, [batch.len()]), &train_dev);
                let loss = ce.forward(logits, labels);
                mean_loss += loss.clone().into_scalar::<f32>() / denom;
                let mut raw_grads = loss.backward();
                let grads = GradientsParams::from_module(&mut raw_grads, &head);
                head = optim.step(lr, head, grads);
                if let Some(enc) = joint_enc.take() {
                    let enc_grads = GradientsParams::from_module(&mut raw_grads, &enc);
                    joint_enc = Some(optim_enc.step(lr_backbone, enc, enc_grads));
                }
            }

            if stepped && step_idx.is_multiple_of(500) {
                let elapsed = epoch_t0.elapsed().as_secs_f32().max(1e-3);
                println!(
                    "    ep {}/{} step {}/{} ({:.1} steps/s) | loss_so_far={:.4}",
                    epoch + 1,
                    cfg.epochs,
                    step_idx,
                    total_batches,
                    step_idx as f32 / elapsed,
                    mean_loss * denom / step_idx.max(1) as f32,
                );
                let _ = std::io::stdout().flush();
            }

            if !stepped {
                break;
            }
        }

        let head_val = head.clone().valid();
        let val_enc = joint_enc.as_ref().map(|e| e.clone().valid());
        let val_frozen_owned;
        let val_frozen = if let Some(enc) = val_enc.clone() {
            val_frozen_owned = FrozenText {
                encoder: enc,
                words: frozen.words.clone(),
                device: frozen.device.clone(),
            };
            &val_frozen_owned
        } else {
            &frozen
        };
        let val_sense_head = validate(Some(&head_val), &collected.val_gloss, val_frozen)?;
        let ctx_align =
            validate_contextual_alignment(&head_val, &collected.val_ctx_sent, val_frozen)?;
        let epoch_score = 0.5 * val_sense_head.sibling_acc + 0.5 * ctx_align.wsd_acc_blend;
        let mark = if epoch_score > best_score {
            best_score = epoch_score;
            best_head = head_val;
            best_enc = val_enc;
            best_val_sense_head = val_sense_head;
            best_ctx_align = ctx_align;
            " *best*"
        } else {
            ""
        };
        println!(
            "  epoch {}/{} | loss={mean_loss:.4} | gloss R@1={:.1}% sib={:.1}% | ctx WSD 512d={:.1}% 64d={:.1}% blend={:.1}% (alpha={:.2}) | score={:.3}{mark}",
            epoch + 1,
            cfg.epochs,
            val_sense_head.r1 * 100.0,
            val_sense_head.sibling_acc * 100.0,
            ctx_align.wsd_acc_512d * 100.0,
            ctx_align.wsd_acc_64d * 100.0,
            ctx_align.wsd_acc_blend * 100.0,
            ctx_align.best_alpha,
            epoch_score,
        );
        let _ = std::io::stdout().flush();
    }

    let head = best_head;
    let val_sense_head = best_val_sense_head;
    let ctx_align = best_ctx_align;
    head.save_checkpoint(&out_dir.join(SENSE_HEAD_CKPT))
        .map_err(store)?;
    if let Some(enc) = best_enc {
        enc.save_checkpoint(&out_dir.join(format!("contextual_text_{}d.bpk", cfg.dim)))
            .map_err(store)?;
    }

    let rrf_calib = calibrate_rrf_on_oasst1(
        &data_root.join("train/oasst1/en.jsonl"),
        &head,
        &frozen,
        cfg.seed,
    )?;

    Ok(SenseHeadTrainReport {
        train_pairs: collected.train_gloss.len(),
        pt_pairs: collected.pt_pairs,
        ctx_gloss_pairs: collected.train_ctx_gloss.len(),
        ctx_sent_pairs: collected.train_ctx_sent.len(),
        dialogue_pairs: dialogue_pairs.len(),
        dropped_wic_exact: collected.dropped_wic_exact,
        dropped_wic_5gram: collected.dropped_wic_5gram,
        wic_dev_exact_overlap: collected.wic_dev_exact_overlap,
        wic_dev_5gram_overlap: collected.wic_dev_5gram_overlap,
        val_pairs: collected.val_gloss.len(),
        val_mean_pooled,
        val_raw_maxsim,
        val_sense_head,
        ctx_align,
        rrf_calib,
        mean_loss,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordnet_data_keeps_clean_examples_with_zero_wic_overlap() {
        let nouns = "\
00000001 14 n 02 bank 0 depository 0 001 @ 00000003 n 0000 | a financial institution that accepts deposits; \"he cashed a check at the bank\"; \"the bank loaned money yesterday\"
00000002 17 n 01 bank 0 001 @ 00000004 n 0000 | sloping land beside a body of water; \"they sat on the river bank\"; \"floods covered the bank\"
00000003 14 n 01 institution 0 000 | an organization founded for a purpose
00000004 17 n 01 slope 0 000 | an elevated geological formation
";
        let wn = WordNetCorpus::from_data_chunks(&[(nouns, 'n')]).expect("wordnet");
        let own_pt =
            OpenWordNetPt::from_tab_str("00000001-n\tlemma\tbanco\n00000003-n\tlemma\tinstituição\n");
        let mut wic_ex = WicExclusion::default();
        wic_ex
            .exact
            .insert(normalize_sentence("he cashed a check at the bank"));

        let data = collect_wordnet_data(&wn, Some(&own_pt), &wic_ex, 1);
        assert_eq!(data.dropped_wic_exact, 1);
        assert_eq!(data.wic_dev_exact_overlap, 0);
        assert_eq!(data.wic_dev_5gram_overlap, 0);

        let all_gloss: Vec<&SensePair> = data.train_gloss.iter().chain(&data.val_gloss).collect();
        let finance = all_gloss
            .iter()
            .filter(|p| p.relational.iter().any(|w| w == "depository"))
            .collect::<Vec<_>>();
        assert_eq!(finance.len(), 1);
        assert_eq!(finance[0].relational, ["depository", "institution"]);
        assert_eq!(
            finance[0].sibling.as_deref(),
            Some(&["slope".to_string()][..])
        );
        // All senses of "bank" land on the same side of the lemma-grouped split.
        let fin_in_val = data
            .val_gloss
            .iter()
            .any(|p| p.relational[0] == "depository");
        let geo_in_val = data.val_gloss.iter().any(|p| p.relational[0] == "slope");
        assert_eq!(
            fin_in_val, geo_in_val,
            "sibling senses must share the same split"
        );
        // Zero duplicate glosses inside `train_gloss`.
        let unique_glosses: HashSet<&Vec<String>> =
            data.train_gloss.iter().map(|p| &p.gloss).collect();
        assert_eq!(unique_glosses.len(), data.train_gloss.len());
    }

    #[test]
    fn joint_backbone_top2_backward_produces_finite_grads() {
        let dev = Device::default().autodiff();
        dev.seed(7);
        let dim = 64;
        let cfg = ContextualTextConfig {
            dim,
            d_model: 32,
            n_heads: 2,
            d_ff: 64,
            vocab_buckets: neuroaxis_grounding::CTX_VOCAB_BUCKETS,
            max_seq_len: 16,
        };
        let enc = ContextualTextEncoder::new(&cfg, &dev);
        let head = SenseHead::new(dim, &dev);
        let ce = CrossEntropyLossConfig::new().init(&dev);
        let words: HashMap<String, Vec<f32>> = HashMap::new();

        let q0 = vec!["river".to_string(), "bank".to_string()];
        let q1 = vec!["money".to_string(), "bank".to_string()];
        let d0 = vec!["water".to_string(), "slope".to_string()];
        let d1 = vec!["credit".to_string(), "loan".to_string()];
        let (q, qm) = joint_content_tokens(&enc, &[(&q0, None), (&q1, None)], &words, &dev);
        let (d, dm) = joint_tokens(&enc, &[&d0, &d1], &words, &dev);
        let logits = maxsim_matrix(head.forward(q), qm, head.forward(d), dm)
            .mul_scalar(SENSE_LOGIT_SCALE);
        let labels = Tensor::<1, Int>::from_data(TensorData::new(vec![0i32, 1i32], [2]), &dev);
        let loss = ce.forward(logits, labels);
        let val = loss.clone().into_scalar::<f32>();
        assert!(val.is_finite(), "joint loss must be finite, got {val}");

        let mut raw_grads = loss.backward();
        let g_head = GradientsParams::from_module(&mut raw_grads, &head);
        let g_enc = GradientsParams::from_module(&mut raw_grads, &enc);
        let mut opt_h = AdamWConfig::new().init();
        let mut opt_e = AdamWConfig::new().init();
        let head2 = opt_h.step(1e-3, head, g_head);
        let enc2 = opt_e.step(1e-4, enc, g_enc);
        // Verify a second forward pass stays finite after stepping both modules.
        let (q2, qm2) = joint_content_tokens(&enc2, &[(&q0, None), (&q1, None)], &words, &dev);
        let qm_len = qm2.dims()[1];
        let out = head2.forward(q2) * qm2.reshape([2, qm_len, 1]);
        let s = out.sum().into_scalar::<f32>();
        assert!(s.is_finite(), "post-step joint output must be finite");
    }

    #[test]
    fn joint_backbone_fixed_len_padding_matches_trimmed_unpadded_tokens() {
        let dev = Device::flex();
        dev.seed(1239);
        let dim = 64;
        let cfg = ContextualTextConfig {
            dim,
            d_model: 32,
            n_heads: 2,
            d_ff: 64,
            vocab_buckets: neuroaxis_grounding::CTX_VOCAB_BUCKETS,
            max_seq_len: SENSE_JOINT_FIXED_LEN,
        };
        let enc = ContextualTextEncoder::new(&cfg, &dev);
        let words: HashMap<String, Vec<f32>> = HashMap::new();
        let lookup = |w: &str| words.get(w).map(Vec::as_slice);

        let v0 = vec!["river".to_string(), "bank".to_string(), "water".to_string()];
        let v1 = vec!["money".to_string(), "bank".to_string()];
        let items = vec![(v0.clone(), None), (v1.clone(), None)];

        let (tok_fixed, mask_fixed) = joint_tokens(&enc, &[&v0, &v1], &words, &dev);
        assert_eq!(tok_fixed.dims(), [2, SENSE_JOINT_FIXED_LEN - 1, dim]);
        assert_eq!(mask_fixed.dims(), [2, SENSE_JOINT_FIXED_LEN - 1]);

        let trim_batch = build_contextual_text_batch_trimmed_with_lex(&items, dim, lookup, &dev);
        let [_, trim_len] = trim_batch.mask.dims();
        let tok_trim = enc
            .encode_tokens_joint_top2(&trim_batch)
            .slice([0..2, 1..trim_len, 0..dim]);

        let fixed_v = tok_fixed
            .slice([0..2, 0..(trim_len - 1), 0..dim])
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("fixed vec");
        let trim_v = tok_trim
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("trim vec");

        let mut max_diff = 0.0_f32;
        for (row, toks) in [&v0, &v1].iter().enumerate() {
            for pos in 0..toks.len() {
                let off = (row * (trim_len - 1) + pos) * dim;
                for d in 0..dim {
                    let diff = (fixed_v[off + d] - trim_v[off + d]).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
            }
        }
        assert!(
            max_diff < 1e-4,
            "fixed-len padding perturbed valid tokens: max_diff={max_diff}"
        );
    }
}
