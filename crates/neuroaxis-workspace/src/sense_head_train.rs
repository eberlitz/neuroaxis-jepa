//! Milestone 118: leak-free trainer for the `64d` late-interaction [`SenseHead`] (`train sense-head`).
//!
//! Contrasts each WordNet synset's gloss with its relational view (synonyms and neighbors, in English
//! and, where OpenWordNet-PT has them, Portuguese) under MaxSim InfoNCE, with a sibling sense of the
//! same word as hard negative. The encoder stays frozen. WordNet example quotes are never used,
//! because `WiC` is partly built from them.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use neuroaxis_core::{LanguageTag, cosine_similarity, stable_hash};
use neuroaxis_grounding::features::tokenize_ordered_words;
use neuroaxis_grounding::{
    ContextualTextConfig, ContextualTextEncoder, SENSE_LOGIT_SCALE, SenseHead,
    build_contextual_text_batch_trimmed_with_lex, lookup_with_morph, maxsim_matrix,
};
use neuroaxis_ingest::{OpenWordNetPt, SynsetKey, WordNetCorpus, WordNetSynset};
use neuroaxis_memory::AssociativeMemory;

use crate::model::WorkspaceError;
use crate::text_train::{build_word_embedding_lookup_for, deterministic_shuffle};

/// Checkpoint file name. Opt-in: engines load it only if it is copied into `data/checkpoints/`.
pub const SENSE_HEAD_CKPT: &str = "sense_head_64d.bpk";
const MAX_VIEW_TOKENS: usize = 24;
const MAX_VAL_PAIRS: usize = 512;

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
}

impl Default for SenseHeadTrainConfig {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            epochs: 3,
            batch_size: 64,
            lr: 1e-3,
            seed: 118,
            include_pt: false,
        }
    }
}

/// Outcome of [`train_sense_head`], validated on held-out synsets.
#[derive(Debug, Clone)]
pub struct SenseHeadTrainReport {
    pub train_pairs: usize,
    pub pt_pairs: usize,
    pub val_pairs: usize,
    pub val_mean_pooled: SenseVal,
    pub val_raw_maxsim: SenseVal,
    pub val_sense_head: SenseVal,
    /// Mean training loss over the last epoch.
    pub mean_loss: f32,
    pub elapsed_secs: f64,
}

/// Two views of one synset, plus the same relational view of a sibling sense (within the same
/// train/val split) and an optional Portuguese relational view (trained in separate batches so
/// identical glosses never collide as in-batch false negatives).
struct SensePair {
    gloss: Vec<String>,
    relational: Vec<String>,
    pt_relational: Option<Vec<String>>,
    sibling: Option<Vec<String>>,
}

fn clip(text: &str) -> Vec<String> {
    let mut toks = tokenize_ordered_words(text);
    toks.truncate(MAX_VIEW_TOKENS);
    toks
}

/// Up to 4 synonyms of `synset` and the first lemma of up to 8 related synsets (antonyms excluded),
/// without the headword `exclude`. Words shared with the gloss stay in: they are the evidence that
/// separates a sense from its siblings.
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

/// Collects `(train, validation, n_portuguese)` pairs from the raw files, not from a session, whose
/// graph also carries share-alike ConceptNet edges.
///
/// Splits train vs. validation by **primary lemma hash** (so all senses of a polysemous word stay
/// on the same side of the split — zero cross-split sibling leakage), and stores PT views on
/// `pt_relational` rather than duplicating `gloss` rows.
fn collect_pairs(
    wn: &WordNetCorpus,
    own_pt: Option<&OpenWordNetPt>,
    seed: u64,
) -> (Vec<SensePair>, Vec<SensePair>, usize) {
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

    let (mut train, mut val, mut n_pt) = (Vec::new(), Vec::new(), 0);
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
        if gloss.contains('"') || gloss_tokens.len() < 3 || relational.is_empty() {
            continue;
        }
        let is_val = val_keys.contains(&key);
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
                n_pt += 1;
                Some(pt)
            } else {
                None
            }
        } else {
            None
        };
        let pair = SensePair {
            gloss: gloss_tokens,
            relational,
            pt_relational,
            sibling,
        };
        if is_val {
            if val.len() < MAX_VAL_PAIRS {
                val.push(pair);
            }
        } else {
            train.push(pair);
        }
    }
    (train, val, n_pt)
}

/// The frozen encoder plus the English and Portuguese word vectors it grounds tokens with.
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
        (tokens.slice([0..n, 1..len, 0..dim]), batch.mask.slice([0..n, 1..len]))
    }

    /// Runs full-context encoding like [`Self::tokens`], then masks out ungrounded tokens (same
    /// content-token rule as `SenseHead::encode_content_tokens`) so MaxSim training matches zoom.
    fn content_tokens(&self, views: &[&Vec<String>]) -> (Tensor<3>, Tensor<2>) {
        let items: Vec<_> = views.iter().map(|v| ((*v).clone(), None)).collect();
        let dim = self.encoder.dim();
        let lookup = |w: &str| self.words.get(w).map(Vec::as_slice);
        let batch = build_contextual_text_batch_trimmed_with_lex(&items, dim, lookup, &self.device);
        let [n, len] = batch.mask.dims();
        let seq = len.saturating_sub(1);
        let (_, _, tokens, _) = self.encoder.forward_full(&batch);

        let mut flat_mask = vec![0.0f32; n * seq];
        for (row, toks) in views.iter().enumerate() {
            let limit = toks.len().min(seq);
            let mut any = false;
            for (i, tok) in toks.iter().take(limit).enumerate() {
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
                    if tok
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
                    if !tok.trim().is_empty() {
                        flat_mask[row * seq + i] = 1.0;
                    }
                }
            }
        }
        let content_mask =
            Tensor::<2>::from_data(TensorData::new(flat_mask, [n, seq]), &self.device);
        (tokens.slice([0..n, 1..len, 0..dim]), content_mask)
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

/// `scores[i]` holds gloss `i` against every relational view, then against its own sibling.
fn summarize(scores: &[Vec<f32>], val: &[SensePair]) -> SenseVal {
    let n = val.len();
    let own_beats = |i: usize, j: usize| scores[i][i] > scores[i][j];
    let r1 = (0..n).filter(|&i| (0..n).all(|j| j == i || own_beats(i, j))).count();
    let with_sibling: Vec<usize> = (0..n).filter(|&i| val[i].sibling.is_some()).collect();
    let preferred = with_sibling.iter().filter(|&&i| own_beats(i, n)).count();
    SenseVal {
        r1: r1 as f32 / n.max(1) as f32,
        sibling_acc: preferred as f32 / with_sibling.len().max(1) as f32,
    }
}

/// Relational views of all of `val`, followed by the siblings (own view where there is none).
fn val_docs(val: &[SensePair]) -> Vec<&Vec<String>> {
    let siblings = val.iter().map(|p| p.sibling.as_ref().unwrap_or(&p.relational));
    val.iter().map(|p| &p.relational).chain(siblings).collect()
}

/// MaxSim validation; `head = None` scores the raw frozen token states.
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
        let glosses: Vec<&Vec<String>> = chunk.iter().map(|p| &p.gloss).collect();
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

/// The baseline the head must beat: one mean-pooled vector per text.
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
        .map(|(g, s)| relational.iter().chain([s]).map(|r| cosine_similarity(g, r)).collect())
        .collect();
    Ok(summarize(&scores, val))
}

/// Trains [`SENSE_HEAD_CKPT`] over the frozen `ckpt_dir/contextual_text_{dim}d.bpk` and saves it in
/// `out_dir`. `memory` only supplies the word vectors that the encoder grounds tokens with.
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
    let frozen = FrozenText { encoder, words, device: infer_dev };

    let (mut train, val, pt_pairs) = collect_pairs(wn, if cfg.include_pt { own_pt } else { None }, cfg.seed);
    if train.len() < cfg.batch_size || val.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "too few WordNet gloss pairs for train sense-head ({} train, {} val)",
            train.len(),
            val.len()
        )));
    }
    let val_mean_pooled = validate_mean_pooled(&val, &frozen)?;
    let val_raw_maxsim = validate(None, &val, &frozen)?;

    let mut head = SenseHead::new(cfg.dim, &train_dev);
    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
    let ce = CrossEntropyLossConfig::new().init(&train_dev);
    let mut mean_loss = 0.0;
    let mut val_sense_head = SenseVal::default();
    let mut pt_indices: Vec<usize> = train
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.pt_relational.as_ref().map(|_| i))
        .collect();
    let total_batches = (train.len() / cfg.batch_size) + (pt_indices.len() / cfg.batch_size);

    for epoch in 0..cfg.epochs {
        deterministic_shuffle(&mut train, cfg.seed.wrapping_add(epoch as u64 + 1));
        pt_indices = train
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.pt_relational.as_ref().map(|_| i))
            .collect();
        deterministic_shuffle(&mut pt_indices, cfg.seed.wrapping_add(epoch as u64 + 101));
        let frac = epoch as f64 / cfg.epochs as f64;
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));
        mean_loss = 0.0;
        let denom = total_batches.max(1) as f32;
        for batch in train.chunks_exact(cfg.batch_size) {
            let glosses: Vec<&Vec<String>> = batch.iter().map(|p| &p.gloss).collect();
            // Positives on the diagonal, then every sibling sense available as a hard negative.
            let docs: Vec<&Vec<String>> = batch
                .iter()
                .map(|p| &p.relational)
                .chain(batch.iter().filter_map(|p| p.sibling.as_ref()))
                .collect();
            let (q, q_mask) = frozen.content_tokens(&glosses);
            let (d, d_mask) = frozen.tokens(&docs);
            let logits = maxsim_matrix(
                head.forward(Tensor::from_inner(q)),
                Tensor::from_inner(q_mask),
                head.forward(Tensor::from_inner(d)),
                Tensor::from_inner(d_mask),
            )
            .mul_scalar(SENSE_LOGIT_SCALE);
            let labels: Vec<i32> = (0..batch.len() as i32).collect();
            let labels = Tensor::<1, Int>::from_data(TensorData::new(labels, [batch.len()]), &train_dev);
            let loss = ce.forward(logits, labels);
            mean_loss += loss.clone().into_scalar::<f32>() / denom;
            let grads = GradientsParams::from_grads(loss.backward(), &head);
            head = optim.step(lr, head, grads);
        }
        // Separate PT mini-batches so no gloss ever appears twice in the same batch.
        for idx_batch in pt_indices.chunks_exact(cfg.batch_size) {
            let glosses: Vec<&Vec<String>> = idx_batch.iter().map(|&i| &train[i].gloss).collect();
            let docs: Vec<&Vec<String>> = idx_batch
                .iter()
                .filter_map(|&i| train[i].pt_relational.as_ref())
                .collect();
            if docs.len() != idx_batch.len() {
                continue;
            }
            let (q, q_mask) = frozen.content_tokens(&glosses);
            let (d, d_mask) = frozen.tokens(&docs);
            let logits = maxsim_matrix(
                head.forward(Tensor::from_inner(q)),
                Tensor::from_inner(q_mask),
                head.forward(Tensor::from_inner(d)),
                Tensor::from_inner(d_mask),
            )
            .mul_scalar(SENSE_LOGIT_SCALE);
            let labels: Vec<i32> = (0..idx_batch.len() as i32).collect();
            let labels =
                Tensor::<1, Int>::from_data(TensorData::new(labels, [idx_batch.len()]), &train_dev);
            let loss = ce.forward(logits, labels);
            mean_loss += loss.clone().into_scalar::<f32>() / denom;
            let grads = GradientsParams::from_grads(loss.backward(), &head);
            head = optim.step(lr, head, grads);
        }
        val_sense_head = validate(Some(&head.clone().valid()), &val, &frozen)?;
        println!(
            "  epoch {}/{} | loss={mean_loss:.4} | val R@1={:.1}% sibling={:.1}%",
            epoch + 1,
            cfg.epochs,
            val_sense_head.r1 * 100.0,
            val_sense_head.sibling_acc * 100.0
        );
    }
    let head = head.valid();
    head.save_checkpoint(&out_dir.join(SENSE_HEAD_CKPT)).map_err(store)?;

    Ok(SenseHeadTrainReport {
        train_pairs: train.len(),
        pt_pairs,
        val_pairs: val.len(),
        val_mean_pooled,
        val_raw_maxsim,
        val_sense_head,
        mean_loss,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_use_clean_glosses_relations_and_sibling_senses() {
        let nouns = "\
00000001 14 n 02 bank 0 depository 0 001 @ 00000003 n 0000 | a financial institution that accepts deposits; \"he cashed a check at the bank\"
00000002 17 n 01 bank 0 001 @ 00000004 n 0000 | sloping land beside a body of water; \"they sat on the bank\"
00000003 14 n 01 institution 0 000 | an organization founded for a purpose
00000004 17 n 01 slope 0 000 | an elevated geological formation
";
        let wn = WordNetCorpus::from_data_chunks(&[(nouns, 'n')]).expect("wordnet");
        let own_pt = OpenWordNetPt::from_tab_str("00000001-n\tlemma\tbanco\n00000003-n\tlemma\tinstituição\n");
        let (train, val, _) = collect_pairs(&wn, Some(&own_pt), 1);
        let find = |word: &str| {
            train.iter().chain(&val).filter(|p| p.relational.iter().any(|w| w == word)).collect::<Vec<_>>()
        };

        let finance = find("depository");
        assert_eq!(finance.len(), 1);
        assert_eq!(finance[0].relational, ["depository", "institution"]);
        assert_eq!(finance[0].sibling.as_deref(), Some(&["slope".to_string()][..]));
        assert!(finance[0].gloss.contains(&"deposits".to_string()));
        assert!(train.iter().chain(&val).all(|p| !p.gloss.iter().any(|w| w == "cashed" || w == "sat")));
        // All senses of "bank" land on the same side of the lemma-grouped split.
        let fin_in_val = val.iter().any(|p| p.relational[0] == "depository");
        let geo_in_val = val.iter().any(|p| p.relational[0] == "slope");
        assert_eq!(fin_in_val, geo_in_val, "sibling senses must share the same split");
        // Zero duplicate glosses inside `train`; PT view lives on `pt_relational`.
        let unique_glosses: HashSet<&Vec<String>> = train.iter().map(|p| &p.gloss).collect();
        assert_eq!(unique_glosses.len(), train.len());
        if !fin_in_val {
            assert!(
                finance[0]
                    .pt_relational
                    .as_deref()
                    .is_some_and(|v| v.first().map(String::as_str) == Some("banco") && v.len() == 2),
                "expected PT relational view starting with 'banco', got {:?}",
                finance[0].pt_relational
            );
        }
    }
}
