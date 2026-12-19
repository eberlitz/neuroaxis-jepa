//! Feature extraction for WordNet definitions/POS and CIFAR-100 RGB image batches.

use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use neuroaxis_core::{PartOfSpeech, SemanticCategory, stable_hash};
use neuroaxis_ingest::WordNetSynset;

pub const VOCAB_BUCKETS: usize = 16_384;
pub const MAX_TEXT_FEATURES: usize = 32;
pub const MAX_SEQ_TOKENS: usize = 24;

const CIFAR_MEAN: [f32; 3] = [0.5071, 0.4867, 0.4408];
const CIFAR_STD: [f32; 3] = [0.2675, 0.2565, 0.2761];

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "of", "in", "on", "to", "and", "or", "with", "is", "are", "was", "were",
    "that", "which", "for", "by", "as", "from", "at", "be", "into", "one", "usually", "especially",
    "used", "having", "made", "any", "some", "such", "other", "than",
];

/// Maps [`PartOfSpeech`] to an integer embedding index (`0..12`).
pub fn pos_to_id(pos: PartOfSpeech) -> i32 {
    match pos {
        PartOfSpeech::Determiner => 1,
        PartOfSpeech::Noun => 2,
        PartOfSpeech::ProperNoun => 3,
        PartOfSpeech::Verb => 4,
        PartOfSpeech::MotionVerb => 5,
        PartOfSpeech::Adjective => 6,
        PartOfSpeech::Adverb => 7,
        PartOfSpeech::SpatialPreposition => 8,
        PartOfSpeech::Preposition => 9,
        PartOfSpeech::Pronoun => 10,
        PartOfSpeech::Conjunction => 11,
        PartOfSpeech::Unknown => 0,
    }
}

/// Maps [`SemanticCategory`] to an integer embedding index (`0..8`).
pub fn cat_to_id(cat: SemanticCategory) -> i32 {
    match cat {
        SemanticCategory::PhysicalObject => 1,
        SemanticCategory::LivingBeing => 2,
        SemanticCategory::Location => 3,
        SemanticCategory::Action => 4,
        SemanticCategory::Property => 5,
        SemanticCategory::SpatialRelation => 6,
        SemanticCategory::Abstract => 7,
        SemanticCategory::Unknown => 0,
    }
}

fn bucket_for(tag: &str) -> i32 {
    let h = stable_hash(tag.as_bytes());
    ((h as usize % (VOCAB_BUCKETS - 1)) + 1) as i32
}

fn push_feature(acc: &mut Vec<(i32, f32)>, key: &str, weight: f32) {
    if key.len() < 2 {
        return;
    }
    let b = bucket_for(key);
    if let Some(existing) = acc.iter_mut().find(|(id, _)| *id == b) {
        existing.1 += weight;
    } else {
        acc.push((b, weight));
    }
}

fn add_word_and_grams(acc: &mut Vec<(i32, f32)>, word: &str, base_weight: f32) {
    push_feature(acc, &format!("w:{word}"), base_weight);
    if word.len() >= 4 {
        let stem_len = (word.len() - 1).min(5);
        push_feature(acc, &format!("s:{}", &word[..stem_len]), base_weight * 0.55);
        let bytes = word.as_bytes();
        for win in bytes.windows(4) {
            if let Ok(gram) = std::str::from_utf8(win) {
                push_feature(acc, &format!("g:{gram}"), base_weight * 0.30);
            }
        }
    }
}

fn push_split_subtokens(out: &mut Vec<String>, piece: &str) {
    for sub in piece.split(['_', '\'']) {
        if sub.len() >= 2 {
            out.push(sub.to_string());
        }
    }
}

/// Tokenizes `text` into ordered lowercase words while expanding English `n't` contractions
/// cleanly into explicit `"not"` tokens.
pub fn tokenize_ordered_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'') {
        if raw.is_empty() {
            continue;
        }
        let low = raw.to_ascii_lowercase();
        if low.contains('\'') {
            match low.as_str() {
                "won't" => {
                    out.push("will".to_string());
                    out.push("not".to_string());
                }
                "can't" => {
                    out.push("can".to_string());
                    out.push("not".to_string());
                }
                "shan't" => {
                    out.push("shall".to_string());
                    out.push("not".to_string());
                }
                "ain't" => {
                    out.push("is".to_string());
                    out.push("not".to_string());
                }
                _ if low.ends_with("n't") => {
                    let stem = &low[..low.len().saturating_sub(3)];
                    if !stem.is_empty() {
                        push_split_subtokens(&mut out, stem);
                    }
                    out.push("not".to_string());
                }
                _ => push_split_subtokens(&mut out, &low),
            }
        } else {
            push_split_subtokens(&mut out, &low);
        }
    }
    out
}

fn is_negation_word(word: &str) -> bool {
    matches!(word, "not" | "no" | "never" | "without")
}

/// Hashes optional lemmas + definition gloss prose into fixed-width bucket IDs and L1 weights.
pub fn encode_text_features(
    lemmas: Option<&[String]>,
    gloss: &str,
) -> ([i32; MAX_TEXT_FEATURES], [f32; MAX_TEXT_FEATURES]) {
    let mut features: Vec<(i32, f32)> = Vec::with_capacity(MAX_TEXT_FEATURES * 2);

    if let Some(lemma_list) = lemmas {
        for lemma in lemma_list {
            let low = lemma.to_ascii_lowercase();
            push_feature(&mut features, &format!("l:{low}"), 2.4);
            for part in low.split('_') {
                if part.len() >= 2 && !STOPWORDS.contains(&part) {
                    add_word_and_grams(&mut features, part, 1.5);
                }
            }
        }
    }

    let gloss_tokens = tokenize_ordered_words(gloss);
    let mut bigram_eligible: Vec<&str> = Vec::with_capacity(gloss_tokens.len());
    for tok in &gloss_tokens {
        if is_negation_word(tok) || !STOPWORDS.contains(&tok.as_str()) {
            add_word_and_grams(&mut features, tok, 1.0);
            bigram_eligible.push(tok.as_str());
        }
    }
    for win in bigram_eligible.windows(2) {
        push_feature(&mut features, &format!("b:{}>{}", win[0], win[1]), 0.65);
    }

    features.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    features.truncate(MAX_TEXT_FEATURES);

    let mut ids = [0i32; MAX_TEXT_FEATURES];
    let mut weights = [0.0f32; MAX_TEXT_FEATURES];
    let sum: f32 = features.iter().map(|(_, w)| *w).sum();

    if sum > 1e-6 {
        for (i, (id, w)) in features.into_iter().enumerate() {
            ids[i] = id;
            weights[i] = w / sum;
        }
    }

    (ids, weights)
}

/// Encodes ordered token IDs and mask `[MAX_SEQ_TOKENS]` for the sequence convolution branch of
/// [`crate::model::DefinitionProjector`].
pub fn encode_ordered_seq_tokens(
    lemmas: Option<&[String]>,
    gloss: &str,
) -> ([i32; MAX_SEQ_TOKENS], [f32; MAX_SEQ_TOKENS]) {
    let mut tokens: Vec<String> = tokenize_ordered_words(gloss)
        .into_iter()
        .filter(|tok| is_negation_word(tok) || !STOPWORDS.contains(&tok.as_str()))
        .collect();
    if tokens.is_empty() {
        if let Some(first_lemma) = lemmas.and_then(|l| l.first()) {
            for part in first_lemma.to_ascii_lowercase().split('_') {
                if part.len() >= 2 {
                    tokens.push(part.to_string());
                }
            }
        }
    }
    tokens.truncate(MAX_SEQ_TOKENS);

    let mut seq_ids = [0i32; MAX_SEQ_TOKENS];
    let mut seq_mask = [0.0f32; MAX_SEQ_TOKENS];
    for (i, tok) in tokens.iter().enumerate() {
        seq_ids[i] = bucket_for(&format!("w:{tok}"));
        seq_mask[i] = 1.0;
    }
    (seq_ids, seq_mask)
}

/// Batched tensor inputs for [`crate::model::DefinitionProjector`].
pub struct TextFeatureBatch {
    pub token_ids: Tensor<2, Int>,
    pub token_weights: Tensor<2>,
    pub seq_ids: Tensor<2, Int>,
    pub seq_mask: Tensor<2>,
    pub pos_ids: Tensor<1, Int>,
    pub cat_ids: Tensor<1, Int>,
}

struct EncodedTextBuffers {
    all_ids: Vec<i32>,
    all_weights: Vec<f32>,
    all_seq_ids: Vec<i32>,
    all_seq_masks: Vec<f32>,
    pos_vec: Vec<i32>,
    cat_vec: Vec<i32>,
}

fn build_text_batch_from_encoded(
    buf: EncodedTextBuffers,
    b: usize,
    device: &Device,
) -> TextFeatureBatch {
    TextFeatureBatch {
        token_ids: Tensor::<2, Int>::from_ints(
            TensorData::new(buf.all_ids, [b, MAX_TEXT_FEATURES]),
            device,
        ),
        token_weights: Tensor::<2>::from_data(
            TensorData::new(buf.all_weights, [b, MAX_TEXT_FEATURES]),
            device,
        ),
        seq_ids: Tensor::<2, Int>::from_ints(
            TensorData::new(buf.all_seq_ids, [b, MAX_SEQ_TOKENS]),
            device,
        ),
        seq_mask: Tensor::<2>::from_data(
            TensorData::new(buf.all_seq_masks, [b, MAX_SEQ_TOKENS]),
            device,
        ),
        pos_ids: Tensor::<1, Int>::from_ints(TensorData::new(buf.pos_vec, [b]), device),
        cat_ids: Tensor::<1, Int>::from_ints(TensorData::new(buf.cat_vec, [b]), device),
    }
}

/// Builds a [`TextFeatureBatch`] from `(synset, mask_headword)` descriptors.
///
/// When `mask_headword` is `true`, lemmas are omitted and `POS`/`Category` are masked to `Unknown`
/// so the projector must rely strictly on dictionary definition prose.
pub fn build_concept_text_batch(
    items: &[(&WordNetSynset, bool)],
    device: &Device,
) -> TextFeatureBatch {
    let b = items.len();
    let mut all_ids = Vec::with_capacity(b * MAX_TEXT_FEATURES);
    let mut all_weights = Vec::with_capacity(b * MAX_TEXT_FEATURES);
    let mut all_seq_ids = Vec::with_capacity(b * MAX_SEQ_TOKENS);
    let mut all_seq_masks = Vec::with_capacity(b * MAX_SEQ_TOKENS);
    let mut pos_vec = Vec::with_capacity(b);
    let mut cat_vec = Vec::with_capacity(b);

    for &(syn, mask_headword) in items {
        let lemma_opt = (!mask_headword).then_some(syn.lemmas.as_slice());
        let (ids, weights) = encode_text_features(lemma_opt, &syn.gloss);
        let (seq_ids, seq_mask) = encode_ordered_seq_tokens(lemma_opt, &syn.gloss);
        all_ids.extend_from_slice(&ids);
        all_weights.extend_from_slice(&weights);
        all_seq_ids.extend_from_slice(&seq_ids);
        all_seq_masks.extend_from_slice(&seq_mask);
        if mask_headword {
            pos_vec.push(pos_to_id(PartOfSpeech::Unknown));
            cat_vec.push(cat_to_id(SemanticCategory::Unknown));
        } else {
            pos_vec.push(pos_to_id(syn.pos));
            cat_vec.push(cat_to_id(syn.category));
        }
    }

    build_text_batch_from_encoded(
        EncodedTextBuffers {
            all_ids,
            all_weights,
            all_seq_ids,
            all_seq_masks,
            pos_vec,
            cat_vec,
        },
        b,
        device,
    )
}

/// Builds a [`TextFeatureBatch`] directly from free-form English definition strings.
pub fn build_raw_gloss_batch(glosses: &[&str], device: &Device) -> TextFeatureBatch {
    let b = glosses.len();
    let mut all_ids = Vec::with_capacity(b * MAX_TEXT_FEATURES);
    let mut all_weights = Vec::with_capacity(b * MAX_TEXT_FEATURES);
    let mut all_seq_ids = Vec::with_capacity(b * MAX_SEQ_TOKENS);
    let mut all_seq_masks = Vec::with_capacity(b * MAX_SEQ_TOKENS);
    let pos_vec = vec![pos_to_id(PartOfSpeech::Unknown); b];
    let cat_vec = vec![cat_to_id(SemanticCategory::Unknown); b];

    for gloss in glosses {
        let (ids, weights) = encode_text_features(None, gloss);
        let (seq_ids, seq_mask) = encode_ordered_seq_tokens(None, gloss);
        all_ids.extend_from_slice(&ids);
        all_weights.extend_from_slice(&weights);
        all_seq_ids.extend_from_slice(&seq_ids);
        all_seq_masks.extend_from_slice(&seq_mask);
    }

    build_text_batch_from_encoded(
        EncodedTextBuffers {
            all_ids,
            all_weights,
            all_seq_ids,
            all_seq_masks,
            pos_vec,
            cat_vec,
        },
        b,
        device,
    )
}

/// Tiny fast deterministic splitmix64 step for mini-batch image augmentation.
#[inline]
pub fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Converts a slice of `[3072]` CHW `u8` RGB images into a normalized `[B, 3, 32, 32]` tensor.
///
/// When `rng_seed` is `Some(seed)`, applies random horizontal flip (p=0.5) and 4-pixel zero-padded
/// random crop augmentation.
pub fn build_image_batch(
    images: &[&[u8]],
    rng_seed: Option<u64>,
    device: &Device,
) -> Tensor<4> {
    let b = images.len();
    let mut out = vec![0.0f32; b * 3 * 32 * 32];
    let mut rng = rng_seed.unwrap_or(0);

    for (img_idx, &chw) in images.iter().enumerate() {
        let (flip_x, off_y, off_x) = if rng_seed.is_some() {
            let r1 = next_u64(&mut rng);
            let r2 = next_u64(&mut rng);
            let r3 = next_u64(&mut rng);
            ((r1 & 1) == 1, (r2 % 9) as isize - 4, (r3 % 9) as isize - 4)
        } else {
            (false, 0, 0)
        };

        for c in 0..3usize {
            let mean = CIFAR_MEAN[c];
            let std = CIFAR_STD[c];
            let src_ch = c * 1024;
            let dst_ch = (img_idx * 3 + c) * 1024;
            for y in 0..32isize {
                let sy = y + off_y;
                if !(0..32).contains(&sy) {
                    continue;
                }
                for x in 0..32isize {
                    let sx_raw = x + off_x;
                    if !(0..32).contains(&sx_raw) {
                        continue;
                    }
                    let sx = if flip_x { 31 - sx_raw } else { sx_raw };
                    let byte = chw
                        .get(src_ch + (sy as usize) * 32 + (sx as usize))
                        .copied()
                        .unwrap_or(0);
                    let val = (f32::from(byte) / 255.0 - mean) / std;
                    out[dst_ch + (y as usize) * 32 + (x as usize)] = val;
                }
            }
        }
    }

    Tensor::<4>::from_data(TensorData::new(out, [b, 3, 32, 32]), device)
}
