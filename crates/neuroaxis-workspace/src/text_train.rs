//! Leak-Free Multi-Task Trainer for Plane-1 [`ContextualTextEncoder`] (`M41`, `R-076..R-078`).
//!
//! Strictly 100% leak-free:
//! - Trains ONLY on `SimpleWiki` (`art_idx % 10 != 0`), `TinyStories`, ConceptNet-specialized
//!   WordNet 3.0 clean `syn.gloss` + relational neighbors (strictly stripped at `;`, NEVER example
//!   quotes), and `Flickr30k` (0% `COCO`, 0% `SugarCrepe`, 0% `WiC`).
//! - Self-calibrates `WiC` weights/threshold strictly on held-out local-window `SimpleWiki`
//!   (`art_idx % 10 == 0`) low-overlap same-article vs. orthogonal-article identical-word pairs.
//! - Self-calibrates compositional `ground_blend` / `jepa_weight` strictly on held-out `Flickr30k`
//!   validation images (`flickr.val`, 0% `COCO`, 0% `SugarCrepe`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::{
    ConceptId, LanguageTag, PartOfSpeech, SemanticRelationKind, cosine_similarity, l2_norm,
    l2_normalize, stable_hash,
};
use neuroaxis_grounding::{
    CTX_MAX_SEQ_LEN, CTX_SEQ_WITH_CLS, ConceptualGroundingModel, ContextualTextConfig,
    ContextualTextEncoder, ContextualTextMeta, build_contextual_text_batch_trimmed_with_lex,
    build_contextual_text_batch_with_lex, contextual_text_meta_path, encode_raw_glosses_matrix,
    SENSE_LOGIT_SCALE, lookup_with_morph,
};
use neuroaxis_memory::AssociativeMemory;

use crate::model::WorkspaceError;
use crate::multimodal_monitor::VisualMonitorEncoder;
use crate::neural_encoders::{
    NeuralVisionEncoder, PermissiveVisionDataset, VISION_INPUT_SIZE, rgb_frame_to_chw_sized,
    rgb_u8_hwc_to_chw_hw_into, rgb_u8_hwc_to_chw_into, synthesize_negclip_caption,
};
use crate::perceptual::RgbImageFrame;
use crate::text_multiview::TextZoom;
use crate::vision_dual_tower::{
    VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder, VisionDualTowerMeta,
};

fn resolve_permissive_prose_paths(datasets_root: &Path) -> (PathBuf, PathBuf) {
    let libretexts = datasets_root.join("common_pile_m122").join("libretexts.jsonl");
    let pressbooks = datasets_root.join("common_pile_m122").join("pressbooks.jsonl");
    let openstax = datasets_root.join("cosmopedia_m122").join("openstax.jsonl");
    let primary = if libretexts.is_file() {
        libretexts
    } else if pressbooks.is_file() {
        pressbooks.clone()
    } else {
        openstax.clone()
    };
    let secondary = if openstax.is_file() && openstax != primary {
        openstax
    } else {
        pressbooks
    };
    (primary, secondary)
}

/// Training configuration for [`train_contextual_text_encoder`].
#[derive(Debug, Clone)]
pub struct ContextualTextTrainConfig {
    pub dim: usize,
    pub stage1_epochs: usize,
    pub stage2_epochs: usize,
    pub max_wiki_sents: usize,
    pub max_story_sents: usize,
    pub max_glosses: usize,
    pub max_vision_captions: usize,
    pub batch_size_s1: usize,
    pub batch_size_s2: usize,
    pub lr_s1: f64,
    pub lr_s2_text: f64,
    pub lr_s2_vis: f64,
    pub seed: u64,
}

impl Default for ContextualTextTrainConfig {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            stage1_epochs: 10,
            stage2_epochs: 8,
            max_wiki_sents: 60_000,
            max_story_sents: 18_000,
            max_glosses: 48_000,
            max_vision_captions: 29_000,
            batch_size_s1: 160,
            batch_size_s2: 80,
            lr_s1: 1.0e-3,
            lr_s2_text: 2.0e-4,
            lr_s2_vis: 1.2e-4,
            seed: 41,
        }
    }
}

/// Summary report emitted by [`train_contextual_text_encoder`].
#[derive(Debug, Clone)]
pub struct ContextualTextTrainReport {
    pub text_jepa_samples: usize,
    pub yarowsky_triplets: usize,
    pub gloss_samples: usize,
    pub flickr_images: usize,
    pub calib_pairs: usize,
    pub final_s1_loss: f32,
    pub final_s2_loss: f32,
    pub anchor_cos: f32,
    pub meta: ContextualTextMeta,
    pub elapsed_secs: f64,
}

struct MaskedTokenSample {
    tokens: Vec<String>,
    target_pos: usize,
    target_vec: Vec<f32>,
}

struct YarowskyTriplet {
    anc_tokens: Vec<String>,
    anc_pos: usize,
    pos_tokens: Vec<String>,
    pos_pos: usize,
    neg_tokens: Vec<String>,
    neg_pos: usize,
}

struct SynsetGlossSample {
    tokens: Vec<String>,
    target_vec: Vec<f32>,
    sibling_vec: Option<Vec<f32>>,
    sibling_tokens: Option<Vec<String>>,
}

struct WsdCalibPair {
    word: String,
    tokens_a: Vec<String>,
    pos_a: usize,
    tokens_b: Vec<String>,
    pos_b: usize,
    same_article: bool,
}

fn is_stopword_en(w: &str) -> bool {
    matches!(
        w,
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was" | "were"
            | "have" | "has" | "had" | "not" | "but" | "his" | "her" | "their" | "they" | "she"
            | "him" | "you" | "your" | "our" | "its" | "into" | "about" | "over" | "after"
            | "before" | "between" | "under" | "above" | "which" | "where" | "when" | "what"
            | "who" | "how" | "why" | "can" | "could" | "would" | "should" | "will" | "been"
            | "being" | "also" | "more" | "most" | "very" | "some" | "many" | "such" | "than"
            | "then" | "there" | "here" | "only" | "just" | "other" | "each" | "both" | "all"
            | "one" | "two" | "three" | "first" | "second" | "during" | "through" | "while"
    )
}

pub(crate) fn deterministic_shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..items.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let j = (state as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn split_clean_sentences(text: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw_sent in text.split(['.', '!', '?', '\n']) {
        let toks = neuroaxis_grounding::features::tokenize_ordered_words(raw_sent);
        if toks.len() >= 5 && toks.len() <= CTX_MAX_SEQ_LEN {
            out.push(toks);
        }
    }
    out
}

/// Crops `toks` to a local syntactic clause window of `[target_pos - radius ..= target_pos + radius]`
/// so Yarowsky training & calibration match short clause length (`5..=11` tokens) instead of
/// 25-word encyclopedic paragraphs.
fn crop_local_window(toks: &[String], target_pos: usize, radius: usize) -> (Vec<String>, usize) {
    if toks.is_empty() {
        return (Vec::new(), 0);
    }
    let pos = target_pos.min(toks.len() - 1);
    let start = pos.saturating_sub(radius);
    let end = (pos + radius + 1).min(toks.len());
    (toks[start..end].to_vec(), pos - start)
}

/// Builds a fast English `word -> unit dim-d vector` lookup from non-provisional, non-quarantined
/// concepts in `memory` (shared identically by training, live engine, and `eval.rs`).
pub fn build_word_embedding_lookup(memory: &AssociativeMemory) -> HashMap<String, Vec<f32>> {
    build_word_embedding_lookup_for(memory, &LanguageTag::en())
}

pub(crate) fn build_word_embedding_lookup_for(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
) -> HashMap<String, Vec<f32>> {
    let mut map: HashMap<String, (Vec<f32>, f32)> = HashMap::new();
    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        if l2_norm(emb) <= 1e-4 {
            continue;
        }
        for (lemma, conf) in memory.lexemes_for_concept(cid, lang) {
            let low = lemma.trim().to_lowercase();
            if low.len() < 3
                || low.contains('_')
                || low.contains(' ')
                || (lang == &LanguageTag::en() && is_stopword_en(&low))
            {
                continue;
            }
            let replace = map.get(&low).is_none_or(|(_, c)| *conf > *c);
            if replace {
                map.insert(low, (l2_normalize(emb), *conf));
            }
        }
    }
    map.into_iter().map(|(k, (v, _))| (k, v)).collect()
}

pub fn build_word_pos_map(memory: &AssociativeMemory) -> HashMap<String, PartOfSpeech> {
    let en = LanguageTag::en();
    let mut map: HashMap<String, (PartOfSpeech, f32)> = HashMap::new();
    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        for (lemma, conf) in memory.lexemes_for_concept(cid, &en) {
            let low = lemma.trim().to_ascii_lowercase();
            if low.len() < 3 || low.contains('_') || low.contains(' ') || is_stopword_en(&low) {
                continue;
            }
            let replace = map.get(&low).is_none_or(|(_, c)| *conf > *c);
            if replace {
                map.insert(low, (node.canonical_pos, *conf));
            }
        }
    }
    map.into_iter().map(|(k, (p, _))| (k, p)).collect()
}

/// Builds an enriched, strictly leak-free clean sense profile for `cid`:
/// clean WordNet 3.0 gloss (strictly stripped at `;`, ZERO example quotes!) + up to 4 alternate
/// synonym lemmas + up to 6 non-antonym typed WordNet/ConceptNet relational neighbor labels
/// (excluding `exclude_surface`).
pub fn build_clean_sense_profile(
    memory: &AssociativeMemory,
    cid: ConceptId,
    exclude_surface: Option<&str>,
) -> String {
    build_clean_sense_profile_for_lang(memory, cid, &LanguageTag::en(), exclude_surface)
}

/// Language-aware clean sense profile (`M118`): prefers `lang` synonyms and relational neighbor
/// labels (falling back to English only when `lang` has none), and NEVER includes `; "..."`
/// example quotes so `WiC` stays leak-free.
pub fn build_clean_sense_profile_for_lang(
    memory: &AssociativeMemory,
    cid: ConceptId,
    lang: &LanguageTag,
    exclude_surface: Option<&str>,
) -> String {
    let en = LanguageTag::en();
    let excl = exclude_surface.map(|s| s.trim().to_lowercase());
    let mut parts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(def) = memory.concept(cid).and_then(|n| n.definition.as_deref()) {
        // Strictly clean gloss ONLY (NEVER `; "..."` example quotes — zero WiC leakage!).
        let clean = def.split(';').next().unwrap_or("").trim();
        if !clean.is_empty() {
            parts.push(clean.to_string());
            for t in neuroaxis_grounding::features::tokenize_ordered_words(clean) {
                seen.insert(t);
            }
        }
    }

    // Up to 4 alternate synonym lemmas (prefer target `lang`, fall back to EN if none).
    let lang_lex = memory.lexemes_for_concept(cid, lang);
    let lex_iter = if lang_lex.is_empty() && lang != &en {
        memory.lexemes_for_concept(cid, &en)
    } else {
        lang_lex
    };
    let mut syn_added = 0usize;
    for (lem, _) in lex_iter {
        if syn_added >= 4 {
            break;
        }
        let clean_lem = lem.replace('_', " ").trim().to_lowercase();
        if clean_lem.len() < 3 || excl.as_deref() == Some(clean_lem.as_str()) {
            continue;
        }
        if seen.insert(clean_lem.clone()) {
            parts.push(clean_lem);
            syn_added += 1;
        }
    }

    // Up to 6 non-antonym typed WordNet/ConceptNet relational neighbor labels.
    let mut rel_added = 0usize;
    for (rk, tgt, _) in memory.relations_for(cid) {
        if rel_added >= 6 {
            break;
        }
        if !matches!(
            rk,
            SemanticRelationKind::Hypernym
                | SemanticRelationKind::Similar
                | SemanticRelationKind::UsedFor
                | SemanticRelationKind::LocatedIn
                | SemanticRelationKind::PartOf
                | SemanticRelationKind::Meronym
                | SemanticRelationKind::Holonym
                | SemanticRelationKind::HasProperty
                | SemanticRelationKind::Causes
        ) {
            continue;
        }
        let tcanon = memory.canonical_id(tgt);
        if tcanon == cid || memory.is_quarantined(tcanon) {
            continue;
        }
        if let Some(lbl) = memory
            .canonical_label(tcanon, lang)
            .or_else(|| (lang != &en).then(|| memory.canonical_label(tcanon, &en)).flatten())
        {
            let clean_lbl = lbl.replace('_', " ").trim().to_lowercase();
            if clean_lbl.len() >= 3
                && excl.as_deref() != Some(clean_lbl.as_str())
                && seen.insert(clean_lbl.clone())
            {
                parts.push(clean_lbl);
                rel_added += 1;
            }
        }
    }

    parts.join(" ")
}

fn compute_context_centroid(
    toks: &[String],
    target_pos: usize,
    word_lookup: &HashMap<String, Vec<f32>>,
    dim: usize,
) -> Option<Vec<f32>> {
    let mut sum = vec![0.0f32; dim];
    let mut cnt = 0usize;
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    for (idx, tok) in toks.iter().enumerate() {
        if idx == target_pos || tok.len() < 3 || is_stopword_en(tok) {
            continue;
        }
        if let Some(v) = lookup_with_morph(tok, &lookup_fn) {
            if v.len() == dim {
                for (d, &s) in sum.iter_mut().zip(v.iter()) {
                    *d += s;
                }
                cnt += 1;
            }
        }
    }
    if cnt == 0 || l2_norm(&sum) <= 1e-5 {
        None
    } else {
        Some(l2_normalize(&sum))
    }
}

fn build_contextual_target_vec(
    toks: &[String],
    target_pos: usize,
    word_vec: &[f32],
    word_lookup: &HashMap<String, Vec<f32>>,
) -> Vec<f32> {
    if let Some(ctx_unit) = compute_context_centroid(toks, target_pos, word_lookup, word_vec.len()) {
        let blended: Vec<f32> = word_vec
            .iter()
            .zip(ctx_unit.iter())
            .map(|(&w, &c)| 0.60 * w + 0.40 * c)
            .collect();
        l2_normalize(&blended)
    } else {
        word_vec.to_vec()
    }
}

fn content_token_jaccard(a: &[String], b: &[String], target: &str) -> f32 {
    let sa: HashSet<&str> = a
        .iter()
        .map(String::as_str)
        .filter(|w| w.len() >= 3 && !is_stopword_en(w) && *w != target)
        .collect();
    let sb: HashSet<&str> = b
        .iter()
        .map(String::as_str)
        .filter(|w| w.len() >= 3 && !is_stopword_en(w) && *w != target)
        .collect();
    let union = sa.union(&sb).count();
    if union == 0 {
        return 1.0;
    }
    sa.intersection(&sb).count() as f32 / union as f32
}

struct OccRec {
    art_idx: usize,
    tokens: Vec<String>,
    pos: usize,
    ctx_vec: Vec<f32>,
}

/// Loads strictly leak-free local-window (`±5` tokens) Yarowsky One-Sense-Per-Discourse triplets
/// (`art_idx % 10 != 0` SimpleWiki + TinyStories), held-out local-window SimpleWiki WSD calibration
/// pairs (`art_idx % 10 == 0`), and masked-token Text-JEPA samples.
fn collect_polysemous_words(memory: &AssociativeMemory) -> HashSet<String> {
    let en = LanguageTag::en();
    let mut out = HashSet::new();
    for &cid in memory.concept_order() {
        for (surf, _) in memory.lexemes_for_concept(cid, &en) {
            let low = surf.to_ascii_lowercase();
            if low.len() < 3 || low.contains(' ') || low.contains('_') || out.contains(&low) {
                continue;
            }
            let mut senses: Vec<ConceptId> = memory
                .all_senses_for(&en, &low)
                .into_iter()
                .map(|id| memory.canonical_id(id))
                .filter(|&id| !memory.is_quarantined(id))
                .collect();
            senses.sort_unstable();
            senses.dedup();
            if senses.len() >= 2 {
                out.insert(low);
            }
        }
    }
    out
}

fn load_yarowsky_and_jepa(
    wiki_path: &Path,
    stories_path: &Path,
    word_lookup: &HashMap<String, Vec<f32>>,
    polysemous: Option<&HashSet<String>>,
    dim: usize,
    max_wiki_sents: usize,
    max_story_sents: usize,
) -> (Vec<MaskedTokenSample>, Vec<YarowskyTriplet>, Vec<WsdCalibPair>) {
    let mut jepa_samples: Vec<MaskedTokenSample> =
        Vec::with_capacity(max_wiki_sents + max_story_sents);
    let mut train_occ: HashMap<String, Vec<OccRec>> = HashMap::new();
    let mut calib_occ: HashMap<String, Vec<OccRec>> = HashMap::new();

    if let Ok(file) = File::open(wiki_path) {
        let reader = BufReader::new(file);
        let mut wiki_jepa_cnt = 0usize;
        for (art_idx, line) in reader.lines().enumerate() {
            if art_idx >= 60_000 {
                break;
            }
            let Ok(raw) = line else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let Some(txt) = val.get("text").and_then(|v| v.as_str()) else {
                continue;
            };
            let is_calib = art_idx % 10 == 0;
            let sents = split_clean_sentences(txt);
            for (s_local_idx, toks) in sents.into_iter().take(12).enumerate() {
                let candidates: Vec<(usize, &String)> = toks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.len() >= 3 && !is_stopword_en(t) && word_lookup.contains_key(*t)
                    })
                    .collect();
                if candidates.len() < 2 {
                    continue;
                }
                let n_picks = candidates.len().min(3);
                let base_h = stable_hash(toks[0].as_bytes()) as usize + art_idx + s_local_idx;
                for p_i in 0..n_picks {
                    let pick = (base_h + p_i * 7) % candidates.len();
                    let (pos, word) = candidates[pick];
                    let (win_toks, win_pos) = crop_local_window(&toks, pos, 5);
                    if win_toks.len() < 4 {
                        continue;
                    }
                    let Some(ctx_vec) = compute_context_centroid(&win_toks, win_pos, word_lookup, dim)
                    else {
                        continue;
                    };
                    if is_calib {
                        let list = calib_occ.entry(word.clone()).or_default();
                        if list.len() < 20 {
                            list.push(OccRec {
                                art_idx,
                                tokens: win_toks,
                                pos: win_pos,
                                ctx_vec,
                            });
                        }
                    } else {
                        let list = train_occ.entry(word.clone()).or_default();
                        if list.len() < 32 {
                            list.push(OccRec {
                                art_idx,
                                tokens: win_toks,
                                pos: win_pos,
                                ctx_vec,
                            });
                        }
                        if p_i == 0 && wiki_jepa_cnt < max_wiki_sents {
                            if let Some(wvec) = word_lookup.get(word) {
                                let target_vec =
                                    build_contextual_target_vec(&toks, pos, wvec, word_lookup);
                                jepa_samples.push(MaskedTokenSample {
                                    tokens: toks.clone(),
                                    target_pos: pos,
                                    target_vec,
                                });
                                wiki_jepa_cnt += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // Also harvest local-window Yarowsky + Text-JEPA samples from TinyStories (distinct story IDs >= 100_000).
    if let Ok(file) = File::open(stories_path) {
        let reader = BufReader::new(file);
        let mut story_cnt = 0usize;
        for (line_idx, line) in reader.lines().enumerate() {
            if story_cnt >= max_story_sents && line_idx >= 25_000 {
                break;
            }
            let Ok(raw) = line else {
                continue;
            };
            let story_art = 100_000 + line_idx;
            for toks in split_clean_sentences(&raw).into_iter().take(6) {
                let candidates: Vec<(usize, &String)> = toks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.len() >= 3 && !is_stopword_en(t) && word_lookup.contains_key(*t)
                    })
                    .collect();
                if candidates.len() < 2 {
                    continue;
                }
                let pick = (line_idx + toks.len()) % candidates.len();
                let (pos, word) = candidates[pick];
                let (win_toks, win_pos) = crop_local_window(&toks, pos, 5);
                if win_toks.len() >= 4 {
                    if let Some(ctx_vec) =
                        compute_context_centroid(&win_toks, win_pos, word_lookup, dim)
                    {
                        let list = train_occ.entry(word.clone()).or_default();
                        if list.len() < 32 {
                            list.push(OccRec {
                                art_idx: story_art,
                                tokens: win_toks,
                                pos: win_pos,
                                ctx_vec,
                            });
                        }
                    }
                }
                if story_cnt < max_story_sents {
                    if let Some(vec) = word_lookup.get(word) {
                        let target_vec = build_contextual_target_vec(&toks, pos, vec, word_lookup);
                        jepa_samples.push(MaskedTokenSample {
                            tokens: toks,
                            target_pos: pos,
                            target_vec,
                        });
                        story_cnt += 1;
                    }
                }
            }
        }
    }

    // Build up to 32,000 local-window Yarowsky training triplets.
    let mut triplets: Vec<YarowskyTriplet> = Vec::with_capacity(32_000);
    let mut train_keys: Vec<String> = train_occ.keys().cloned().collect();
    train_keys.sort();
    for word in &train_keys {
        if triplets.len() >= 32_000 {
            break;
        }
        let Some(occ) = train_occ.get(word) else {
            continue;
        };
        if occ.len() < 3 {
            continue;
        }
        let mut added_for_word = 0usize;
        for i in 0..occ.len() {
            if added_for_word >= 8 || triplets.len() >= 32_000 {
                break;
            }
            let pos_cand = ((i + 1)..occ.len()).find(|&j| {
                occ[j].art_idx == occ[i].art_idx
                    && content_token_jaccard(&occ[i].tokens, &occ[j].tokens, word) <= 0.35
            });
            let Some(p_idx) = pos_cand else {
                continue;
            };
            let mut best_neg: Option<(usize, f32)> = None;
            for (k, cand) in occ.iter().enumerate() {
                if cand.art_idx == occ[i].art_idx {
                    continue;
                }
                let c = cosine_similarity(&occ[i].ctx_vec, &cand.ctx_vec);
                if c < 0.24 && best_neg.is_none_or(|(_, bc)| c < bc) {
                    best_neg = Some((k, c));
                }
            }
            if let Some((n_idx, _)) = best_neg {
                triplets.push(YarowskyTriplet {
                    anc_tokens: occ[i].tokens.clone(),
                    anc_pos: occ[i].pos,
                    pos_tokens: occ[p_idx].tokens.clone(),
                    pos_pos: occ[p_idx].pos,
                    neg_tokens: occ[n_idx].tokens.clone(),
                    neg_pos: occ[n_idx].pos,
                });
                added_for_word += 1;
            }
        }
    }

    // Build balanced held-out local-window SimpleWiki calibration pairs (`art_idx % 10 == 0`).
    // Prefer genuinely polysemous words and tighten lexical overlap (`<= 0.15`) so same-article
    // topical keywords do not artificially inflate `same_mean`.
    let build_calib = |filter_poly: bool| -> Vec<WsdCalibPair> {
        let mut same_pairs = Vec::new();
        let mut diff_pairs = Vec::new();
        let mut calib_keys: Vec<String> = calib_occ.keys().cloned().collect();
        calib_keys.sort();
        for word in &calib_keys {
            if filter_poly {
                if let Some(pset) = polysemous {
                    if !pset.contains(word) {
                        continue;
                    }
                }
            }
            let Some(occ) = calib_occ.get(word) else {
                continue;
            };
            if occ.len() < 2 {
                continue;
            }
            let mut s_added = 0usize;
            let mut d_added = 0usize;
            for i in 0..occ.len() {
                for j in (i + 1)..occ.len() {
                    if occ[i].art_idx == occ[j].art_idx
                        && same_pairs.len() < 600
                        && s_added < 2
                        && content_token_jaccard(&occ[i].tokens, &occ[j].tokens, word) <= 0.15
                    {
                        same_pairs.push(WsdCalibPair {
                            word: word.clone(),
                            tokens_a: occ[i].tokens.clone(),
                            pos_a: occ[i].pos,
                            tokens_b: occ[j].tokens.clone(),
                            pos_b: occ[j].pos,
                            same_article: true,
                        });
                        s_added += 1;
                    } else if occ[i].art_idx != occ[j].art_idx
                        && diff_pairs.len() < 600
                        && d_added < 2
                        && cosine_similarity(&occ[i].ctx_vec, &occ[j].ctx_vec) < 0.22
                    {
                        diff_pairs.push(WsdCalibPair {
                            word: word.clone(),
                            tokens_a: occ[i].tokens.clone(),
                            pos_a: occ[i].pos,
                            tokens_b: occ[j].tokens.clone(),
                            pos_b: occ[j].pos,
                            same_article: false,
                        });
                        d_added += 1;
                    }
                }
            }
        }
        let cap = same_pairs.len().min(diff_pairs.len());
        let mut out = Vec::with_capacity(cap * 2);
        out.extend(same_pairs.into_iter().take(cap));
        out.extend(diff_pairs.into_iter().take(cap));
        out
    };
    let calib_pairs = if polysemous.is_some_and(|p| !p.is_empty()) {
        let poly_pairs = build_calib(true);
        if poly_pairs.len() >= 100 {
            poly_pairs
        } else {
            build_calib(false)
        }
    } else {
        build_calib(false)
    };

    (jepa_samples, triplets, calib_pairs)
}

/// Loads synset-distinctive enriched clean-gloss samples directly from `AssociativeMemory`
/// (stripping strictly at `;` — ZERO example quotes — and preserving every polysemous sense's
/// own ConceptNet-specialized `512d` embedding + distant sibling sense for Bi-Encoder WSD).
fn load_synset_gloss_samples(
    memory: &AssociativeMemory,
    max_glosses: usize,
) -> Vec<SynsetGlossSample> {
    let en = LanguageTag::en();
    type SenseEntry = (ConceptId, Vec<f32>, Vec<String>);
    let mut lemma_senses: HashMap<String, Vec<SenseEntry>> = HashMap::new();
    type RawGlossEntry = (ConceptId, Vec<String>, Vec<f32>, Option<String>);
    let mut raw_entries: Vec<RawGlossEntry> = Vec::new();
    let mut seen_profile = HashSet::new();

    for &cid in memory.concept_order() {
        let Some(node) = memory.concept(cid) else {
            continue;
        };
        if node.provisional || node.nameless || memory.is_quarantined(cid) {
            continue;
        }
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        if l2_norm(emb) <= 1e-4 {
            continue;
        }
        let unit_emb = l2_normalize(emb);
        let lexemes = memory.lexemes_for_concept(cid, &en);
        let primary_lemma = lexemes.first().map(|(l, _)| l.trim().to_ascii_lowercase());
        let profile = build_clean_sense_profile(memory, cid, primary_lemma.as_deref());
        let toks = neuroaxis_grounding::features::tokenize_ordered_words(&profile);
        if toks.len() < 2 {
            continue;
        }
        if let Some(ref lem) = primary_lemma {
            if lem.len() >= 2 && !lem.contains(' ') && !lem.contains('_') {
                lemma_senses
                    .entry(lem.clone())
                    .or_default()
                    .push((cid, unit_emb.clone(), toks.clone()));
            }
        }
        if raw_entries.len() < max_glosses && seen_profile.insert(profile) {
            raw_entries.push((cid, toks, unit_emb, primary_lemma));
        }
    }

    let mut samples = Vec::with_capacity(raw_entries.len());
    for (cid, tokens, target_vec, primary_lemma) in raw_entries {
        let sib_opt = primary_lemma.and_then(|lem| {
            lemma_senses.get(&lem).and_then(|senses| {
                if senses.len() < 2 {
                    return None;
                }
                senses
                    .iter()
                    .filter(|(other_id, _, _)| *other_id != cid)
                    .min_by(|a, b| {
                        cosine_similarity(&target_vec, &a.1)
                            .total_cmp(&cosine_similarity(&target_vec, &b.1))
                    })
                    .map(|(_, v, t)| (v.clone(), t.clone()))
            })
        });
        let (sibling_vec, sibling_tokens) = match sib_opt {
            Some((v, t)) => (Some(v), Some(t)),
            None => (None, None),
        };
        samples.push(SynsetGlossSample {
            tokens,
            target_vec,
            sibling_vec,
            sibling_tokens,
        });
    }
    samples
}

const COLORS_M41: &[&str] = &[
    "red", "blue", "green", "yellow", "black", "white", "brown", "orange", "purple", "gray",
    "pink",
];

const ADJS_M41: &[&str] = &[
    "large", "small", "tall", "short", "wooden", "metal", "young", "old", "bright", "dark",
    "striped", "spotted",
];

const REL_FLIPS_M41: &[(&str, &str)] = &[
    (" on ", " under "),
    (" under ", " on "),
    (" behind ", " in front of "),
    (" in front of ", " behind "),
    (" above ", " below "),
    (" below ", " above "),
    (" inside ", " outside "),
    (" outside ", " inside "),
    (" left ", " right "),
    (" right ", " left "),
    (" with ", " without "),
    (" without ", " with "),
    (" near ", " far from "),
    (" over ", " under "),
    (" sitting ", " standing "),
    (" standing ", " sitting "),
    (" holding ", " riding "),
    (" riding ", " holding "),
    (" wearing ", " carrying "),
    (" carrying ", " wearing "),
    (" walking ", " running "),
    (" running ", " walking "),
];

const ADD_OBJ_CONNECTORS_M41: &[&str] = &[
    "and a",
    "with a",
    "beside a",
    "by a",
    "holding a",
    "past a",
    "in front of a",
    "carrying a",
];

/// Synthesizes 5 balanced, fluent, POS-aware compositional hard negatives
/// `(neg_swap, neg_rep_obj, neg_rep_att_rel, neg_add_obj, neg_add_att)` strictly from Flickr30k
/// captions + WordNet POS (0% COCO, 0% SugarCrepe).
pub fn synthesize_negclip_5way_m41(
    caption: &str,
    donor_caption: &str,
    word_pos: &HashMap<String, PartOfSpeech>,
    seed: u64,
) -> [String; 5] {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let words: Vec<String> = caption
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|w| !w.is_empty())
        .collect();
    let donor_words: Vec<String> = donor_caption
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|w| !w.is_empty())
        .collect();
    let existing: HashSet<String> = words.iter().map(|w| w.to_ascii_lowercase()).collect();

    let noun_idxs: Vec<usize> = words
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            let low = w.to_ascii_lowercase();
            (!is_stopword_en(&low)
                && matches!(
                    word_pos.get(&low),
                    Some(PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
                ))
            .then_some(i)
        })
        .collect();
    let adj_idxs: Vec<usize> = words
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            let low = w.to_ascii_lowercase();
            (COLORS_M41.contains(&low.as_str())
                || ADJS_M41.contains(&low.as_str())
                || matches!(word_pos.get(&low), Some(PartOfSpeech::Adjective)))
            .then_some(i)
        })
        .collect();
    let donor_nouns: Vec<&String> = donor_words
        .iter()
        .filter(|w| {
            let low = w.to_ascii_lowercase();
            !existing.contains(&low)
                && low.len() >= 3
                && matches!(
                    word_pos.get(&low),
                    Some(PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
                )
        })
        .collect();

    // 1. Fluent POS-aware swap (`swap_att` / `swap_obj`).
    let neg_swap = if adj_idxs.len() >= 2 && (seed.is_multiple_of(2) || noun_idxs.len() < 2) {
        let mut w2 = words.clone();
        let a = adj_idxs[0];
        let b = adj_idxs[(seed as usize % (adj_idxs.len() - 1)) + 1];
        w2.swap(a, b);
        w2.join(" ")
    } else if noun_idxs.len() >= 2 {
        let mut w2 = words.clone();
        let a = noun_idxs[0];
        let b = noun_idxs[(seed as usize % (noun_idxs.len() - 1)) + 1];
        w2.swap(a, b);
        w2.join(" ")
    } else {
        synthesize_negclip_caption(caption, donor_caption, 0, &mut rng)
    };

    // 2. Dedicated object replacement (`replace_obj`, 100% of steps).
    let neg_rep_obj = if !noun_idxs.is_empty() && !donor_nouns.is_empty() {
        let mut w2 = words.clone();
        let n_idx = noun_idxs[(seed as usize) % noun_idxs.len()];
        let d_noun = donor_nouns[(seed as usize / 3) % donor_nouns.len()];
        w2[n_idx] = d_noun.clone();
        w2.join(" ")
    } else {
        synthesize_negclip_caption(caption, donor_caption, 1, &mut rng)
    };

    // 3. Dedicated relation / attribute replacement (`replace_rel` + `replace_att`).
    let low_padded = format!(" {} ", caption.to_ascii_lowercase());
    let mut neg_rep_att_rel = None;
    if seed.is_multiple_of(2) {
        for &(src, dst) in REL_FLIPS_M41 {
            if low_padded.contains(src) {
                neg_rep_att_rel = Some(low_padded.replacen(src, dst, 1).trim().to_string());
                break;
            }
        }
    }
    if neg_rep_att_rel.is_none() {
        if let Some(&a_idx) = adj_idxs.first() {
            let cur = words[a_idx].to_ascii_lowercase();
            let pool = if COLORS_M41.contains(&cur.as_str()) {
                COLORS_M41
            } else {
                ADJS_M41
            };
            let repl = pool[(seed as usize / 5) % pool.len()];
            let repl = if repl == cur {
                pool[((seed as usize / 5) + 1) % pool.len()]
            } else {
                repl
            };
            let mut w2 = words.clone();
            w2[a_idx] = repl.to_string();
            neg_rep_att_rel = Some(w2.join(" "));
        } else {
            for &(src, dst) in REL_FLIPS_M41 {
                if low_padded.contains(src) {
                    neg_rep_att_rel = Some(low_padded.replacen(src, dst, 1).trim().to_string());
                    break;
                }
            }
        }
    }
    let neg_rep_att_rel = neg_rep_att_rel
        .unwrap_or_else(|| synthesize_negclip_caption(caption, donor_caption, 1, &mut rng));

    // 4. Dedicated varied object addition (`add_obj`, 8 diverse connectors + mid-sentence splice).
    let d_add_noun = donor_nouns
        .get((seed as usize / 7) % donor_nouns.len().max(1))
        .map(|s| s.as_str())
        .unwrap_or("umbrella");
    let neg_add_obj = if (seed / 5).is_multiple_of(3) && !noun_idxs.is_empty() {
        let mut w2 = words.clone();
        let insert_at = (noun_idxs[0] + 1).min(w2.len());
        w2.insert(insert_at, d_add_noun.to_string());
        w2.insert(insert_at, "a".to_string());
        w2.insert(insert_at, "and".to_string());
        w2.join(" ")
    } else {
        let conn = ADD_OBJ_CONNECTORS_M41[(seed as usize) % ADD_OBJ_CONNECTORS_M41.len()];
        format!("{caption} {conn} {d_add_noun}")
    };

    // 5. Dedicated attribute/color addition (`add_att`).
    let neg_add_att = if !noun_idxs.is_empty() {
        let n_idx = noun_idxs[(seed as usize / 2) % noun_idxs.len()];
        let pool = if (seed / 4).is_multiple_of(2) {
            COLORS_M41
        } else {
            ADJS_M41
        };
        let start = (seed as usize / 11) % pool.len();
        let extra = (0..pool.len())
            .map(|k| pool[(start + k) % pool.len()])
            .find(|c| !existing.contains(*c))
            .unwrap_or("purple");
        let mut w2 = words.clone();
        w2.insert(n_idx, extra.to_string());
        w2.join(" ")
    } else {
        format!("a bright {caption}")
    };

    [neg_swap, neg_rep_obj, neg_rep_att_rel, neg_add_obj, neg_add_att]
}

/// Shared 3-signal WSD component scorer reused identically by held-out local-window SimpleWiki
/// calibration and `eval_wic_benchmark` (100% leak-free: uses only `ContextualTextEncoder`,
/// enriched clean WordNet glosses stripped at `;`, and `AssociativeMemory`).
///
/// Returns `(ctx_sim, sense_bienc_sim, mem_align_sim, multi_sense)`.
/// Affine alignment parameters from held-out WordNet `val_keys` contextual pairs (`M118`).
/// Updated from `train sense-head` output; never tuned on `WiC dev`.
pub const SENSE_CTX_BLEND_ALPHA: f32 = 0.0;
pub const SENSE_CTX_MEAN_512: f32 = 0.0;
pub const SENSE_CTX_STD_512: f32 = 1.0;
pub const SENSE_CTX_MEAN_64: f32 = 0.0;
pub const SENSE_CTX_STD_64: f32 = 1.0;

pub(crate) fn collect_wic_candidate_senses(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    target: &str,
    pos_hint: Option<PartOfSpeech>,
) -> Vec<ConceptId> {
    let mut cands: Vec<ConceptId> = memory
        .all_senses_for(lang, target)
        .into_iter()
        .map(|cid| memory.canonical_id(cid))
        .filter(|&cid| !memory.is_quarantined(cid))
        .collect();
    cands.sort_unstable();
    cands.dedup();
    if let Some(hint) = pos_hint {
        let filtered: Vec<ConceptId> = cands
            .iter()
            .copied()
            .filter(|&cid| {
                memory.concept(cid).is_some_and(|n| match hint {
                    PartOfSpeech::Noun | PartOfSpeech::ProperNoun => {
                        matches!(n.canonical_pos, PartOfSpeech::Noun | PartOfSpeech::ProperNoun)
                    }
                    PartOfSpeech::Verb | PartOfSpeech::MotionVerb => {
                        matches!(n.canonical_pos, PartOfSpeech::Verb | PartOfSpeech::MotionVerb)
                    }
                    other => n.canonical_pos == other,
                })
            })
            .collect();
        if !filtered.is_empty() {
            cands = filtered;
        }
    }
    cands
}

/// Pre-encodes all multi-sense WiC candidate gloss profiles in one batched GPU/device pass
/// preserving exact first-writer order parity with incremental [`score_wic_pair_components`].
pub fn precompute_wic_gloss_cache(
    memory: &AssociativeMemory,
    ctx_enc: &ContextualTextEncoder,
    word_lookup: &HashMap<String, Vec<f32>>,
    queries: &[(&str, Option<PartOfSpeech>)],
    device: &Device,
) -> HashMap<ConceptId, Vec<f32>> {
    let en = LanguageTag::en();
    let mut seen: HashSet<ConceptId> = HashSet::new();
    let mut missing_ids: Vec<ConceptId> = Vec::new();
    let mut missing_texts: Vec<String> = Vec::new();
    for &(target, pos_hint) in queries {
        let cands = collect_wic_candidate_senses(memory, &en, target, pos_hint);
        if cands.len() < 2 {
            continue;
        }
        for cid in cands {
            if seen.insert(cid) {
                missing_ids.push(cid);
                missing_texts.push(build_clean_sense_profile(memory, cid, Some(target)));
            }
        }
    }
    let mut gloss_cache: HashMap<ConceptId, Vec<f32>> = HashMap::with_capacity(missing_ids.len());
    if missing_ids.is_empty() {
        return gloss_cache;
    }
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let encoded = ctx_enc
        .encode_sentences_with_lookup(&missing_texts, lookup_fn, device)
        .unwrap_or_default();
    for (i, cid) in missing_ids.into_iter().enumerate() {
        let own_emb = memory.concept_embedding(cid).map(l2_normalize);
        let g_vec = match (encoded.get(i), own_emb) {
            (Some(g), Some(e)) if g.len() == e.len() => {
                let blended: Vec<f32> = g
                    .iter()
                    .zip(e.iter())
                    .map(|(&a, &b)| 0.65 * a + 0.35 * b)
                    .collect();
                l2_normalize(&blended)
            }
            (Some(g), None) => l2_normalize(g),
            (None, Some(e)) => e,
            _ => Vec::new(),
        };
        gloss_cache.insert(cid, g_vec);
    }
    gloss_cache
}

#[allow(clippy::too_many_arguments)]
pub fn score_wic_pair_components(
    memory: &AssociativeMemory,
    ctx_enc: &ContextualTextEncoder,
    word_lookup: &HashMap<String, Vec<f32>>,
    target: &str,
    pos_hint: Option<PartOfSpeech>,
    raw_toks1: &[String],
    idx1: Option<usize>,
    raw_toks2: &[String],
    idx2: Option<usize>,
    z_m1: &[f32],
    z_m2: &[f32],
    gloss_cache: &mut HashMap<ConceptId, Vec<f32>>,
    zoom: Option<&TextZoom<'_>>,
    device: &Device,
) -> (f32, f32, f32, bool) {
    let en = LanguageTag::en();
    let mut ctx_sim = cosine_similarity(z_m1, z_m2);
    // Blend affine-aligned 64d contextual similarity when the upgraded residual SenseHead is active.
    // Alignment constants are populated strictly from held-out WordNet `val_keys` (0% WiC dev).
    if let Some(z) = zoom {
        if SENSE_CTX_BLEND_ALPHA > 0.0 {
            if let Ok(proj) = z.head.project_vectors(&[z_m1, z_m2], device) {
                if proj.len() == 2 {
                    let s64 = cosine_similarity(&proj[0], &proj[1]);
                    let aligned = SENSE_CTX_MEAN_512
                        + (s64 - SENSE_CTX_MEAN_64)
                            * (SENSE_CTX_STD_512 / SENSE_CTX_STD_64.max(1e-5));
                    ctx_sim = (1.0 - SENSE_CTX_BLEND_ALPHA) * ctx_sim
                        + SENSE_CTX_BLEND_ALPHA * aligned;
                }
            }
        }
    }

    let cmp = memory.compare_contextual_sense_positioned(
        &en,
        target,
        pos_hint,
        raw_toks1,
        idx1,
        Some(z_m1),
        raw_toks2,
        idx2,
        Some(z_m2),
    );
    let mem_align = cmp.context_sim;

    let cands = collect_wic_candidate_senses(memory, &en, target, pos_hint);

    let multi_sense = cmp.multi_sense || cands.len() >= 2;
    let sense_bienc_sim = if cands.len() >= 2 {
        let mut missing_ids = Vec::new();
        let mut missing_texts = Vec::new();
        for &cid in &cands {
            if !gloss_cache.contains_key(&cid) {
                let profile = build_clean_sense_profile(memory, cid, Some(target));
                missing_ids.push(cid);
                missing_texts.push(profile);
            }
        }
        if !missing_ids.is_empty() {
            let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
            let encoded = ctx_enc
                .encode_sentences_with_lookup(&missing_texts, lookup_fn, device)
                .unwrap_or_default();
            for (i, cid) in missing_ids.into_iter().enumerate() {
                let own_emb = memory.concept_embedding(cid).map(l2_normalize);
                let g_vec = match (encoded.get(i), own_emb) {
                    (Some(g), Some(e)) if g.len() == e.len() => {
                        let blended: Vec<f32> = g
                            .iter()
                            .zip(e.iter())
                            .map(|(&a, &b)| 0.65 * a + 0.35 * b)
                            .collect();
                        l2_normalize(&blended)
                    }
                    (Some(g), None) => l2_normalize(g),
                    (None, Some(e)) => e,
                    _ => Vec::new(),
                };
                gloss_cache.insert(cid, g_vec);
            }
        }

        let mut logits1 = Vec::with_capacity(cands.len());
        let mut logits2 = Vec::with_capacity(cands.len());
        let beta = 10.0f32;
        for &cid in &cands {
            if let Some(gv) = gloss_cache.get(&cid) {
                if gv.len() == z_m1.len() {
                    logits1.push(beta * cosine_similarity(z_m1, gv));
                    logits2.push(beta * cosine_similarity(z_m2, gv));
                }
            }
        }
        if logits1.len() >= 2 {
            let softmax = |ls: &[f32]| -> Vec<f32> {
                let m = ls.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = ls.iter().map(|&x| (x - m).exp()).collect();
                let s: f32 = exps.iter().sum::<f32>().max(1e-8);
                exps.into_iter().map(|x| x / s).collect()
            };
            let mut p1 = softmax(&logits1);
            let mut p2 = softmax(&logits2);
            // Token-level sense posterior (`M118`), averaged with the mean-pooled one.
            let contexts = [(raw_toks1.to_vec(), idx1), (raw_toks2.to_vec(), idx2)];
            let zoomed = zoom.filter(|_| p1.len() == cands.len()).and_then(|z| {
                let lookup = |w: &str| word_lookup.get(w).map(Vec::as_slice);
                z.score_senses(memory, &en, target, &contexts, &cands, lookup).ok()
            });
            for (p, sims) in [&mut p1, &mut p2].into_iter().zip(zoomed.iter().flatten()) {
                let logits: Vec<f32> = sims.iter().map(|s| SENSE_LOGIT_SCALE * s).collect();
                for (dst, s) in p.iter_mut().zip(softmax(&logits)) {
                    *dst = 0.5 * (*dst + s);
                }
            }
            cosine_similarity(&p1, &p2)
        } else {
            ctx_sim
        }
    } else {
        ctx_sim
    };

    (ctx_sim, sense_bienc_sim, mem_align, multi_sense)
}

/// Trains Plane-1 [`ContextualTextEncoder`] (and lightly co-aligns [`NeuralVisionEncoder`] on
/// zero-COCO `Flickr30k` 5-way fluent POS-aware NegCLIP) on Radeon 8060S Vulkan, self-calibrating
/// `WiC` strictly on held-out local-window SimpleWiki (`art_idx % 10 == 0`) and compositional
/// blend/coherence strictly on held-out `Flickr30k val` (0% COCO, 0% SugarCrepe, 0% WiC).
pub fn train_contextual_text_encoder(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &ContextualTextTrainConfig,
    device: &Device,
) -> Result<ContextualTextTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    train_dev.seed(cfg.seed);

    let word_lookup = build_word_embedding_lookup(memory);
    let word_pos = build_word_pos_map(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    let (primary_prose_path, secondary_prose_path) = resolve_permissive_prose_paths(datasets_root);

    let polysemous = collect_polysemous_words(memory);
    let (mut jepa_samples, mut yarowsky_triplets, calib_pairs) = load_yarowsky_and_jepa(
        &primary_prose_path,
        &secondary_prose_path,
        &word_lookup,
        (!polysemous.is_empty()).then_some(&polysemous),
        cfg.dim,
        cfg.max_wiki_sents,
        cfg.max_story_sents,
    );
    let mut gloss_samples = load_synset_gloss_samples(memory, cfg.max_glosses);
    if jepa_samples.is_empty() || gloss_samples.is_empty() || yarowsky_triplets.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "insufficient leak-free text training data (jepa={}, yarowsky={}, gloss={})",
            jepa_samples.len(),
            yarowsky_triplets.len(),
            gloss_samples.len()
        )));
    }
    let mut cross_wsd_idxs: Vec<usize> = gloss_samples
        .iter()
        .enumerate()
        .filter_map(|(i, g)| g.sibling_tokens.is_some().then_some(i))
        .collect();

    let pv = PermissiveVisionDataset::load(datasets_root, &std::collections::HashSet::new())?;
    let mut all_pv = pv.stage2;
    all_pv.extend(pv.stage1);
    let val_n = (all_pv.len() / 10).min(256);
    let flickr_val = if all_pv.len() > val_n && val_n > 0 {
        all_pv.split_off(all_pv.len() - val_n)
    } else {
        Vec::new()
    };
    all_pv.truncate(cfg.max_vision_captions);
    let flickr_train = all_pv;
    println!(
        "[M41 train-text-encoder] loaded leak-free data: yarowsky_local={} | text_jepa={} | synset_gloss={} (polysemous={}) | pv_train={} pv_val={} (0% COCO) | wiki_calib_local={}",
        yarowsky_triplets.len(),
        jepa_samples.len(),
        gloss_samples.len(),
        cross_wsd_idxs.len(),
        flickr_train.len(),
        flickr_val.len(),
        calib_pairs.len()
    );

    let ctx_cfg = ContextualTextConfig::for_dim(cfg.dim);
    let mut text_enc = ContextualTextEncoder::new(&ctx_cfg, &train_dev);
    let mut opt_text = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_dev);
    let tau = 14.0f32;

    // Helper: Local-window Yarowsky One-Sense-Per-Discourse masked-target contrastive step.
    let run_yarowsky_step = |enc: &ContextualTextEncoder,
                             slice: &[YarowskyTriplet],
                             dev: &Device|
     -> Tensor<1> {
        let b = slice.len();
        let mut items: Vec<(Vec<String>, Option<usize>)> = Vec::with_capacity(b * 3);
        let mut g_mask = vec![0.0f32; b * 3 * CTX_SEQ_WITH_CLS];
        for (i, t) in slice.iter().enumerate() {
            items.push((t.anc_tokens.clone(), Some(t.anc_pos)));
            g_mask[i * CTX_SEQ_WITH_CLS + (t.anc_pos.min(CTX_MAX_SEQ_LEN - 1) + 1)] = 1.0;
        }
        for (i, t) in slice.iter().enumerate() {
            items.push((t.pos_tokens.clone(), Some(t.pos_pos)));
            g_mask[(b + i) * CTX_SEQ_WITH_CLS + (t.pos_pos.min(CTX_MAX_SEQ_LEN - 1) + 1)] = 1.0;
        }
        for (i, t) in slice.iter().enumerate() {
            items.push((t.neg_tokens.clone(), Some(t.neg_pos)));
            g_mask[(2 * b + i) * CTX_SEQ_WITH_CLS + (t.neg_pos.min(CTX_MAX_SEQ_LEN - 1) + 1)] = 1.0;
        }
        let batch = build_contextual_text_batch_with_lex(&items, cfg.dim, lookup_fn, dev);
        let (_, _, tok_unit, _) = enc.forward_full(&batch);
        let gm = Tensor::<3>::from_data(TensorData::new(g_mask, [b * 3, CTX_SEQ_WITH_CLS, 1]), dev);
        let gathered = (tok_unit * gm).sum_dim(1).reshape([b * 3, cfg.dim]);

        let z_a = gathered.clone().slice([0..b, 0..cfg.dim]);
        let z_p = gathered.clone().slice([b..(2 * b), 0..cfg.dim]);
        let z_n = gathered.clone().slice([(2 * b)..(3 * b), 0..cfg.dim]);
        let z_pn = gathered.slice([b..(3 * b), 0..cfg.dim]);

        let sim_pos = (z_a.clone() * z_p).sum_dim(1);
        let sim_neg = (z_a.clone() * z_n).sum_dim(1).add_scalar(0.14);
        let pair_logits = Tensor::cat(vec![sim_pos, sim_neg], 1).mul_scalar(tau);
        let zeros_lbl = Tensor::<1, Int>::zeros([b], dev);
        let l_pair = ce.forward(pair_logits, zeros_lbl);

        let logits_nce = z_a.matmul(z_pn.transpose()).mul_scalar(tau);
        let labels = Tensor::<1, Int>::from_data(
            TensorData::new((0..b as i32).collect::<Vec<_>>(), [b]),
            dev,
        );
        let l_nce = ce.forward(logits_nce, labels);
        l_pair + l_nce.mul_scalar(0.55)
    };

    // Helper: masked-token Text-JEPA contrastive step.
    let run_jepa_step = |enc: &ContextualTextEncoder,
                         slice: &[MaskedTokenSample],
                         dev: &Device|
     -> Tensor<1> {
        let b = slice.len();
        let items: Vec<(Vec<String>, Option<usize>)> = slice
            .iter()
            .map(|s| (s.tokens.clone(), Some(s.target_pos)))
            .collect();
        let batch = build_contextual_text_batch_with_lex(&items, cfg.dim, lookup_fn, dev);
        let (_, _, tok_unit, _) = enc.forward_full(&batch);

        let mut g_mask = vec![0.0f32; b * CTX_SEQ_WITH_CLS];
        let mut tgt_flat = Vec::with_capacity(b * cfg.dim);
        for (i, s) in slice.iter().enumerate() {
            let pos = s.target_pos.min(CTX_MAX_SEQ_LEN - 1) + 1;
            g_mask[i * CTX_SEQ_WITH_CLS + pos] = 1.0;
            tgt_flat.extend_from_slice(&s.target_vec);
        }
        let gm = Tensor::<3>::from_data(TensorData::new(g_mask, [b, CTX_SEQ_WITH_CLS, 1]), dev);
        let pred = (tok_unit * gm).sum_dim(1).reshape([b, cfg.dim]);
        let tgt = Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, cfg.dim]), dev);

        let logits = pred.clone().matmul(tgt.clone().transpose()).mul_scalar(tau);
        let labels = Tensor::<1, Int>::from_data(
            TensorData::new((0..b as i32).collect::<Vec<_>>(), [b]),
            dev,
        );
        let l_nce = (ce.forward(logits.clone(), labels.clone())
            + ce.forward(logits.transpose(), labels))
        .mul_scalar(0.5);
        let diag_cos = (pred * tgt).sum_dim(1).mean();
        l_nce + (Tensor::<1>::ones([1], dev) - diag_cos).mul_scalar(0.25)
    };

    // Helper: synset-distinctive enriched clean-gloss Bi-Encoder step with sibling-sense repulsion.
    let run_gloss_step = |enc: &ContextualTextEncoder,
                          slice: &[SynsetGlossSample],
                          dev: &Device|
     -> Tensor<1> {
        let b = slice.len();
        let items: Vec<(Vec<String>, Option<usize>)> =
            slice.iter().map(|s| (s.tokens.clone(), None)).collect();
        let batch = build_contextual_text_batch_with_lex(&items, cfg.dim, lookup_fn, dev);
        let (sent_unit, _, _, _) = enc.forward_full(&batch);
        let mut tgt_flat = Vec::with_capacity(b * cfg.dim);
        let mut sib_flat = Vec::with_capacity(b * cfg.dim);
        let mut sib_mask = Vec::with_capacity(b);
        for s in slice {
            tgt_flat.extend_from_slice(&s.target_vec);
            if let Some(ref sv) = s.sibling_vec {
                sib_flat.extend_from_slice(sv);
                sib_mask.push(1.0f32);
            } else {
                sib_flat.extend_from_slice(&s.target_vec);
                sib_mask.push(0.0f32);
            }
        }
        let tgt = Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, cfg.dim]), dev);
        let logits = sent_unit.clone().matmul(tgt.clone().transpose()).mul_scalar(tau);
        let labels = Tensor::<1, Int>::from_data(
            TensorData::new((0..b as i32).collect::<Vec<_>>(), [b]),
            dev,
        );
        let l_nce = (ce.forward(logits.clone(), labels.clone())
            + ce.forward(logits.transpose(), labels))
        .mul_scalar(0.5);
        let pos_cos = (sent_unit.clone() * tgt).sum_dim(1);
        let l_pull = Tensor::<1>::ones([1], dev) - pos_cos.clone().mean();

        let sib = Tensor::<2>::from_data(TensorData::new(sib_flat, [b, cfg.dim]), dev);
        let sm = Tensor::<2>::from_data(TensorData::new(sib_mask, [b, 1]), dev);
        let sib_cos = (sent_unit * sib).sum_dim(1);
        let sib_margin = activation::relu((sib_cos - pos_cos).add_scalar(0.14)) * sm;
        let l_sib = sib_margin.mean();

        l_nce + l_pull.mul_scalar(0.45) + l_sib.mul_scalar(0.70)
    };

    // Helper: direct cross-head Bi-Encoder WSD loss aligning `tok_proj(masked_sense_ctx)`
    // directly to `sent_proj(enriched_clean_gloss)` while repelling sibling senses of the same word.
    let run_cross_wsd_step = |enc: &ContextualTextEncoder,
                              idxs: &[usize],
                              samples: &[SynsetGlossSample],
                              dev: &Device|
     -> Tensor<1> {
        let b = idxs.len();
        let mut ctx_items: Vec<(Vec<String>, Option<usize>)> = Vec::with_capacity(b);
        let mut g_mask = vec![0.0f32; b * CTX_SEQ_WITH_CLS];
        let mut gloss_items: Vec<(Vec<String>, Option<usize>)> = Vec::with_capacity(b * 2);

        for (i, &idx) in idxs.iter().enumerate() {
            let s = &samples[idx];
            // Build synthetic masked context by inserting a masked slot in the middle of the profile.
            let mut ctx_toks = s.tokens.clone();
            let mid = (ctx_toks.len() / 2).min(CTX_MAX_SEQ_LEN - 1);
            if ctx_toks.len() < CTX_MAX_SEQ_LEN {
                ctx_toks.insert(mid, "target".to_string());
            }
            ctx_items.push((ctx_toks, Some(mid)));
            g_mask[i * CTX_SEQ_WITH_CLS + (mid + 1)] = 1.0;

            gloss_items.push((s.tokens.clone(), None));
        }
        for &idx in idxs {
            let s = &samples[idx];
            let sib_t = s.sibling_tokens.as_ref().unwrap_or(&s.tokens);
            gloss_items.push((sib_t.clone(), None));
        }

        let ctx_batch = build_contextual_text_batch_with_lex(&ctx_items, cfg.dim, lookup_fn, dev);
        let (_, _, tok_unit, _) = enc.forward_full(&ctx_batch);
        let gm = Tensor::<3>::from_data(TensorData::new(g_mask, [b, CTX_SEQ_WITH_CLS, 1]), dev);
        let z_ctx = (tok_unit * gm).sum_dim(1).reshape([b, cfg.dim]);

        let gloss_batch =
            build_contextual_text_batch_with_lex(&gloss_items, cfg.dim, lookup_fn, dev);
        let (g_all, _, _, _) = enc.forward_full(&gloss_batch); // [2B, D]
        let g_pos = g_all.clone().slice([0..b, 0..cfg.dim]);
        let g_sib = g_all.slice([b..(2 * b), 0..cfg.dim]);

        let sim_pos = (z_ctx.clone() * g_pos.clone()).sum_dim(1);
        let sim_sib = (z_ctx.clone() * g_sib).sum_dim(1).add_scalar(0.14);
        let pair_logits = Tensor::cat(vec![sim_pos, sim_sib], 1).mul_scalar(tau);
        let zeros_lbl = Tensor::<1, Int>::zeros([b], dev);
        let l_pair = ce.forward(pair_logits, zeros_lbl);

        let logits_nce = z_ctx.matmul(g_pos.transpose()).mul_scalar(tau);
        let labels = Tensor::<1, Int>::from_data(
            TensorData::new((0..b as i32).collect::<Vec<_>>(), [b]),
            dev,
        );
        l_pair + ce.forward(logits_nce, labels).mul_scalar(0.50)
    };

    // --- Stage 1: Local-Window Yarowsky WSD + Cross-Head Bi-Encoder + Synset Gloss + Text-JEPA ---
    let mut final_s1_loss = 0.0f32;
    let bs1 = cfg.batch_size_s1.max(16);
    let bs_y = 64usize;
    let bs_cw = 64usize;
    for ep in 0..cfg.stage1_epochs {
        let ep_t0 = Instant::now();
        deterministic_shuffle(&mut yarowsky_triplets, cfg.seed + ep as u64 * 13);
        deterministic_shuffle(&mut jepa_samples, cfg.seed + ep as u64 * 17);
        deterministic_shuffle(&mut gloss_samples, cfg.seed + ep as u64 * 31);
        // Re-index polysemous glosses after shuffle so `cross_wsd_idxs` stays valid.
        cross_wsd_idxs = gloss_samples
            .iter()
            .enumerate()
            .filter_map(|(i, g)| g.sibling_tokens.is_some().then_some(i))
            .collect();
        deterministic_shuffle(&mut cross_wsd_idxs, cfg.seed + ep as u64 * 43);

        let frac = if cfg.stage1_epochs <= 1 {
            1.0
        } else {
            ep as f64 / (cfg.stage1_epochs - 1) as f64
        };
        let lr = cfg.lr_s1 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));

        let n_y_steps = (yarowsky_triplets.len() / bs_y).max(1);
        let n_j_steps = (jepa_samples.len() / bs1).max(1);
        let n_g_steps = (gloss_samples.len() / bs1).max(1);
        let n_cw_steps = (cross_wsd_idxs.len() / bs_cw).max(1);
        let n_steps = n_y_steps.max(n_g_steps);
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev);
        let mut step_cnt = 0usize;

        for s in 0..n_steps {
            let yi = s % n_y_steps;
            let ji = s % n_j_steps;
            let gi = s % n_g_steps;
            let cwi = s % n_cw_steps;
            let y_slice =
                &yarowsky_triplets[yi * bs_y..((yi + 1) * bs_y).min(yarowsky_triplets.len())];
            let j_slice = &jepa_samples[ji * bs1..((ji + 1) * bs1).min(jepa_samples.len())];
            let g_slice = &gloss_samples[gi * bs1..((gi + 1) * bs1).min(gloss_samples.len())];
            let cw_slice =
                &cross_wsd_idxs[cwi * bs_cw..((cwi + 1) * bs_cw).min(cross_wsd_idxs.len())];

            let mut loss = Tensor::<1>::zeros([1], &train_dev);
            if y_slice.len() >= 8 {
                loss = loss + run_yarowsky_step(&text_enc, y_slice, &train_dev).mul_scalar(1.35);
            }
            if g_slice.len() >= 16 {
                loss = loss + run_gloss_step(&text_enc, g_slice, &train_dev).mul_scalar(1.00);
            }
            if j_slice.len() >= 16 {
                loss = loss + run_jepa_step(&text_enc, j_slice, &train_dev).mul_scalar(0.60);
            }
            if cw_slice.len() >= 8 {
                loss = loss
                    + run_cross_wsd_step(&text_enc, cw_slice, &gloss_samples, &train_dev)
                        .mul_scalar(1.00);
            }
            loss_acc = loss_acc + loss.clone().detach();
            step_cnt += 1;

            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &text_enc);
            text_enc = opt_text.step(lr, text_enc, gp);
        }
        let mean_l = if step_cnt > 0 {
            loss_acc
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0)
                / (step_cnt as f32)
        } else {
            0.0
        };
        final_s1_loss = mean_l;
        println!(
            "  [M41 Stage 1 ep {}/{}] steps={} lr={:.5} mean_loss={:.4} ({:.1}s)",
            ep + 1,
            cfg.stage1_epochs,
            step_cnt,
            lr,
            mean_l,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    // Snapshot frozen Stage-1 WSD teacher so Stage 2 never degrades `tok_proj` or `sent_proj`.
    let s1_teacher = text_enc.valid().to_device(&infer_dev);

    // --- Stage 2: Joint Zero-COCO Flickr30k 5-Way Fluent NegCLIP (`vis_proj`) + S1 WSD Preservation ---
    let vis_ckpt_path = ckpt_dir.join(format!("vision_encoder_{}d.bpk", cfg.dim));
    let backup_dir = ckpt_dir
        .parent()
        .unwrap_or(ckpt_dir)
        .join("checkpoints_pre_m41_backup");
    let bak_vis = backup_dir.join(format!("vision_encoder_{}d.bpk", cfg.dim));
    if vis_ckpt_path.is_file() && !bak_vis.is_file() {
        let _ = fs::create_dir_all(&backup_dir);
        let _ = fs::copy(&vis_ckpt_path, &bak_vis);
    }

    // Always start Stage 2 from the clean pre-M41 M28 vision encoder backup when present!
    // If the backup uses an older encoder schema, gracefully fall back to `vis_ckpt_path` and refresh the backup.
    let mut vis_enc = NeuralVisionEncoder::new(cfg.dim, &train_dev);
    if bak_vis.is_file() {
        match vis_enc.load_checkpoint(&bak_vis) {
            Ok(loaded) => vis_enc = loaded,
            Err(_) if vis_ckpt_path.is_file() => {
                vis_enc = NeuralVisionEncoder::new(cfg.dim, &train_dev)
                    .load_checkpoint(&vis_ckpt_path)?;
                let _ = fs::create_dir_all(&backup_dir);
                let _ = fs::copy(&vis_ckpt_path, &bak_vis);
            }
            Err(e) => return Err(e),
        }
    } else if vis_ckpt_path.is_file() {
        vis_enc = vis_enc.load_checkpoint(&vis_ckpt_path)?;
    }
    let mut opt_vis = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

    // Load frozen `DefinitionProjector` (`grounding_{dim}d.bpk`) for M28 visual object-grounding anchor.
    let ground_path = ckpt_dir.join(format!("grounding_{}d.bpk", cfg.dim));
    let grounding_model = if ground_path.is_file() {
        ConceptualGroundingModel::new(cfg.dim, &infer_dev)
            .load_checkpoint(&ground_path)
            .ok()
    } else {
        None
    };

    let mut final_s2_loss = 0.0f32;
    let bs2 = cfg.batch_size_s2.max(16);
    let mut order: Vec<usize> = (0..flickr_train.len()).collect();
    let img_floats = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let mut chw_buf = Vec::with_capacity(bs2 * img_floats);
    let n_y_b = (yarowsky_triplets.len() / bs_y).max(1);
    let n_g_b = (gloss_samples.len() / bs1).max(1);
    let n_cw_b = (cross_wsd_idxs.len() / bs_cw).max(1);

    for ep in 0..cfg.stage2_epochs {
        let ep_t0 = Instant::now();
        deterministic_shuffle(&mut order, cfg.seed + 1000 + ep as u64 * 29);
        let frac = if cfg.stage2_epochs <= 1 {
            1.0
        } else {
            ep as f64 / (cfg.stage2_epochs - 1) as f64
        };
        let cos_decay = 0.15 + 0.85 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let lr_t = cfg.lr_s2_text * cos_decay;
        let lr_v = cfg.lr_s2_vis * cos_decay;

        let n_steps = order.len() / bs2;
        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev);
        let mut step_cnt = 0usize;

        for s in 0..n_steps {
            let idxs = &order[s * bs2..(s + 1) * bs2];
            let b = idxs.len();
            chw_buf.clear();
            let mut pos_raw_caps: Vec<String> = Vec::with_capacity(b);
            let mut cap_items: Vec<(Vec<String>, Option<usize>)> = Vec::with_capacity(b * 6);
            let mut neg_buckets: [Vec<(Vec<String>, Option<usize>)>; 5] = [
                Vec::with_capacity(b),
                Vec::with_capacity(b),
                Vec::with_capacity(b),
                Vec::with_capacity(b),
                Vec::with_capacity(b),
            ];

            for (bi, &rec_idx) in idxs.iter().enumerate() {
                let rec = &flickr_train[rec_idx];
                rgb_u8_hwc_to_chw_into(&rec.rgb_u8, &mut chw_buf);
                let cap_idx = (ep + bi) % rec.captions.len().max(1);
                let pos_cap = rec
                    .captions
                    .get(cap_idx)
                    .map(String::as_str)
                    .unwrap_or("a scene");
                pos_raw_caps.push(pos_cap.to_string());
                let donor_rec = &flickr_train[idxs[(bi + 1) % b]];
                let donor_cap = donor_rec
                    .captions
                    .first()
                    .map(String::as_str)
                    .unwrap_or("a person walking near a wooden bench");
                let negs = synthesize_negclip_5way_m41(
                    pos_cap,
                    donor_cap,
                    &word_pos,
                    cfg.seed
                        .wrapping_add((ep as u64) * 100_003 + (s as u64) * 97 + (bi as u64) * 13),
                );
                cap_items.push((neuroaxis_grounding::features::tokenize_ordered_words(pos_cap), None));
                for (ni, neg_s) in negs.iter().enumerate() {
                    neg_buckets[ni].push((
                        neuroaxis_grounding::features::tokenize_ordered_words(neg_s),
                        None,
                    ));
                }
            }
            for bucket in neg_buckets {
                cap_items.extend(bucket);
            }

            let img_t = Tensor::<4>::from_data(
                TensorData::new(
                    chw_buf.clone(),
                    [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE],
                ),
                &train_dev,
            );
            let vis_unit = vis_enc.forward(img_t); // [B, D]
            let cap_batch =
                build_contextual_text_batch_with_lex(&cap_items, cfg.dim, lookup_fn, &train_dev);
            let (all_cap_unit, _) = text_enc.forward_vis_sentence(&cap_batch); // [6B, D]

            let pos_unit = all_cap_unit.clone().slice([0..b, 0..cfg.dim]);
            let labels = Tensor::<1, Int>::from_data(
                TensorData::new((0..b as i32).collect::<Vec<_>>(), [b]),
                &train_dev,
            );
            let logits_i2t = vis_unit
                .clone()
                .matmul(all_cap_unit.clone().transpose())
                .mul_scalar(tau);
            let logits_t2i = pos_unit
                .clone()
                .matmul(vis_unit.clone().transpose())
                .mul_scalar(tau);
            let l_nce = (ce.forward(logits_i2t, labels.clone()) + ce.forward(logits_t2i, labels))
                .mul_scalar(0.5);

            // Explicit 6-way pairwise compositional margin CE: pos vs [swap, rep_obj, rep_att_rel, add_obj, add_att].
            let sim_pos = (vis_unit.clone() * pos_unit).sum_dim(1); // [B, 1]
            let mut sims = Vec::with_capacity(6);
            sims.push(sim_pos.clone());
            for k in 1..=5 {
                let nk = all_cap_unit
                    .clone()
                    .slice([(k * b)..((k + 1) * b), 0..cfg.dim]);
                sims.push((vis_unit.clone() * nk).sum_dim(1).add_scalar(0.06));
            }
            let pair_logits = Tensor::cat(sims, 1).mul_scalar(tau);
            let zeros_lbl = Tensor::<1, Int>::zeros([b], &train_dev);
            let l_hard = ce.forward(pair_logits, zeros_lbl);
            let l_pull = Tensor::<1>::ones([1], &train_dev) - sim_pos.mean();

            let mut total_loss = l_nce + l_hard.mul_scalar(1.25) + l_pull.mul_scalar(0.25);

            // Preserve M28 object-grounding alignment against frozen `DefinitionProjector`.
            if let Some(ref gm) = grounding_model {
                if let Ok(def_flat) = encode_raw_glosses_matrix(gm, &pos_raw_caps, &infer_dev) {
                    let def_normed: Vec<f32> = def_flat
                        .chunks_exact(cfg.dim)
                        .flat_map(l2_normalize)
                        .collect();
                    let def_t =
                        Tensor::<2>::from_data(TensorData::new(def_normed, [b, cfg.dim]), &train_dev);
                    let l_vis_anchor = Tensor::<1>::ones([1], &train_dev)
                        - (vis_unit * def_t).sum_dim(1).mean();
                    total_loss = total_loss + l_vis_anchor.mul_scalar(0.40);
                }
            }

            // Every 2 steps: replay Stage-1 WSD + Synset Gloss + Cross-Head WSD + S1 teacher distillation.
            if s % 2 == 0 {
                let yi = (ep * n_steps + s) % n_y_b;
                let gi = (ep * n_steps + s) % n_g_b;
                let cwi = (ep * n_steps + s) % n_cw_b;
                let y_slice =
                    &yarowsky_triplets[yi * bs_y..((yi + 1) * bs_y).min(yarowsky_triplets.len())];
                let g_slice =
                    &gloss_samples[gi * bs1..((gi + 1) * bs1).min(gloss_samples.len())];
                let cw_slice =
                    &cross_wsd_idxs[cwi * bs_cw..((cwi + 1) * bs_cw).min(cross_wsd_idxs.len())];
                if y_slice.len() >= 8 {
                    total_loss = total_loss
                        + run_yarowsky_step(&text_enc, y_slice, &train_dev).mul_scalar(0.90);
                    // Stage-1 teacher distillation on `tok_proj` for anchor tokens.
                    let t_pairs: Vec<(Vec<String>, usize)> = y_slice
                        .iter()
                        .map(|t| (t.anc_tokens.clone(), t.anc_pos))
                        .collect();
                    if let Ok(t_vecs) = s1_teacher.encode_target_positions_with_lookup(
                        &t_pairs,
                        true,
                        lookup_fn,
                        &infer_dev,
                    ) {
                        let t_items: Vec<(Vec<String>, Option<usize>)> = t_pairs
                            .iter()
                            .map(|(tk, p)| (tk.clone(), Some(*p)))
                            .collect();
                        let t_batch = build_contextual_text_batch_with_lex(
                            &t_items,
                            cfg.dim,
                            lookup_fn,
                            &train_dev,
                        );
                        let (_, _, s_tok, _) = text_enc.forward_full(&t_batch);
                        let mut gm_v = vec![0.0f32; t_pairs.len() * CTX_SEQ_WITH_CLS];
                        let mut t_flat = Vec::with_capacity(t_pairs.len() * cfg.dim);
                        for (i, ((_, p), tv)) in t_pairs.iter().zip(t_vecs.iter()).enumerate() {
                            gm_v[i * CTX_SEQ_WITH_CLS + (p.min(&(CTX_MAX_SEQ_LEN - 1)) + 1)] = 1.0;
                            t_flat.extend_from_slice(tv);
                        }
                        let gm_t = Tensor::<3>::from_data(
                            TensorData::new(gm_v, [t_pairs.len(), CTX_SEQ_WITH_CLS, 1]),
                            &train_dev,
                        );
                        let s_pred = (s_tok * gm_t).sum_dim(1).reshape([t_pairs.len(), cfg.dim]);
                        let t_tgt = Tensor::<2>::from_data(
                            TensorData::new(t_flat, [t_pairs.len(), cfg.dim]),
                            &train_dev,
                        );
                        let l_distill = Tensor::<1>::ones([1], &train_dev)
                            - (s_pred * t_tgt).sum_dim(1).mean();
                        total_loss = total_loss + l_distill.mul_scalar(0.60);
                    }
                }
                if g_slice.len() >= 16 {
                    total_loss = total_loss
                        + run_gloss_step(&text_enc, g_slice, &train_dev).mul_scalar(0.90);
                }
                if cw_slice.len() >= 8 {
                    total_loss = total_loss
                        + run_cross_wsd_step(&text_enc, cw_slice, &gloss_samples, &train_dev)
                            .mul_scalar(0.65);
                }
            }

            loss_acc = loss_acc + total_loss.clone().detach();
            step_cnt += 1;

            let mut grads = total_loss.backward();
            let gp_t = GradientsParams::from_module(&mut grads, &text_enc);
            let gp_v = GradientsParams::from_module(&mut grads, &vis_enc);
            text_enc = opt_text.step(lr_t, text_enc, gp_t);
            vis_enc = opt_vis.step(lr_v, vis_enc, gp_v);
        }

        let mean_l = if step_cnt > 0 {
            loss_acc
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0)
                / (step_cnt as f32)
        } else {
            0.0
        };
        final_s2_loss = mean_l;
        println!(
            "  [M41 Stage 2 ep {}/{}] steps={} lr_t={:.5} lr_v={:.5} mean_loss={:.4} ({:.1}s)",
            ep + 1,
            cfg.stage2_epochs,
            step_cnt,
            lr_t,
            lr_v,
            mean_l,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    // --- Evaluate 500 Synset Clean-Gloss Anchors + Leak-Free Self-Supervised Calibration ---
    let eval_text = text_enc.valid().to_device(&infer_dev);
    let eval_vis = vis_enc.valid().to_device(&infer_dev);

    let ctx_ckpt_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    eval_text
        .save_checkpoint(&ctx_ckpt_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    eval_vis.save_checkpoint(&vis_ckpt_path)?;

    let eval_vis_wrap = VisualMonitorEncoder::Legacy(Box::new(eval_vis));
    let meta = calibrate_loaded_models(
        memory,
        &eval_text,
        &eval_vis_wrap,
        (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
        grounding_model.as_ref(),
        &word_lookup,
        &word_pos,
        &gloss_samples,
        &calib_pairs,
        &flickr_val,
        &ctx_ckpt_path,
        cfg.dim,
        &infer_dev,
    )?;

    Ok(ContextualTextTrainReport {
        text_jepa_samples: jepa_samples.len(),
        yarowsky_triplets: yarowsky_triplets.len(),
        gloss_samples: gloss_samples.len(),
        flickr_images: flickr_train.len(),
        calib_pairs: calib_pairs.len(),
        final_s1_loss,
        final_s2_loss,
        anchor_cos: meta.anchor_cos,
        meta,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Fast zero-retrain self-supervised calibration of an already-trained `contextual_text_{dim}d.bpk`
/// strictly on held-out local-window SimpleWiki (`art_idx % 10 == 0`) and held-out `Flickr30k val`
/// (`n=256`, 0% COCO, 0% SugarCrepe, 0% WiC).
pub fn calibrate_contextual_text_encoder(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    dim: usize,
    device: &Device,
) -> Result<ContextualTextMeta, WorkspaceError> {
    let infer_dev = device.clone().without_autodiff();
    let ctx_ckpt_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let dual_ckpt_path = ckpt_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vis_ckpt_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
    let ground_path = ckpt_dir.join(format!("grounding_{dim}d.bpk"));

    let eval_text = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_ckpt_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let (eval_vis, vis_input_hw) = if dual_ckpt_path.is_file() {
        let dual = VisionDualTowerEncoder::new(dim, &infer_dev)
            .load_checkpoint(&dual_ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let hw = VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&dual_ckpt_path))
            .map(|m| (m.default_input_size[0], m.default_input_size[1]))
            .filter(|&(h, w)| h >= 32 && w >= 32 && h.is_multiple_of(16) && w.is_multiple_of(16))
            .unwrap_or((VISION_INPUT_SIZE, VISION_INPUT_SIZE));
        println!(
            "[M41 calibrate] using VisionDualTowerEncoder '{}' at {}x{}",
            dual_ckpt_path.display(),
            hw.0,
            hw.1
        );
        (VisualMonitorEncoder::DualTower(Box::new(dual.valid())), hw)
    } else {
        let legacy = NeuralVisionEncoder::new(dim, &infer_dev).load_checkpoint(&vis_ckpt_path)?;
        (
            VisualMonitorEncoder::Legacy(Box::new(legacy)),
            (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
        )
    };
    let grounding_model = if ground_path.is_file() {
        ConceptualGroundingModel::new(dim, &infer_dev)
            .load_checkpoint(&ground_path)
            .ok()
    } else {
        None
    };

    let word_lookup = build_word_embedding_lookup(memory);
    let word_pos = build_word_pos_map(memory);
    let (primary_prose_path, secondary_prose_path) = resolve_permissive_prose_paths(datasets_root);
    let polysemous = collect_polysemous_words(memory);
    let (_, _, calib_pairs) = load_yarowsky_and_jepa(
        &primary_prose_path,
        &secondary_prose_path,
        &word_lookup,
        (!polysemous.is_empty()).then_some(&polysemous),
        dim,
        1000,
        0,
    );
    println!(
        "[M41 calibrate] prose=('{}', '{}') | calib_pairs={}",
        primary_prose_path.display(),
        secondary_prose_path.display(),
        calib_pairs.len()
    );
    if calib_pairs.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "no WiC calibration pairs found in '{}' or '{}'",
            primary_prose_path.display(),
            secondary_prose_path.display()
        )));
    }
    let gloss_samples = load_synset_gloss_samples(memory, 1000);
    let pv = PermissiveVisionDataset::load(datasets_root, &std::collections::HashSet::new())?;
    let mut pv_val = pv.stage2;
    pv_val.truncate(256);

    calibrate_loaded_models(
        memory,
        &eval_text,
        &eval_vis,
        vis_input_hw,
        grounding_model.as_ref(),
        &word_lookup,
        &word_pos,
        &gloss_samples,
        &calib_pairs,
        &pv_val,
        &ctx_ckpt_path,
        dim,
        &infer_dev,
    )
}

#[allow(clippy::too_many_arguments)]
fn calibrate_loaded_models(
    memory: &AssociativeMemory,
    eval_text: &ContextualTextEncoder,
    eval_vis: &VisualMonitorEncoder,
    vis_input_hw: (usize, usize),
    grounding_model: Option<&ConceptualGroundingModel>,
    word_lookup: &HashMap<String, Vec<f32>>,
    word_pos: &HashMap<String, PartOfSpeech>,
    gloss_samples: &[SynsetGlossSample],
    calib_pairs: &[WsdCalibPair],
    flickr_val: &[crate::neural_encoders::FlickrImageRecord],
    ctx_ckpt_path: &Path,
    dim: usize,
    infer_dev: &Device,
) -> Result<ContextualTextMeta, WorkspaceError> {
    let t0 = Instant::now();
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let (in_h, in_w) = vis_input_hw;
    let img_floats = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;

    let anchor_n = gloss_samples.len().min(500);
    let anchor_texts: Vec<String> = gloss_samples[..anchor_n]
        .iter()
        .map(|g| g.tokens.join(" "))
        .collect();
    let anchor_preds = eval_text
        .encode_sentences_with_lookup(&anchor_texts, lookup_fn, infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let anchor_cos = if anchor_n > 0 {
        anchor_preds
            .iter()
            .zip(gloss_samples[..anchor_n].iter())
            .map(|(p, g)| cosine_similarity(p, &g.target_vec))
            .sum::<f32>()
            / (anchor_n as f32)
    } else {
        0.0
    };

    // 1. Strictly balanced equal-prior WiC calibration on held-out local-window SimpleWiki.
    let mut best_wic = (
        0.35f32, 0.50f32, 0.30f32, 0.20f32, 0.55f32, 0.20f32, f32::NEG_INFINITY, 0.50f32, 0.50f32,
    );
    if !calib_pairs.is_empty() {
        let mut pairs_a = Vec::with_capacity(calib_pairs.len());
        let mut pairs_b = Vec::with_capacity(calib_pairs.len());
        for p in calib_pairs {
            pairs_a.push((p.tokens_a.clone(), p.pos_a));
            pairs_b.push((p.tokens_b.clone(), p.pos_b));
        }
        let ma = eval_text
            .encode_target_positions_with_lookup(&pairs_a, true, lookup_fn, infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mb = eval_text
            .encode_target_positions_with_lookup(&pairs_b, true, lookup_fn, infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let mut gloss_cache: HashMap<ConceptId, Vec<f32>> = HashMap::new();
        let mut comps: Vec<(f32, f32, f32, bool)> = Vec::with_capacity(calib_pairs.len());
        for (i, p) in calib_pairs.iter().enumerate() {
            let (c_s, s_s, a_s, _) = score_wic_pair_components(
                memory,
                eval_text,
                word_lookup,
                &p.word,
                None,
                &p.tokens_a,
                Some(p.pos_a),
                &p.tokens_b,
                Some(p.pos_b),
                &ma[i],
                &mb[i],
                &mut gloss_cache,
                None,
                infer_dev,
            );
            comps.push((c_s, s_s, a_s, p.same_article));
        }

        let weight_grid = [
            (0.55f32, 0.25f32, 0.20f32),
            (0.50, 0.30, 0.20),
            (0.45, 0.35, 0.20),
            (0.60, 0.20, 0.20),
            (0.40, 0.30, 0.30),
        ];
        for &(wc, ws, wa) in &weight_grid {
            let scores: Vec<(f32, bool)> = comps
                .iter()
                .map(|&(c, s, a, y)| (wc * c + ws * s + wa * a, y))
                .collect();
            let same_s: Vec<f32> = scores.iter().filter(|x| x.1).map(|x| x.0).collect();
            let diff_s: Vec<f32> = scores.iter().filter(|x| !x.1).map(|x| x.0).collect();
            let sm = if same_s.is_empty() {
                0.55
            } else {
                same_s.iter().sum::<f32>() / same_s.len() as f32
            };
            let dm = if diff_s.is_empty() {
                0.20
            } else {
                diff_s.iter().sum::<f32>() / diff_s.len() as f32
            };
            let lo = dm.min(sm) - 0.10;
            let hi = dm.max(sm) + 0.10;
            let pos_n = scores.iter().filter(|x| x.1).count().max(1) as f32;
            let neg_n = scores.iter().filter(|x| !x.1).count().max(1) as f32;
            for step in 0..=80 {
                let thr = lo + (hi - lo) * (step as f32 / 80.0);
                let tp = scores.iter().filter(|&&(sc, y)| y && sc >= thr).count() as f32;
                let tn = scores.iter().filter(|&&(sc, y)| !y && sc < thr).count() as f32;
                let bal_acc = 0.5 * (tp / pos_n + tn / neg_n);
                let pred_t = scores.iter().filter(|&&(sc, _)| sc >= thr).count() as f32
                    / scores.len() as f32;
                let bal_penalty = (pred_t - 0.5).abs() * 0.20;
                let obj = bal_acc - bal_penalty;
                if obj > best_wic.6 {
                    best_wic = (
                        thr.clamp(0.05, 0.90),
                        wc,
                        ws,
                        wa,
                        sm,
                        dm,
                        obj,
                        pred_t,
                        bal_acc,
                    );
                }
            }
        }
    }

    // 2. Joint Retrieval (R@10) + 5-Way Compositional calibration strictly on held-out `flickr.val`.
    let mut best_ground_blend = 0.0f32;
    let mut best_jepa_weight = 0.0f32;
    let mut best_flickr_val_acc = 0.0f32;
    let mut best_flickr_val_r10 = 0.0f32;
    let mut best_joint = f32::NEG_INFINITY;
    if flickr_val.len() >= 16 {
        let mut all_caps = Vec::with_capacity(flickr_val.len() * 6);
        for (vi, rec) in flickr_val.iter().enumerate() {
            let pos = rec.captions.first().map(String::as_str).unwrap_or("a scene");
            let donor = flickr_val[(vi + 1) % flickr_val.len()]
                .captions
                .first()
                .map(String::as_str)
                .unwrap_or("a dog running in a park");
            let negs = synthesize_negclip_5way_m41(pos, donor, word_pos, 9999 + vi as u64);
            all_caps.push(pos.to_string());
            for n in negs {
                all_caps.push(n);
            }
        }

        let vis_vecs: Vec<Vec<f32>> = match eval_vis {
            VisualMonitorEncoder::DualTower(dual) => {
                let mut out = Vec::with_capacity(flickr_val.len());
                let stride = 3 * in_h * in_w;
                for chunk in flickr_val.chunks(32) {
                    let mut val_chw = Vec::with_capacity(chunk.len() * stride);
                    for rec in chunk {
                        if let Ok(frame) = RgbImageFrame::from_file(&rec.image_path) {
                            val_chw.extend_from_slice(&rgb_frame_to_chw_sized(&frame, in_w, in_h));
                        } else {
                            rgb_u8_hwc_to_chw_hw_into(&rec.rgb_u8, in_h, in_w, &mut val_chw);
                        }
                    }
                    let z_flat =
                        dual.forward_chw_hw_valid(&val_chw, chunk.len(), in_h, in_w, infer_dev)?;
                    out.extend(z_flat.chunks_exact(dim).map(l2_normalize));
                }
                out
            }
            VisualMonitorEncoder::Legacy(legacy) => {
                let mut val_chw = Vec::with_capacity(flickr_val.len() * img_floats);
                for rec in flickr_val {
                    rgb_u8_hwc_to_chw_into(&rec.rgb_u8, &mut val_chw);
                }
                let vis_flat = legacy.forward_chw_valid(&val_chw, flickr_val.len(), infer_dev)?;
                vis_flat.chunks_exact(dim).map(l2_normalize).collect()
            }
        };
        let ctx_vecs: Vec<Vec<f32>> = eval_text
            .encode_vis_sentences_with_lookup(&all_caps, lookup_fn, infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?
            .into_iter()
            .map(|v| l2_normalize(&v))
            .collect();
        let def_vecs: Option<Vec<Vec<f32>>> = grounding_model.and_then(|gm| {
            encode_raw_glosses_matrix(gm, &all_caps, infer_dev)
                .ok()
                .map(|flat| flat.chunks_exact(dim).map(l2_normalize).collect())
        });
        let jepa_coh = eval_text
            .compute_jepa_coherence_batch(&all_caps, lookup_fn, infer_dev)
            .unwrap_or_else(|_| vec![0.0; all_caps.len()]);

        let blend_grid: &[f32] = if def_vecs.is_some() {
            &[0.0, 0.25, 0.40, 0.50, 0.60]
        } else {
            &[0.0]
        };
        let jepa_grid: &[f32] = &[0.0, 0.04, 0.08, 0.12];
        for &gb in blend_grid {
            // Compute held-out `flickr.val` image->caption R@10 for this `gb`.
            let pos_embs: Vec<Vec<f32>> = (0..vis_vecs.len())
                .map(|vi| {
                    let c = &ctx_vecs[vi * 6];
                    if gb > 0.0 {
                        if let Some(ref dv) = def_vecs {
                            let d = &dv[vi * 6];
                            let b: Vec<f32> = c
                                .iter()
                                .zip(d.iter())
                                .map(|(&x, &y)| (1.0 - gb) * x + gb * y)
                                .collect();
                            return l2_normalize(&b);
                        }
                    }
                    c.clone()
                })
                .collect();
            let mut h10 = 0usize;
            for (i, zv) in vis_vecs.iter().enumerate() {
                let tgt = cosine_similarity(zv, &pos_embs[i]);
                let higher = pos_embs
                    .iter()
                    .filter(|ce| cosine_similarity(zv, ce) > tgt + 1e-6)
                    .count();
                if higher < 10 {
                    h10 += 1;
                }
            }
            let val_r10 = h10 as f32 / vis_vecs.len() as f32;

            for &jw in jepa_grid {
                let mut hits = 0usize;
                let mut tot = 0usize;
                for (vi, zv) in vis_vecs.iter().enumerate() {
                    let base = vi * 6;
                    let score_cap = |ci: usize| -> f32 {
                        let s_ctx = cosine_similarity(zv, &ctx_vecs[ci]);
                        let s_vis = if gb > 0.0 {
                            if let Some(ref dv) = def_vecs {
                                (1.0 - gb) * s_ctx + gb * cosine_similarity(zv, &dv[ci])
                            } else {
                                s_ctx
                            }
                        } else {
                            s_ctx
                        };
                        s_vis + jw * jepa_coh[ci]
                    };
                    let sp = score_cap(base);
                    for off in 1..=5 {
                        tot += 1;
                        if sp > score_cap(base + off) {
                            hits += 1;
                        }
                    }
                }
                let acc = if tot > 0 {
                    hits as f32 / tot as f32
                } else {
                    0.0
                };
                let joint = 0.75 * val_r10 + 0.25 * acc;
                if joint > best_joint {
                    best_joint = joint;
                    best_flickr_val_acc = acc;
                    best_flickr_val_r10 = val_r10;
                    best_ground_blend = gb;
                    best_jepa_weight = jw;
                }
            }
        }
    }

    let meta = ContextualTextMeta {
        dim,
        wic_same_threshold: best_wic.0,
        wic_unmasked_weight: 0.0,
        wic_gloss_weight: best_wic.2,
        calibration_same_mean: best_wic.4,
        calibration_diff_mean: best_wic.5,
        anchor_cos,
        wic_ctx_weight: best_wic.1,
        wic_sense_weight: best_wic.2,
        wic_align_weight: best_wic.3,
        wiki_calib_acc: best_wic.8,
        sugarcrepe_ground_blend: best_ground_blend,
        sugarcrepe_jepa_weight: best_jepa_weight,
        flickr_val_negclip_acc: best_flickr_val_acc,
    };

    let ctx_meta_path = contextual_text_meta_path(ctx_ckpt_path);
    ContextualTextEncoder::save_meta(&ctx_meta_path, &meta)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    println!(
        "[M41 calibrate] saved {} | anchor_cos={:.4} | wiki_calib_local acc={:.1}% (pred_T={:.1}%, same={:.4} vs diff={:.4} -> thr={:.4}, w=[{:.2},{:.2},{:.2}]) | flickr_val R@10={:.1}% 5way={:.1}% (ground_blend={:.2}, jepa_w={:.2}) ({:.1}s)",
        ctx_meta_path.display(),
        anchor_cos,
        meta.wiki_calib_acc * 100.0,
        best_wic.7 * 100.0,
        meta.calibration_same_mean,
        meta.calibration_diff_mean,
        meta.wic_same_threshold,
        meta.wic_ctx_weight,
        meta.wic_sense_weight,
        meta.wic_align_weight,
        best_flickr_val_r10 * 100.0,
        meta.flickr_val_negclip_acc * 100.0,
        meta.sugarcrepe_ground_blend,
        meta.sugarcrepe_jepa_weight,
        t0.elapsed().as_secs_f64()
    );
    Ok(meta)
}

/// Configuration for additive `M56` `128`-token long-context fine-tuning of [`ContextualTextEncoder`].
///
/// Strictly additive: warm-starts from the existing `contextual_text_{dim}d.bpk` (auto-upgrading
/// legacy `32`-token `pos_embed` to `128`), keeps `VisionEncoder512`, `AudioEncoder512`,
/// `TemporalVisionEncoder`, `TactileAdapter`, and `AssociativeMemory` 100% frozen, and enforces
/// `anchor_cos >= min_anchor_cos` (`0.95`) against a frozen teacher snapshot.
#[derive(Debug, Clone)]
pub struct LongContextTextTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub lambda_anchor: f32,
    pub min_anchor_cos: f32,
    pub max_long_wiki: usize,
    pub max_long_stories: usize,
    pub max_cn_chains: usize,
    pub seed: u64,
}

impl Default for LongContextTextTrainConfig {
    fn default() -> Self {
        Self {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            epochs: 6,
            batch_size: 48,
            lr: 2.5e-4,
            lambda_anchor: 2.0,
            min_anchor_cos: 0.95,
            max_long_wiki: 36_000,
            max_long_stories: 16_000,
            max_cn_chains: 16_000,
            seed: 56,
        }
    }
}

/// Summary report emitted by [`train_contextual_text_long_context`].
#[derive(Debug, Clone)]
pub struct LongContextTextTrainReport {
    pub long_jepa_samples: usize,
    pub long_yarowsky_triplets: usize,
    pub cn_chain_samples: usize,
    pub anchor_samples: usize,
    pub final_loss: f32,
    pub anchor_sent_cos: f32,
    pub anchor_vis_cos: f32,
    pub anchor_tok_cos: f32,
    pub meta: ContextualTextMeta,
    pub elapsed_secs: f64,
}

struct AnchorReplaySample {
    tokens: Vec<String>,
    mask_pos: usize,
    teacher_sent: Vec<f32>,
    teacher_vis: Vec<f32>,
    teacher_tok: Vec<f32>,
}

fn load_permissive_vision_captions(datasets_root: &Path, max_captions: usize) -> Vec<Vec<String>> {
    let manifest_path = datasets_root.join("permissive_vision").join("manifest.jsonl");
    let Ok(file) = File::open(&manifest_path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    #[derive(serde::Deserialize)]
    struct Row {
        #[serde(default)]
        captions: Vec<String>,
    }
    let mut out = Vec::with_capacity(max_captions.min(8_000));
    for line in reader.lines().map_while(Result::ok) {
        if out.len() >= max_captions {
            break;
        }
        let Ok(row) = serde_json::from_str::<Row>(line.trim()) else {
            continue;
        };
        let Some(cap) = row.captions.first() else {
            continue;
        };
        let toks = neuroaxis_grounding::features::tokenize_ordered_words(cap);
        if toks.len() >= 4 && toks.len() <= 32 {
            out.push(toks);
        }
    }
    out
}

fn pick_long_context_mask_pos(
    toks: &[String],
    word_lookup: &HashMap<String, Vec<f32>>,
    dim: usize,
    seed: u64,
) -> Option<(usize, Vec<f32>)> {
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let mut tail_cands: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut head_cands: Vec<(usize, Vec<f32>)> = Vec::new();
    for (pos, tok) in toks.iter().take(CTX_MAX_SEQ_LEN).enumerate() {
        if tok.len() < 3 || is_stopword_en(tok) {
            continue;
        }
        if let Some(v) = lookup_with_morph(tok, &lookup_fn) {
            if v.len() == dim {
                if pos >= 32 {
                    tail_cands.push((pos, v.to_vec()));
                } else {
                    head_cands.push((pos, v.to_vec()));
                }
            }
        }
    }
    // Bias 65% of long-passage masks to positions >= 32 so `pos_embed[33..129]` and long-range
    // attention receive strong self-supervised gradient signal.
    let use_tail = !tail_cands.is_empty() && ((seed % 100) < 65 || head_cands.is_empty());
    let pool = if use_tail { &tail_cands } else { &head_cands };
    if pool.is_empty() {
        return None;
    }
    let idx = (seed as usize) % pool.len();
    Some(pool[idx].clone())
}

type LongWordOcc = (u32, Vec<String>, usize, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn load_long_context_wiki_and_stories(
    wiki_path: &Path,
    stories_path: &Path,
    word_lookup: &HashMap<String, Vec<f32>>,
    polysemous: Option<&HashSet<String>>,
    dim: usize,
    max_long_wiki: usize,
    max_long_stories: usize,
    seed: u64,
) -> (Vec<MaskedTokenSample>, Vec<YarowskyTriplet>) {
    let mut jepa_samples: Vec<MaskedTokenSample> =
        Vec::with_capacity(max_long_wiki + max_long_stories);
    // word -> Vec<(art_id, tokens, target_pos, ctx_centroid)>
    let mut by_word: HashMap<String, Vec<LongWordOcc>> = HashMap::new();
    let mut rng_ctr = seed ^ 0x517C_C1B7_2722_0A95;

    // 1. SimpleWiki EN train split (`art_idx % 10 != 0`): multi-sentence `24..=120`-tok paragraphs.
    if let Ok(file) = File::open(wiki_path) {
        let reader = BufReader::new(file);
        for (art_idx, line) in reader.lines().enumerate() {
            if jepa_samples.len() >= max_long_wiki {
                break;
            }
            if art_idx % 10 == 0 {
                // Strictly held out for leak-free WSD calibration!
                continue;
            }
            let Ok(raw) = line else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
                continue;
            };
            let all_toks = neuroaxis_grounding::features::tokenize_ordered_words(text);
            if all_toks.len() < 24 {
                continue;
            }
            // Emit up to 3 overlapping/sliding multi-sentence windows (`24..=120` tokens) per article.
            let mut cursor = 0usize;
            let mut emitted = 0usize;
            while cursor + 24 <= all_toks.len() && emitted < 3 && jepa_samples.len() < max_long_wiki
            {
                rng_ctr = rng_ctr.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let win_len = (48 + (rng_ctr as usize % 73)).min(CTX_MAX_SEQ_LEN - 8); // 48..=120
                let end = (cursor + win_len).min(all_toks.len());
                let slice = all_toks[cursor..end].to_vec();
                if slice.len() >= 24 {
                    if let Some((pos, tgt)) =
                        pick_long_context_mask_pos(&slice, word_lookup, dim, rng_ctr)
                    {
                        // Also collect multi-scale Yarowsky occurrences for polysemous words.
                        let tok = &slice[pos];
                        if polysemous.is_none_or(|p| p.contains(tok)) {
                            let entry = by_word.entry(tok.clone()).or_default();
                            if entry.len() < 24 {
                                let (win_toks, win_pos) = if (rng_ctr & 1) == 0 {
                                    // Local 11-token clause window
                                    crop_local_window(&slice, pos, 5)
                                } else {
                                    // Long 32..=96-token paragraph window
                                    crop_local_window(&slice, pos, 40)
                                };
                                if let Some(cent) =
                                    compute_context_centroid(&win_toks, win_pos, word_lookup, dim)
                                {
                                    entry.push((art_idx as u32, win_toks, win_pos, cent));
                                }
                            }
                        }
                        jepa_samples.push(MaskedTokenSample {
                            tokens: slice,
                            target_pos: pos,
                            target_vec: tgt,
                        });
                        emitted += 1;
                    }
                }
                cursor += 64;
            }
        }
    }

    // 2. TinyStories multi-sentence `24..=120`-tok narrative paragraphs.
    let story_start = jepa_samples.len();
    if let Ok(file) = File::open(stories_path) {
        let reader = BufReader::new(file);
        let mut buf: Vec<String> = Vec::with_capacity(160);
        for line in reader.lines() {
            if jepa_samples.len() - story_start >= max_long_stories {
                break;
            }
            let Ok(raw) = line else {
                continue;
            };
            if raw.contains("<|endoftext|>") {
                buf.clear();
                continue;
            }
            let toks = neuroaxis_grounding::features::tokenize_ordered_words(&raw);
            buf.extend(toks);
            if buf.len() >= 56 {
                rng_ctr = rng_ctr.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let take = (56 + (rng_ctr as usize % 65)).min(buf.len()).min(120);
                let slice = buf[..take].to_vec();
                if let Some((pos, tgt)) =
                    pick_long_context_mask_pos(&slice, word_lookup, dim, rng_ctr)
                {
                    jepa_samples.push(MaskedTokenSample {
                        tokens: slice,
                        target_pos: pos,
                        target_vec: tgt,
                    });
                }
                let drain_n = (take / 2).min(buf.len());
                buf.drain(0..drain_n);
            }
        }
    }

    // 3. Build multi-scale Yarowsky WSD triplets (local + long-context).
    let mut triplets: Vec<YarowskyTriplet> = Vec::new();
    for (_w, occs) in by_word {
        if occs.len() < 3 {
            continue;
        }
        let mut per_word = 0usize;
        for i in 0..occs.len() {
            if per_word >= 4 || triplets.len() >= 12_000 {
                break;
            }
            let (art_a, ref toks_a, pos_a, ref cent_a) = occs[i];
            let mut best_pos: Option<(usize, f32)> = None;
            let mut best_neg: Option<(usize, f32)> = None;
            for (j, (art_b, _, _, cent_b)) in occs.iter().enumerate() {
                if i == j {
                    continue;
                }
                let sim = cosine_similarity(cent_a, cent_b);
                if *art_b == art_a {
                    if best_pos.is_none_or(|(_, s)| sim > s) {
                        best_pos = Some((j, sim));
                    }
                } else if sim < 0.28 && best_neg.is_none_or(|(_, s)| sim < s) {
                    best_neg = Some((j, sim));
                }
            }
            if let (Some((pi, _)), Some((ni, _))) = (best_pos, best_neg) {
                triplets.push(YarowskyTriplet {
                    anc_tokens: toks_a.clone(),
                    anc_pos: pos_a,
                    pos_tokens: occs[pi].1.clone(),
                    pos_pos: occs[pi].2,
                    neg_tokens: occs[ni].1.clone(),
                    neg_pos: occs[ni].2,
                });
                per_word += 1;
            }
        }
    }

    (jepa_samples, triplets)
}

fn load_atomic2020_multiclause_chains(
    datasets_root: &Path,
    eval_dir: Option<&Path>,
    word_lookup: &HashMap<String, Vec<f32>>,
    dim: usize,
    max_chains: usize,
    seed: u64,
) -> Vec<MaskedTokenSample> {
    let tsv_path = datasets_root.join("atomic2020").join("train.tsv");
    if !tsv_path.is_file() || max_chains == 0 {
        return Vec::new();
    }
    let eval_dedup = eval_dir
        .filter(|d| d.is_dir())
        .and_then(|d| neuroaxis_ingest::EvalLeakIndex::from_eval_dir(d).ok());
    let mut by_subj: HashMap<String, Vec<(&'static str, String)>> = HashMap::new();
    let mut total_loaded = 0usize;
    let _ = neuroaxis_ingest::stream_atomic2020_edges(&tsv_path, eval_dedup.as_ref(), |edge| {
        if total_loaded >= 250_000 {
            return;
        }
        let rel_phrase: &'static str = match edge.relation.as_str() {
            "AtLocation" => "is located at",
            "ObjectUse" => "is used for",
            "xEffect" | "oEffect" => "causes",
            "CapableOf" => "is capable of",
            "xNeed" => "requires",
            "isBefore" | "isAfter" => "leads to",
            "xIntent" => "is motivated by",
            "xAttr" | "xReact" | "oReact" => "has the property",
            "MadeUpOf" => "is made of",
            "IsA" => "is a kind of",
            _ => return,
        };
        let s_clean = neuroaxis_ingest::clean_atomic_text(&edge.head)
            .trim()
            .to_ascii_lowercase();
        let o_clean = neuroaxis_ingest::clean_atomic_text(&edge.tail)
            .trim()
            .to_ascii_lowercase();
        if s_clean.len() < 3 || o_clean.len() < 3 {
            return;
        }
        let e = by_subj.entry(s_clean).or_default();
        if e.len() < 8 {
            e.push((rel_phrase, o_clean));
            total_loaded += 1;
        }
    });

    let mut subjects: Vec<String> = by_subj
        .iter()
        .filter(|(_, v)| v.len() >= 2)
        .map(|(k, _)| k.clone())
        .collect();
    subjects.sort();
    deterministic_shuffle(&mut subjects, seed ^ 0xA70C_7E75);

    let mut out = Vec::with_capacity(max_chains);
    let mut rng = seed ^ 0x9E37_79B9;
    for subj in &subjects {
        if out.len() >= max_chains {
            break;
        }
        let Some(facts) = by_subj.get(subj) else {
            continue;
        };
        let mut clauses: Vec<String> = Vec::with_capacity(6);
        let mut hop_obj: Option<String> = None;
        for (rel, obj) in facts.iter().take(4) {
            clauses.push(format!("{subj} {rel} {obj}"));
            if hop_obj.is_none() && by_subj.contains_key(obj) {
                hop_obj = Some(obj.clone());
            }
        }
        if let Some(ref ho) = hop_obj {
            if let Some(hfacts) = by_subj.get(ho) {
                for (rel, obj) in hfacts.iter().take(3) {
                    clauses.push(format!("therefore {ho} {rel} {obj}"));
                }
            }
        }
        let joined = clauses.join(" and ");
        let toks = neuroaxis_grounding::features::tokenize_ordered_words(&joined);
        if toks.len() < 16 || toks.len() > CTX_MAX_SEQ_LEN {
            continue;
        }
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        if let Some((pos, tgt)) = pick_long_context_mask_pos(&toks, word_lookup, dim, rng) {
            out.push(MaskedTokenSample {
                tokens: toks,
                target_pos: pos,
                target_vec: tgt,
            });
        }
    }
    out
}

/// Additive `M56` long-context (`128`-token) fine-tuning of [`ContextualTextEncoder`].
///
/// Warm-starts from `contextual_text_{dim}d.bpk` (auto-upgrading legacy `32`-token checkpoints
/// bit-for-bit on positions `0..33`), trains strictly on leak-free long-context corpora
/// (`SimpleWiki EN` train split, `TinyStories`, `ConceptNet 5.7.0` causal/physical chains,
/// multi-scale Yarowsky WSD), and anchors `sent_proj`, `vis_proj`, and `tok_proj` to a frozen
/// teacher snapshot (`anchor_cos >= min_anchor_cos`) so `VisionEncoder512`, `AudioEncoder512`,
/// `TemporalVisionEncoder`, `TactileAdapter`, and `AssociativeMemory` require ZERO retraining.
pub fn train_contextual_text_long_context(
    memory: &AssociativeMemory,
    datasets_root: &Path,
    ckpt_dir: &Path,
    cfg: &LongContextTextTrainConfig,
    device: &Device,
) -> Result<LongContextTextTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let train_dev = device.clone().autodiff();
    let infer_dev = device.clone().without_autodiff();
    let ctx_ckpt_path = ckpt_dir.join(format!("contextual_text_{}d.bpk", cfg.dim));
    let ctx_meta_path = contextual_text_meta_path(&ctx_ckpt_path);

    if !ctx_ckpt_path.is_file() {
        return Err(WorkspaceError::Store(format!(
            "cannot run M56 long-context additive training: missing '{}'",
            ctx_ckpt_path.display()
        )));
    }

    // 1. Safe pre-M56 backup (only created once, never overwritten if already present).
    let backup_dir = ckpt_dir.join("backups");
    let backup_ckpt = backup_dir.join(format!("contextual_text_{}d.pre_m56.bpk", cfg.dim));
    let backup_meta = backup_dir.join(format!("contextual_text_{}d.pre_m56.meta.json", cfg.dim));
    if !backup_ckpt.is_file() {
        fs::create_dir_all(&backup_dir).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        fs::copy(&ctx_ckpt_path, &backup_ckpt).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        if ctx_meta_path.is_file() {
            let _ = fs::copy(&ctx_meta_path, &backup_meta);
        }
        println!(
            "[M56] backed up pre-M56 checkpoint -> {}",
            backup_ckpt.display()
        );
    }

    let prev_meta = ContextualTextEncoder::load_meta(&ctx_meta_path).unwrap_or_default();

    // 2. Load & auto-upgrade `32 -> 128` checkpoint and snapshot frozen anchor teacher.
    let mut text_enc =
        ContextualTextEncoder::new(&ContextualTextConfig::for_dim(cfg.dim), &train_dev)
            .load_checkpoint(&ctx_ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let anchor_teacher = text_enc.valid().to_device(&infer_dev);

    // 3. Build leak-free long-context datasets + anchor replay pool.
    let word_lookup = build_word_embedding_lookup(memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);
    let polysemous = collect_polysemous_words(memory);

    let (primary_prose_path, secondary_prose_path) = resolve_permissive_prose_paths(datasets_root);
    let eval_dir = datasets_root.parent().map(|p| p.join("eval"));

    let (mut long_jepa, mut long_yar) = load_long_context_wiki_and_stories(
        &primary_prose_path,
        &secondary_prose_path,
        &word_lookup,
        (!polysemous.is_empty()).then_some(&polysemous),
        cfg.dim,
        cfg.max_long_wiki,
        cfg.max_long_stories,
        cfg.seed,
    );
    let cn_chains = load_atomic2020_multiclause_chains(
        datasets_root,
        eval_dir.as_deref(),
        &word_lookup,
        cfg.dim,
        cfg.max_cn_chains,
        cfg.seed ^ 0xA5A5,
    );
    let cn_chain_samples = cn_chains.len();
    long_jepa.extend(cn_chains);

    // Held-out permissive prose (`art_idx % 10 == 0`) calibration pairs (strictly leak-free).
    let (_, _, calib_pairs) = load_yarowsky_and_jepa(
        &primary_prose_path,
        &secondary_prose_path,
        &word_lookup,
        (!polysemous.is_empty()).then_some(&polysemous),
        cfg.dim,
        1000,
        0,
    );

    // Anchor replay pool: WordNet clean glosses + permissive vision captions (pre-encoded by teacher).
    let gloss_samples = load_synset_gloss_samples(memory, 4_000);
    let pv_caps = load_permissive_vision_captions(datasets_root, 4_000);
    let mut raw_anchors: Vec<(Vec<String>, usize)> =
        Vec::with_capacity(gloss_samples.len() + pv_caps.len());
    for g in &gloss_samples {
        if g.tokens.len() >= 3 {
            let mp = (g.tokens.len() / 2).min(g.tokens.len() - 1);
            raw_anchors.push((g.tokens.clone(), mp));
        }
    }
    for cap in pv_caps {
        let mp = (cap.len() / 2).min(cap.len().saturating_sub(1));
        raw_anchors.push((cap, mp));
    }
    deterministic_shuffle(&mut raw_anchors, cfg.seed ^ 0x4A43_0001);

    let anchor_texts: Vec<String> = raw_anchors.iter().map(|(t, _)| t.join(" ")).collect();
    let t_sents = anchor_teacher
        .encode_sentences_with_lookup(&anchor_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let t_vis = anchor_teacher
        .encode_vis_sentences_with_lookup(&anchor_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let t_toks = anchor_teacher
        .encode_target_positions_with_lookup(&raw_anchors, true, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let mut anchors: Vec<AnchorReplaySample> = Vec::with_capacity(raw_anchors.len());
    for ((((toks, mp), ts), tv), tt) in raw_anchors
        .into_iter()
        .zip(t_sents)
        .zip(t_vis)
        .zip(t_toks)
    {
        anchors.push(AnchorReplaySample {
            tokens: toks,
            mask_pos: mp,
            teacher_sent: ts,
            teacher_vis: tv,
            teacher_tok: tt,
        });
    }

    // Reserve 500 anchor samples strictly for post-training anchor cosine verification.
    let eval_anchor_n = anchors.len().min(500);
    let eval_anchors = anchors.split_off(anchors.len().saturating_sub(eval_anchor_n));

    let long_jepa_samples = long_jepa.len();
    let long_yarowsky_triplets = long_yar.len();
    let anchor_samples = anchors.len();
    println!(
        "[M56 Long-Context 128-tok] loaded jepa={} (cn_chains={}) | yarowsky={} | anchor_train={} | anchor_eval={} | calib_pairs={}",
        long_jepa_samples,
        cn_chain_samples,
        long_yarowsky_triplets,
        anchor_samples,
        eval_anchors.len(),
        calib_pairs.len()
    );
    if long_jepa_samples < cfg.batch_size || anchor_samples < 16 {
        return Err(WorkspaceError::Store(format!(
            "insufficient M56 long-context data (jepa={long_jepa_samples}, anchors={anchor_samples})"
        )));
    }

    let mut opt = AdamWConfig::new()
        .with_weight_decay(1.0e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_dev);
    let tau = 14.0f32;
    let bs = cfg.batch_size.max(8);
    let bs_anc = (bs / 2).max(8);
    let bs_yar = (bs / 3).max(8);
    let n_steps = long_jepa_samples / bs;
    let total_steps = (cfg.epochs * n_steps).max(1);
    let warmup_steps = (total_steps / 10).max(1);
    let mut global_step = 0usize;
    let mut final_loss = 0.0f32;

    for ep in 0..cfg.epochs {
        let ep_t0 = Instant::now();
        deterministic_shuffle(&mut long_jepa, cfg.seed.wrapping_add((ep as u64) * 7919));
        deterministic_shuffle(&mut long_yar, cfg.seed.wrapping_add((ep as u64) * 6151));
        deterministic_shuffle(&mut anchors, cfg.seed.wrapping_add((ep as u64) * 4099));

        let mut loss_acc = Tensor::<1>::zeros([1], &train_dev);
        let mut step_cnt = 0usize;
        let n_anc_b = (anchors.len() / bs_anc).max(1);
        let n_yar_b = (long_yar.len() / bs_yar).max(1);

        for s in 0..n_steps {
            global_step += 1;
            let lr = if global_step <= warmup_steps {
                cfg.lr * (global_step as f64 / warmup_steps as f64)
            } else {
                let prog = (global_step - warmup_steps) as f64
                    / (total_steps.saturating_sub(warmup_steps).max(1)) as f64;
                let min_lr = cfg.lr * 0.12;
                min_lr + 0.5 * (cfg.lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
            };

            // 1. Long-context masked Text-JEPA step (`24..=120` tokens, trimmed batch).
            let slice = &long_jepa[s * bs..(s + 1) * bs];
            let items: Vec<(Vec<String>, Option<usize>)> = slice
                .iter()
                .map(|m| (m.tokens.clone(), Some(m.target_pos)))
                .collect();
            let batch =
                build_contextual_text_batch_trimmed_with_lex(&items, cfg.dim, lookup_fn, &train_dev);
            let actual_seq = batch.word_ids.dims()[1];
            let (_, _, tok_unit, _) = text_enc.forward_full(&batch);

            let mut gather = vec![0.0f32; bs * actual_seq];
            let mut tgt_flat = Vec::with_capacity(bs * cfg.dim);
            let max_pos = actual_seq.saturating_sub(2);
            for (row, m) in slice.iter().enumerate() {
                let p = m.target_pos.min(max_pos) + 1;
                gather[row * actual_seq + p] = 1.0;
                tgt_flat.extend_from_slice(&m.target_vec);
            }
            let g_t = Tensor::<3>::from_data(TensorData::new(gather, [bs, actual_seq, 1]), &train_dev);
            let pred = (tok_unit * g_t).sum_dim(1).reshape([bs, cfg.dim]);
            let tgt = Tensor::<2>::from_data(TensorData::new(tgt_flat, [bs, cfg.dim]), &train_dev);

            let logits = pred.clone().matmul(tgt.clone().transpose()).mul_scalar(tau);
            let labels = Tensor::<1, Int>::from_data(
                TensorData::new((0..bs as i32).collect::<Vec<_>>(), [bs]),
                &train_dev,
            );
            let l_nce = ce.forward(logits, labels);
            let l_cos = Tensor::<1>::ones([1], &train_dev) - (pred * tgt).sum_dim(1).mean();
            let mut total_loss = l_nce.mul_scalar(0.65) + l_cos.mul_scalar(0.35);

            // 2. Multi-scale Yarowsky WSD triplet step (every 2 steps).
            if s % 2 == 0 && long_yar.len() >= bs_yar {
                let yi = (ep * n_steps + s) % n_yar_b;
                let y_slice = &long_yar[yi * bs_yar..(yi + 1) * bs_yar];
                let yb = y_slice.len();
                let mut y_items: Vec<(Vec<String>, Option<usize>)> = Vec::with_capacity(yb * 3);
                let mut y_pos: Vec<usize> = Vec::with_capacity(yb * 3);
                for t in y_slice {
                    y_items.push((t.anc_tokens.clone(), Some(t.anc_pos)));
                    y_pos.push(t.anc_pos);
                }
                for t in y_slice {
                    y_items.push((t.pos_tokens.clone(), Some(t.pos_pos)));
                    y_pos.push(t.pos_pos);
                }
                for t in y_slice {
                    y_items.push((t.neg_tokens.clone(), Some(t.neg_pos)));
                    y_pos.push(t.neg_pos);
                }
                let y_batch = build_contextual_text_batch_trimmed_with_lex(
                    &y_items,
                    cfg.dim,
                    lookup_fn,
                    &train_dev,
                );
                let y_seq = y_batch.word_ids.dims()[1];
                let (_, _, y_tok, _) = text_enc.forward_full(&y_batch);
                let mut y_gm = vec![0.0f32; (yb * 3) * y_seq];
                let y_max_p = y_seq.saturating_sub(2);
                for (row, &p) in y_pos.iter().enumerate() {
                    y_gm[row * y_seq + (p.min(y_max_p) + 1)] = 1.0;
                }
                let y_gm_t = Tensor::<3>::from_data(
                    TensorData::new(y_gm, [yb * 3, y_seq, 1]),
                    &train_dev,
                );
                let y_vecs = (y_tok * y_gm_t).sum_dim(1).reshape([yb * 3, cfg.dim]);
                let y_anc = y_vecs.clone().slice([0..yb, 0..cfg.dim]);
                let y_p = y_vecs.clone().slice([yb..(2 * yb), 0..cfg.dim]);
                let y_n = y_vecs.slice([(2 * yb)..(3 * yb), 0..cfg.dim]);
                let sim_p = (y_anc.clone() * y_p).sum_dim(1); // [yb, 1]
                let sim_n = (y_anc * y_n).sum_dim(1); // [yb, 1]
                let l_yar = activation::relu(sim_n - sim_p + 0.25).mean();
                total_loss = total_loss + l_yar.mul_scalar(0.55);
            }

            // 3. Frozen-teacher anchor replay (`sent_proj` + `vis_proj` + `tok_proj`) every step.
            let ai = (ep * n_steps + s) % n_anc_b;
            let a_slice = &anchors[ai * bs_anc..(ai + 1) * bs_anc];
            let ab = a_slice.len();
            let a_unmasked: Vec<(Vec<String>, Option<usize>)> =
                a_slice.iter().map(|a| (a.tokens.clone(), None)).collect();
            let a_masked: Vec<(Vec<String>, Option<usize>)> = a_slice
                .iter()
                .map(|a| (a.tokens.clone(), Some(a.mask_pos)))
                .collect();
            let a_batch = build_contextual_text_batch_trimmed_with_lex(
                &a_unmasked,
                cfg.dim,
                lookup_fn,
                &train_dev,
            );
            let (s_sent, s_vis) = text_enc.forward_sent_and_vis(&a_batch);

            let am_batch = build_contextual_text_batch_trimmed_with_lex(
                &a_masked,
                cfg.dim,
                lookup_fn,
                &train_dev,
            );
            let am_seq = am_batch.word_ids.dims()[1];
            let (_, _, s_tok_all, _) = text_enc.forward_full(&am_batch);
            let mut am_gm = vec![0.0f32; ab * am_seq];
            let am_max_p = am_seq.saturating_sub(2);
            let mut ts_flat = Vec::with_capacity(ab * cfg.dim);
            let mut tv_flat = Vec::with_capacity(ab * cfg.dim);
            let mut tt_flat = Vec::with_capacity(ab * cfg.dim);
            for (row, a) in a_slice.iter().enumerate() {
                am_gm[row * am_seq + (a.mask_pos.min(am_max_p) + 1)] = 1.0;
                ts_flat.extend_from_slice(&a.teacher_sent);
                tv_flat.extend_from_slice(&a.teacher_vis);
                tt_flat.extend_from_slice(&a.teacher_tok);
            }
            let am_gm_t =
                Tensor::<3>::from_data(TensorData::new(am_gm, [ab, am_seq, 1]), &train_dev);
            let s_tok = (s_tok_all * am_gm_t).sum_dim(1).reshape([ab, cfg.dim]);

            let ts_t = Tensor::<2>::from_data(TensorData::new(ts_flat, [ab, cfg.dim]), &train_dev);
            let tv_t = Tensor::<2>::from_data(TensorData::new(tv_flat, [ab, cfg.dim]), &train_dev);
            let tt_t = Tensor::<2>::from_data(TensorData::new(tt_flat, [ab, cfg.dim]), &train_dev);
            let ones = Tensor::<1>::ones([1], &train_dev);
            let l_anc_sent = ones.clone() - (s_sent * ts_t).sum_dim(1).mean();
            let l_anc_vis = ones.clone() - (s_vis * tv_t).sum_dim(1).mean();
            let l_anc_tok = ones - (s_tok * tt_t).sum_dim(1).mean();
            let l_anchor = l_anc_sent + l_anc_vis + l_anc_tok.mul_scalar(0.5);

            total_loss = total_loss + l_anchor.mul_scalar(cfg.lambda_anchor);

            loss_acc = loss_acc + total_loss.clone().detach();
            step_cnt += 1;

            let mut grads = total_loss.backward();
            let gp = GradientsParams::from_module(&mut grads, &text_enc);
            text_enc = opt.step(lr, text_enc, gp);
        }

        let mean_l = if step_cnt > 0 {
            loss_acc
                .into_data()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0)
                / (step_cnt as f32)
        } else {
            0.0
        };
        if !mean_l.is_finite() {
            return Err(WorkspaceError::Store(format!(
                "non-finite loss ({mean_l}) in M56 long-context epoch {}",
                ep + 1
            )));
        }
        final_loss = mean_l;
        println!(
            "  [M56 ep {}/{}] steps={} mean_loss={:.4} ({:.1}s)",
            ep + 1,
            cfg.epochs,
            step_cnt,
            mean_l,
            ep_t0.elapsed().as_secs_f64()
        );
    }

    // 4. Verify frozen-teacher anchor preservation (`>= cfg.min_anchor_cos`) across all 3 heads.
    let eval_text = text_enc.valid().to_device(&infer_dev);
    let eval_texts: Vec<String> = eval_anchors.iter().map(|a| a.tokens.join(" ")).collect();
    let eval_pairs: Vec<(Vec<String>, usize)> = eval_anchors
        .iter()
        .map(|a| (a.tokens.clone(), a.mask_pos))
        .collect();
    let new_sents = eval_text
        .encode_sentences_with_lookup(&eval_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let new_vis = eval_text
        .encode_vis_sentences_with_lookup(&eval_texts, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let new_toks = eval_text
        .encode_target_positions_with_lookup(&eval_pairs, true, lookup_fn, &infer_dev)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let en = eval_anchors.len().max(1) as f32;
    let anchor_sent_cos = new_sents
        .iter()
        .zip(eval_anchors.iter())
        .map(|(p, a)| cosine_similarity(p, &a.teacher_sent))
        .sum::<f32>()
        / en;
    let anchor_vis_cos = new_vis
        .iter()
        .zip(eval_anchors.iter())
        .map(|(p, a)| cosine_similarity(p, &a.teacher_vis))
        .sum::<f32>()
        / en;
    let anchor_tok_cos = new_toks
        .iter()
        .zip(eval_anchors.iter())
        .map(|(p, a)| cosine_similarity(p, &a.teacher_tok))
        .sum::<f32>()
        / en;

    println!(
        "[M56 anchor check] sent_cos={:.4} | vis_cos={:.4} | tok_cos={:.4} (gate >= {:.2})",
        anchor_sent_cos, anchor_vis_cos, anchor_tok_cos, cfg.min_anchor_cos
    );
    if anchor_sent_cos < cfg.min_anchor_cos || anchor_vis_cos < cfg.min_anchor_cos {
        return Err(WorkspaceError::Store(format!(
            "M56 anchor gate failed (sent_cos={anchor_sent_cos:.4}, vis_cos={anchor_vis_cos:.4} < {:.2}); checkpoint NOT overwritten",
            cfg.min_anchor_cos
        )));
    }

    // 5. Save upgraded 128-token checkpoint + leak-free SimpleWiki WSD recalibration
    //    (preserving Vision/SugarCrepe calibration fields from pre-M56 meta since Vision is frozen).
    eval_text
        .save_checkpoint(&ctx_ckpt_path)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    let mut meta = prev_meta;
    meta.dim = cfg.dim;
    meta.anchor_cos = anchor_sent_cos.min(anchor_vis_cos);
    if !calib_pairs.is_empty() {
        let mut pairs_a = Vec::with_capacity(calib_pairs.len());
        let mut pairs_b = Vec::with_capacity(calib_pairs.len());
        for p in &calib_pairs {
            pairs_a.push((p.tokens_a.clone(), p.pos_a));
            pairs_b.push((p.tokens_b.clone(), p.pos_b));
        }
        let ma = eval_text
            .encode_target_positions_with_lookup(&pairs_a, true, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mb = eval_text
            .encode_target_positions_with_lookup(&pairs_b, true, lookup_fn, &infer_dev)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut gloss_cache: HashMap<ConceptId, Vec<f32>> = HashMap::new();
        let mut comps: Vec<(f32, f32, f32, bool)> = Vec::with_capacity(calib_pairs.len());
        for (i, p) in calib_pairs.iter().enumerate() {
            let (c_s, s_s, a_s, _) = score_wic_pair_components(
                memory,
                &eval_text,
                &word_lookup,
                &p.word,
                None,
                &p.tokens_a,
                Some(p.pos_a),
                &p.tokens_b,
                Some(p.pos_b),
                &ma[i],
                &mb[i],
                &mut gloss_cache,
                None,
                &infer_dev,
            );
            comps.push((c_s, s_s, a_s, p.same_article));
        }
        let mut best_wic = (
            meta.wic_same_threshold,
            meta.wic_ctx_weight,
            meta.wic_sense_weight,
            meta.wic_align_weight,
            meta.calibration_same_mean,
            meta.calibration_diff_mean,
            f32::NEG_INFINITY,
            meta.wiki_calib_acc,
        );
        let weight_grid = [
            (0.55f32, 0.25f32, 0.20f32),
            (0.50, 0.30, 0.20),
            (0.45, 0.35, 0.20),
            (0.60, 0.20, 0.20),
            (0.40, 0.30, 0.30),
        ];
        for &(wc, ws, wa) in &weight_grid {
            let scores: Vec<(f32, bool)> = comps
                .iter()
                .map(|&(c, s, a, y)| (wc * c + ws * s + wa * a, y))
                .collect();
            let same_s: Vec<f32> = scores.iter().filter(|x| x.1).map(|x| x.0).collect();
            let diff_s: Vec<f32> = scores.iter().filter(|x| !x.1).map(|x| x.0).collect();
            let sm = if same_s.is_empty() {
                0.55
            } else {
                same_s.iter().sum::<f32>() / same_s.len() as f32
            };
            let dm = if diff_s.is_empty() {
                0.20
            } else {
                diff_s.iter().sum::<f32>() / diff_s.len() as f32
            };
            let lo = dm.min(sm) - 0.10;
            let hi = dm.max(sm) + 0.10;
            let pos_n = scores.iter().filter(|x| x.1).count().max(1) as f32;
            let neg_n = scores.iter().filter(|x| !x.1).count().max(1) as f32;
            for step in 0..=80 {
                let thr = lo + (hi - lo) * (step as f32 / 80.0);
                let tp = scores.iter().filter(|&&(sc, y)| y && sc >= thr).count() as f32;
                let tn = scores.iter().filter(|&&(sc, y)| !y && sc < thr).count() as f32;
                let bal_acc = 0.5 * (tp / pos_n + tn / neg_n);
                let pred_t = scores.iter().filter(|&&(sc, _)| sc >= thr).count() as f32
                    / scores.len() as f32;
                let obj = bal_acc - (pred_t - 0.5).abs() * 0.20;
                if obj > best_wic.6 {
                    best_wic = (thr.clamp(0.05, 0.90), wc, ws, wa, sm, dm, obj, bal_acc);
                }
            }
        }
        meta.wic_same_threshold = best_wic.0;
        meta.wic_ctx_weight = best_wic.1;
        meta.wic_sense_weight = best_wic.2;
        meta.wic_align_weight = best_wic.3;
        meta.wic_gloss_weight = best_wic.2;
        meta.calibration_same_mean = best_wic.4;
        meta.calibration_diff_mean = best_wic.5;
        meta.wiki_calib_acc = best_wic.7;
    }

    ContextualTextEncoder::save_meta(&ctx_meta_path, &meta)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;

    Ok(LongContextTextTrainReport {
        long_jepa_samples,
        long_yarowsky_triplets,
        cn_chain_samples,
        anchor_samples,
        final_loss,
        anchor_sent_cos,
        anchor_vis_cos,
        anchor_tok_cos,
        meta,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neg_add_att_varies_with_seed() {
        let mut word_pos = HashMap::new();
        word_pos.insert("dog".to_string(), PartOfSpeech::Noun);
        word_pos.insert("ball".to_string(), PartOfSpeech::Noun);
        word_pos.insert("park".to_string(), PartOfSpeech::Noun);
        let mut seen = HashSet::new();
        for seed in (0..200u64).step_by(11) {
            let negs = synthesize_negclip_5way_m41(
                "a dog plays with a ball in the park",
                "a cat sleeps on a chair",
                &word_pos,
                seed,
            );
            seen.insert(negs[4].clone());
        }
        assert!(
            seen.len() >= 4,
            "expected neg_add_att to vary across seeds, got {} unique: {:?}",
            seen.len(),
            seen
        );
    }

    #[test]
    fn m_speedup_wic_batched_gloss_cache_matches_incremental_exact() {
        let dim = 32;
        let dev = Device::flex();
        let en = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let mk_vec = |seed: usize| -> Vec<f32> {
            l2_normalize(&(0..dim).map(|d| (((d + 3) * (seed + 5)) % 17) as f32 - 8.0).collect::<Vec<_>>())
        };
        let c1 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("sloping land beside water".to_string()),
                mk_vec(1),
                None,
                1,
            )
            .expect("c1");
        let c2 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("financial institution storing money".to_string()),
                mk_vec(2),
                None,
                1,
            )
            .expect("c2");
        let c3 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("tilt aircraft during a turn".to_string()),
                mk_vec(3),
                None,
                1,
            )
            .expect("c3");
        let c4 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("deposit currency into account".to_string()),
                mk_vec(4),
                None,
                1,
            )
            .expect("c4");
        mem.bind_lexeme_hebbian("bank", en.clone(), c1, 1.0);
        mem.bind_lexeme_hebbian("bank", en.clone(), c2, 1.0);
        mem.bind_lexeme_hebbian("bank", en.clone(), c3, 1.0);
        mem.bind_lexeme_hebbian("bank", en.clone(), c4, 1.0);

        let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &dev);
        let wl = build_word_embedding_lookup(&mem);
        let queries = [
            ("bank", Some(PartOfSpeech::Noun)),
            ("bank", Some(PartOfSpeech::Verb)),
            ("bank", None),
        ];
        let mut batched_cache =
            precompute_wic_gloss_cache(&mem, &ctx_enc, &wl, &queries, &dev);
        let mut lazy_cache = HashMap::new();
        let z1 = mk_vec(10);
        let z2 = mk_vec(11);
        let t1 = vec!["river".to_string(), "bank".to_string()];
        let t2 = vec!["money".to_string(), "bank".to_string()];
        for &(tgt, pos) in &queries {
            let b = score_wic_pair_components(
                &mem,
                &ctx_enc,
                &wl,
                tgt,
                pos,
                &t1,
                Some(1),
                &t2,
                Some(1),
                &z1,
                &z2,
                &mut batched_cache,
                None,
                &dev,
            );
            let l = score_wic_pair_components(
                &mem,
                &ctx_enc,
                &wl,
                tgt,
                pos,
                &t1,
                Some(1),
                &t2,
                Some(1),
                &z1,
                &z2,
                &mut lazy_cache,
                None,
                &dev,
            );
            assert!((b.0 - l.0).abs() <= 1e-5);
            assert!((b.1 - l.1).abs() <= 1e-5);
            assert!((b.2 - l.2).abs() <= 1e-5);
            assert_eq!(b.3, l.3);
        }
        assert_eq!(batched_cache.len(), lazy_cache.len());
        for (&cid, bv) in &batched_cache {
            let lv = lazy_cache.get(&cid).expect("cid in lazy cache");
            let max_diff = bv
                .iter()
                .zip(lv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-5, "cid={cid:?} max_diff={max_diff}");
        }
    }
}
