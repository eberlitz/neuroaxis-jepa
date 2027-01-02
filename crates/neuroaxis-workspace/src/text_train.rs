//! Shared lexical & compositional hard-negative utilities (v1 hash-bucket trainer deleted in M146-4).

use std::collections::{HashMap, HashSet};

use neuroaxis_core::{
    ConceptId, LanguageTag, PartOfSpeech, SemanticRelationKind, l2_norm, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;

use crate::neural_encoders::synthesize_negclip_caption;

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

#[allow(dead_code)]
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

