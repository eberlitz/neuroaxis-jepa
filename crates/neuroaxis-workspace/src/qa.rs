//! Grounded relational, categorical, and episodic Question & Answering over
//! [`AssociativeMemory`] without hallucinating outside stored relations and episodes.

use std::collections::{HashMap, HashSet};

use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, PartOfSpeech, SemanticCategory, SemanticRelationKind,
    SpatialRelationCue, current_unix_secs, format_relative_duration, normalize_token,
    singularize_en_lemma,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};

use crate::discourse::{normalize_discourse_text, normalize_discourse_text_with_grammar};
use crate::grammar_rules::GrammarRuleStore;
use crate::reasoning::{AbstractReasoner, HypothesisVerdict};

fn clean_label(raw: &str) -> String {
    raw.replace('_', " ")
}

fn is_placeholder_definition(def: &str) -> bool {
    def.starts_with("Provisional ") || def.starts_with("Induced ") || def.starts_with("English ")
}

/// Which slot of a ditransitive transfer event is being queried (`M53b`, `qa5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferAsk {
    Agent,
    Object,
    Recipient,
}

/// Parsed intent of a natural-language memory query in English or Portuguese.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryQueryKind {
    DefineConcept {
        surface: String,
        target: Option<ConceptId>,
    },
    ExamplesOfCategory {
        surface: String,
        target: Option<ConceptId>,
    },
    WhyCauses {
        surface: String,
        target: Option<ConceptId>,
    },
    WhereLocated {
        surface: String,
        target: Option<ConceptId>,
    },
    WhereLocatedBefore {
        entity_surface: String,
        entity: Option<ConceptId>,
        ref_surface: String,
        ref_loc: Option<ConceptId>,
    },
    WhatHas {
        surface: String,
        target: Option<ConceptId>,
    },
    WhatUsedFor {
        surface: String,
        target: Option<ConceptId>,
    },
    RecallEpisodic {
        modality_filter: Option<ModalityId>,
    },
    HowLongAgo {
        surface: String,
        target: Option<ConceptId>,
    },
    HappenedBefore {
        surface: String,
        target: Option<ConceptId>,
    },
    HappenedAfter {
        surface: String,
        target: Option<ConceptId>,
    },
    ConnectConcepts {
        a_surface: String,
        a: Option<ConceptId>,
        b_surface: String,
        b: Option<ConceptId>,
    },
    SolveAnalogy {
        a_surface: String,
        a: Option<ConceptId>,
        b_surface: String,
        b: Option<ConceptId>,
        c_surface: String,
        c: Option<ConceptId>,
    },
    VerifyYesNoLocation {
        entity_surface: String,
        entity: Option<ConceptId>,
        loc_surface: String,
        loc: Option<ConceptId>,
    },
    VerifyYesNoRelation {
        subject_surface: String,
        subject: Option<ConceptId>,
        target_surface: String,
        target: Option<ConceptId>,
    },
    PredicativeQuery {
        subject_surface: String,
        subject: Option<ConceptId>,
        predicate_cue: String,
    },
    HowManyCarrying {
        agent_surface: String,
        agent: Option<ConceptId>,
    },
    WhatCarrying {
        agent_surface: String,
        agent: Option<ConceptId>,
    },
    TransferQuery {
        ask: TransferAsk,
        agent_surface: Option<String>,
        object_surface: Option<String>,
        recipient_surface: Option<String>,
    },
    SpatialLookup {
        reference_surface: String,
        dir: SpatialRelationCue,
        subject_is_reference: bool,
    },
    VerifySpatialRelation {
        subject_surface: String,
        target_surface: String,
        cue: SpatialRelationCue,
    },
    FindPath {
        from_surface: String,
        to_surface: String,
    },
    AttributeQuery {
        entity_surface: String,
        entity: Option<ConceptId>,
    },
    WhereWillGo {
        agent_surface: String,
        agent: Option<ConceptId>,
    },
    WhyDidAction {
        agent_surface: String,
        target_surface: String,
        is_acquire: bool,
    },
}

/// Answer and activated concepts returned when a query hits relational or episodic memory.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryQaResult {
    pub kind: MemoryQueryKind,
    pub answer: String,
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub target_concept: Option<ConceptId>,
    pub grounded: bool,
    pub polarity: Option<bool>,
}

fn strip_leading_article_for_lang<'a>(s: &'a str, lang: &str) -> &'a str {
    let trimmed = s.trim();
    let prefixes: &[&str] = match lang {
        "pt" => &["um ", "uma ", "uns ", "umas ", "o ", "a ", "os ", "as "],
        "es" => &["un ", "una ", "unos ", "unas ", "el ", "la ", "los ", "las "],
        "de" => &[
            "einem ", "einen ", "einer ", "ein ", "eine ", "der ", "die ", "das ", "den ", "dem ",
        ],
        _ => &["a ", "an ", "the "],
    };
    for &p in prefixes {
        if let Some(rest) = trimmed.strip_prefix(p) {
            return rest.trim();
        }
    }
    trimmed
}

fn strip_leading_article(s: &str, is_pt: bool) -> &str {
    strip_leading_article_for_lang(s, if is_pt { "pt" } else { "en" })
}

fn resolve_all_query_targets_with_topic(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_target: &str,
    topic_vec: &[f32],
    topic_neighbors: &[(ConceptId, f32)],
) -> Vec<ConceptId> {
    let trimmed = raw_target.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if let Some(num_str) = trimmed.strip_prefix('c').or_else(|| trimmed.strip_prefix('C')) {
        if !num_str.is_empty() && num_str.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(num) = num_str.parse::<u32>() {
                let cid = memory.canonical_id(ConceptId(num));
                if memory.concept(cid).is_some() {
                    return vec![cid];
                }
            }
        }
    }

    let mut variants = vec![
        normalize_token(trimmed),
        trimmed.to_lowercase(),
        trimmed.to_lowercase().replace(' ', "_"),
    ];
    if lang.as_str() == "en" {
        let sing = singularize_en_lemma(trimmed);
        if !sing.is_empty() && !variants.contains(&sing) {
            variants.push(sing);
        }
    }
    let has_topic = !topic_vec.is_empty() || !topic_neighbors.is_empty();
    let mut out: Vec<ConceptId> = Vec::new();
    let collect_hits = |hits: &[(ConceptId, f32)], out: &mut Vec<ConceptId>| {
        for &(cid, _) in hits {
            let canon = memory.canonical_id(cid);
            if memory.concept(canon).is_some() && !out.contains(&canon) {
                out.push(canon);
            }
        }
    };
    let collect_topic_hits = |hits: &[(ConceptId, f32, f32)], out: &mut Vec<ConceptId>| {
        for &(cid, _, _) in hits {
            let canon = memory.canonical_id(cid);
            if memory.concept(canon).is_some() && !out.contains(&canon) {
                out.push(canon);
            }
        }
    };
    for candidate in &variants {
        if candidate.is_empty() {
            continue;
        }
        if has_topic {
            collect_topic_hits(
                &memory.resolve_lexeme_with_topic(lang, candidate, None, topic_vec, topic_neighbors),
                &mut out,
            );
        } else {
            collect_hits(&memory.resolve_lexeme(lang, candidate), &mut out);
        }
        if !out.is_empty() {
            return out;
        }
    }
    if lang.as_str() != "en" {
        let en = LanguageTag::en();
        for candidate in &variants {
            if candidate.is_empty() {
                continue;
            }
            if has_topic {
                collect_topic_hits(
                    &memory.resolve_lexeme_with_topic(
                        &en,
                        candidate,
                        None,
                        topic_vec,
                        topic_neighbors,
                    ),
                    &mut out,
                );
            } else {
                collect_hits(&memory.resolve_lexeme(&en, candidate), &mut out);
            }
            if !out.is_empty() {
                return out;
            }
        }
    }
    out
}

fn resolve_all_query_targets(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_target: &str,
) -> Vec<ConceptId> {
    resolve_all_query_targets_with_topic(memory, lang, raw_target, &[], &[])
}

fn resolve_query_target_with_topic(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_target: &str,
    topic_vec: &[f32],
    topic_neighbors: &[(ConceptId, f32)],
) -> Option<ConceptId> {
    resolve_all_query_targets_with_topic(memory, lang, raw_target, topic_vec, topic_neighbors)
        .into_iter()
        .next()
}

fn resolve_query_target(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_target: &str,
) -> Option<ConceptId> {
    resolve_all_query_targets(memory, lang, raw_target)
        .into_iter()
        .next()
}

/// Parses an EN or PT conversational query targeting relational knowledge, category examples,
/// or stored episodic memories. Returns `None` for non-question statements.
pub fn parse_memory_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
) -> Option<(MemoryQueryKind, LanguageTag)> {
    let norm = normalize_discourse_text(text, lang);
    let cleaned = norm
        .normalized
        .trim()
        .trim_start_matches(['¿', '¡', ' ', '\t'])
        .trim_end_matches(['?', '!', '.', ' ', '\t'])
        .trim()
        .to_lowercase();
    if cleaned.is_empty() {
        return None;
    }

    let detect_pt = lang.as_str() == "pt"
        || cleaned.starts_with("o que ")
        || cleaned.starts_with("quais ")
        || cleaned.starts_with("defina ")
        || cleaned.starts_with("fale sobre ")
        || cleaned.starts_with("exemplos de ")
        || cleaned.starts_with("por que ")
        || cleaned.starts_with("onde ")
        || cleaned.starts_with("para que serve ")
        || cleaned.starts_with("do que ")
        || cleaned.starts_with("o que ")
        || cleaned.starts_with("do que você")
        || cleaned.starts_with("do que voce")
        || cleaned.starts_with("há quanto tempo")
        || cleaned.starts_with("ha quanto tempo")
        || cleaned.starts_with("quanto tempo faz")
        || cleaned.starts_with("quando ");
    let query_lang = if detect_pt {
        LanguageTag::pt()
    } else {
        lang.clone()
    };

    // 0. Temporal & sequence episodic queries (checked before generic `"o que aconteceu antes"`).
    for prefix in [
        "what happened before ",
        "what occurred before ",
        "what came before ",
        "o que aconteceu antes de ",
        "o que aconteceu antes do ",
        "o que aconteceu antes da ",
        "o que aconteceu antes dos ",
        "o que aconteceu antes das ",
        "o que veio antes de ",
        "o que veio antes do ",
        "o que veio antes da ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let surf = strip_leading_article(rest, detect_pt).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::HappenedBefore {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }
    for prefix in [
        "what happened after ",
        "what occurred after ",
        "what came after ",
        "o que aconteceu depois de ",
        "o que aconteceu depois do ",
        "o que aconteceu depois da ",
        "o que aconteceu depois dos ",
        "o que aconteceu depois das ",
        "o que veio depois de ",
        "o que veio depois do ",
        "o que veio depois da ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let surf = strip_leading_article(rest, detect_pt).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::HappenedAfter {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }
    for prefix in [
        "how long ago did you last see ",
        "how long ago did you see ",
        "how long ago did you hear ",
        "how long ago did we talk about ",
        "how long ago did ",
        "how long ago was ",
        "how long ago ",
        "when did you last see ",
        "when did you see ",
        "when did you hear ",
        "when did we talk about ",
        "when did ",
        "when was ",
        "há quanto tempo você viu ",
        "ha quanto tempo voce viu ",
        "há quanto tempo falamos de ",
        "ha quanto tempo falamos de ",
        "há quanto tempo falamos sobre ",
        "ha quanto tempo falamos sobre ",
        "há quanto tempo foi ",
        "ha quanto tempo foi ",
        "há quanto tempo ",
        "ha quanto tempo ",
        "quando você viu ",
        "quando voce viu ",
        "quando foi ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let trimmed = rest
                .trim()
                .trim_end_matches(" happened")
                .trim_end_matches(" happen")
                .trim_end_matches(" occurred")
                .trim_end_matches(" occur")
                .trim();
            let surf = strip_leading_article(trimmed, detect_pt).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::HowLongAgo {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }

    // 1. Episodic recall queries (vision / audio / general).
    // 1b. M53b General cognitive queries (inventory, ditransitive transfer, spatial/size mental
    // model, path finding, attribute induction, agent motivation) parsed BEFORE generic handlers.
    if let Some(rest) = cleaned.strip_prefix("how many objects is ") {
        if let Some(agent_raw) = rest.strip_suffix(" carrying") {
            let surf = strip_leading_article(agent_raw.trim(), detect_pt).to_string();
            if !surf.is_empty() {
                let agent = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::HowManyCarrying {
                        agent_surface: surf,
                        agent,
                    },
                    query_lang,
                ));
            }
        }
    }
    if let Some(rest) = cleaned.strip_prefix("what is ") {
        if let Some(agent_raw) = rest.strip_suffix(" carrying") {
            let surf = strip_leading_article(agent_raw.trim(), detect_pt).to_string();
            if !surf.is_empty() {
                let agent = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::WhatCarrying {
                        agent_surface: surf,
                        agent,
                    },
                    query_lang,
                ));
            }
        }
    }
    for prefix in ["how do you go from ", "how to go from "] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            if let Some((raw_from, raw_to)) = rest.split_once(" to ") {
                let from_surface = strip_leading_article(raw_from.trim(), detect_pt).to_string();
                let to_surface = strip_leading_article(raw_to.trim(), detect_pt).to_string();
                if !from_surface.is_empty() && !to_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::FindPath {
                            from_surface,
                            to_surface,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    // Ditransitive transfer queries (`qa5`): What did X give to Y? / Who did X give O to? / Who gave O (to Y)? / Who received O?
    if let Some(rest) = cleaned.strip_prefix("what did ") {
        for sep in [" give to ", " hand to ", " pass to "] {
            if let Some((raw_a, raw_r)) = rest.split_once(sep) {
                let a = strip_leading_article(raw_a.trim(), detect_pt).to_string();
                let r = strip_leading_article(raw_r.trim(), detect_pt).to_string();
                if !a.is_empty() && !r.is_empty() {
                    return Some((
                        MemoryQueryKind::TransferQuery {
                            ask: TransferAsk::Object,
                            agent_surface: Some(a),
                            object_surface: None,
                            recipient_surface: Some(r),
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    if let Some(rest) = cleaned.strip_prefix("who did ") {
        if let Some(body) = rest.strip_suffix(" to") {
            for sep in [" give ", " hand ", " pass "] {
                if let Some((raw_a, raw_o)) = body.split_once(sep) {
                    let a = strip_leading_article(raw_a.trim(), detect_pt).to_string();
                    let o = strip_leading_article(raw_o.trim(), detect_pt).to_string();
                    if !a.is_empty() && !o.is_empty() {
                        return Some((
                            MemoryQueryKind::TransferQuery {
                                ask: TransferAsk::Recipient,
                                agent_surface: Some(a),
                                object_surface: Some(o),
                                recipient_surface: None,
                            },
                            query_lang,
                        ));
                    }
                }
            }
        }
    }
    for prefix in ["who gave ", "who handed ", "who passed "] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            if let Some((raw_o, raw_r)) = rest.split_once(" to ") {
                let o = strip_leading_article(raw_o.trim(), detect_pt).to_string();
                let r = strip_leading_article(raw_r.trim(), detect_pt).to_string();
                if !o.is_empty() && !r.is_empty() {
                    return Some((
                        MemoryQueryKind::TransferQuery {
                            ask: TransferAsk::Agent,
                            agent_surface: None,
                            object_surface: Some(o),
                            recipient_surface: Some(r),
                        },
                        query_lang,
                    ));
                }
            } else {
                let o = strip_leading_article(rest.trim(), detect_pt).to_string();
                if !o.is_empty() {
                    return Some((
                        MemoryQueryKind::TransferQuery {
                            ask: TransferAsk::Agent,
                            agent_surface: None,
                            object_surface: Some(o),
                            recipient_surface: None,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    if let Some(rest) = cleaned.strip_prefix("who received ") {
        let o = strip_leading_article(rest.trim(), detect_pt).to_string();
        if !o.is_empty() {
            return Some((
                MemoryQueryKind::TransferQuery {
                    ask: TransferAsk::Recipient,
                    agent_surface: None,
                    object_surface: Some(o),
                    recipient_surface: None,
                },
                query_lang,
            ));
        }
    }
    // Spatial 2-arg directional lookups (`qa4`: `"What is west of the kitchen?"` / `"What is the bathroom east of?"`)
    if let Some(rest) = cleaned.strip_prefix("what is ") {
        for (dir_str, cue) in [
            ("north", SpatialRelationCue::NorthOf),
            ("south", SpatialRelationCue::SouthOf),
            ("east", SpatialRelationCue::EastOf),
            ("west", SpatialRelationCue::WestOf),
        ] {
            let prefix_pat = format!("{dir_str} of ");
            if let Some(raw_ref) = rest.strip_prefix(&prefix_pat) {
                let reference_surface = strip_leading_article(raw_ref.trim(), detect_pt).to_string();
                if !reference_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::SpatialLookup {
                            reference_surface,
                            dir: cue,
                            subject_is_reference: false,
                        },
                        query_lang,
                    ));
                }
            }
            let suffix_pat = format!(" {dir_str} of");
            if let Some(raw_ref) = rest.strip_suffix(&suffix_pat) {
                let reference_surface = strip_leading_article(raw_ref.trim(), detect_pt).to_string();
                if !reference_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::SpatialLookup {
                            reference_surface,
                            dir: cue,
                            subject_is_reference: true,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    // Spatial & size polar verification (`qa17`, `qa18`) checked BEFORE generic `VerifyYesNoLocation`
    if let Some(rest) = cleaned.strip_prefix("does ") {
        for sep in [" fit in ", " fit inside "] {
            if let Some((raw_x, raw_y)) = rest.split_once(sep) {
                let subject_surface = strip_leading_article(raw_x.trim(), detect_pt).to_string();
                let target_surface = strip_leading_article(raw_y.trim(), detect_pt).to_string();
                if !subject_surface.is_empty() && !target_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::VerifySpatialRelation {
                            subject_surface,
                            target_surface,
                            cue: SpatialRelationCue::FitsInside,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    if let Some(rest) = cleaned.strip_prefix("is ") {
        for (sep, cue) in [
            (" to the left of ", SpatialRelationCue::LeftOf),
            (" to the right of ", SpatialRelationCue::RightOf),
            (" left of ", SpatialRelationCue::LeftOf),
            (" right of ", SpatialRelationCue::RightOf),
            (" above ", SpatialRelationCue::Above),
            (" below ", SpatialRelationCue::Below),
            (" bigger than ", SpatialRelationCue::BiggerThan),
            (" larger than ", SpatialRelationCue::BiggerThan),
        ] {
            if let Some((raw_x, raw_y)) = rest.split_once(sep) {
                let subject_surface = strip_leading_article(raw_x.trim(), detect_pt).to_string();
                let target_surface = strip_leading_article(raw_y.trim(), detect_pt).to_string();
                if !subject_surface.is_empty() && !target_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::VerifySpatialRelation {
                            subject_surface,
                            target_surface,
                            cue,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    // Taxonomic exemplar attribute query (`qa16`: `"What color is Brian?"`)
    for prefix in ["what color is ", "what colour is "] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let surf = strip_leading_article(rest.trim(), detect_pt).to_string();
            if !surf.is_empty() {
                let entity = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::AttributeQuery {
                        entity_surface: surf,
                        entity,
                    },
                    query_lang,
                ));
            }
        }
    }
    // Agent motivation queries (`qa20`: `"Where will X go?"`, `"Why did X go to Y?"`, `"Why did X get O?"`)
    if let Some(rest) = cleaned.strip_prefix("where will ") {
        if let Some(raw_a) = rest.strip_suffix(" go") {
            let surf = strip_leading_article(raw_a.trim(), detect_pt).to_string();
            if !surf.is_empty() {
                let agent = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::WhereWillGo {
                        agent_surface: surf,
                        agent,
                    },
                    query_lang,
                ));
            }
        }
    }
    if let Some(rest) = cleaned.strip_prefix("why did ") {
        if let Some((raw_a, raw_loc)) = rest.split_once(" go to ") {
            let agent_surface = strip_leading_article(raw_a.trim(), detect_pt).to_string();
            let target_surface = strip_leading_article(raw_loc.trim(), detect_pt).to_string();
            if !agent_surface.is_empty() && !target_surface.is_empty() {
                return Some((
                    MemoryQueryKind::WhyDidAction {
                        agent_surface,
                        target_surface,
                        is_acquire: false,
                    },
                    query_lang,
                ));
            }
        }
        for sep in [" get ", " grab ", " take ", " pick up "] {
            if let Some((raw_a, raw_obj)) = rest.split_once(sep) {
                let agent_surface = strip_leading_article(raw_a.trim(), detect_pt).to_string();
                let target_surface = strip_leading_article(raw_obj.trim(), detect_pt).to_string();
                if !agent_surface.is_empty() && !target_surface.is_empty() {
                    return Some((
                        MemoryQueryKind::WhyDidAction {
                            agent_surface,
                            target_surface,
                            is_acquire: true,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    for prefix in [
        "what did you see",
        "what have you seen",
        "what do you see earlier",
        "o que você viu",
        "o que voce viu",
        "qué viste",
        "que viste",
        "was hast du vorhin gesehen",
        "was hast du gesehen",
    ] {
        if cleaned == prefix || cleaned.starts_with(&format!("{prefix} ")) {
            return Some((
                MemoryQueryKind::RecallEpisodic {
                    modality_filter: Some(ModalityId::vision()),
                },
                query_lang,
            ));
        }
    }
    for prefix in [
        "what did you hear",
        "what have you heard",
        "o que você ouviu",
        "o que voce ouviu",
        "o que você escutou",
        "o que voce escutou",
        "qué escuchaste",
        "que escuchaste",
        "qué oíste",
        "que oiste",
        "was hast du gehört",
        "was hast du gehort",
    ] {
        if cleaned == prefix || cleaned.starts_with(&format!("{prefix} ")) {
            return Some((
                MemoryQueryKind::RecallEpisodic {
                    modality_filter: Some(ModalityId::audio()),
                },
                query_lang,
            ));
        }
    }
    for prefix in [
        "what did you perceive",
        "what did you notice",
        "what happened earlier",
        "what do you remember",
        "o que você percebeu",
        "o que voce percebeu",
        "o que você notou",
        "o que voce notou",
        "o que aconteceu antes",
        "o que você lembra",
        "o que voce lembra",
        "do que você lembra",
        "do que voce lembra",
        "qué recuerdas",
        "que recuerdas",
        "woran erinnerst du dich",
    ] {
        if cleaned == prefix || cleaned.starts_with(&format!("{prefix} ")) {
            return Some((
                MemoryQueryKind::RecallEpisodic {
                    modality_filter: None,
                },
                query_lang,
            ));
        }
    }

    // 2. Category membership / example queries (checked before generic `"what is ..."`).
    for prefix in [
        "what is a kind of ",
        "what is a type of ",
        "what belongs to ",
        "what are examples of ",
        "examples of ",
        "o que é um tipo de ",
        "o que e um tipo de ",
        "o que pertence a ",
        "quais são exemplos de ",
        "quais sao exemplos de ",
        "exemplos de ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let surf = strip_leading_article(rest, detect_pt).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::ExamplesOfCategory {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }

    // 3. Multi-hop typed relation queries (`why?`, `where?`, `what has/depends?`, `used for?`).
    for prefix in [
        "what causes ",
        "why does ",
        "why did ",
        "why is ",
        "why ",
        "o que causa ",
        "o que provoca ",
        "por que ",
        "qué causa ",
        "que causa ",
        "por qué ",
        "was verursacht ",
        "warum ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let trimmed = rest
                .trim()
                .trim_end_matches(" happen")
                .trim_end_matches(" occur")
                .trim_end_matches(" fail")
                .trim();
            let surf = strip_leading_article_for_lang(trimmed, query_lang.as_str()).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::WhyCauses {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }

    for (prefix, sep) in [
        ("where was ", " before "),
        ("onde estava ", " antes de "),
        ("onde estava ", " antes do "),
        ("onde estava ", " antes da "),
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            if let Some((raw_ent, raw_ref)) = rest.split_once(sep) {
                let entity_surface = strip_leading_article(raw_ent.trim(), detect_pt).to_string();
                let ref_surface = strip_leading_article(raw_ref.trim(), detect_pt).to_string();
                if !entity_surface.is_empty() && !ref_surface.is_empty() {
                    let entity = resolve_query_target(memory, &query_lang, &entity_surface);
                    let ref_loc = resolve_query_target(memory, &query_lang, &ref_surface);
                    return Some((
                        MemoryQueryKind::WhereLocatedBefore {
                            entity_surface,
                            entity,
                            ref_surface,
                            ref_loc,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }

    for prefix in [
        "where is ",
        "where are ",
        "where does ",
        "onde fica ",
        "onde está ",
        "onde esta ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let trimmed = rest.trim().trim_end_matches(" located").trim();
            let surf = strip_leading_article(trimmed, detect_pt).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                return Some((
                    MemoryQueryKind::WhereLocated {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }

    for prefix in [
        "what is ",
        "what are ",
        "what does ",
        "what do ",
        "o que é ",
        "o que e ",
        "do que ",
        "para que serve ",
        "para que e usado ",
        "para que é usado ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            // General predicative queries (`"what is X afraid of?"`, `"what does X fear?"`,
            // `"do que X tem medo?"`, `M49`) checked before generic `"what is "` definitions.
            for (suffix, cue) in [
                (" afraid of", "afraid of"),
                (" scared of", "scared of"),
                (" fear", "afraid of"),
                (" fears", "afraid of"),
                (" tem medo", "tem medo de"),
                (" têm medo", "tem medo de"),
            ] {
                if let Some(subj_part) = rest.strip_suffix(suffix) {
                    let surf = strip_leading_article(subj_part, detect_pt).to_string();
                    if !surf.is_empty() {
                        let subject = resolve_query_target(memory, &query_lang, &surf);
                        return Some((
                            MemoryQueryKind::PredicativeQuery {
                                subject_surface: surf,
                                subject,
                                predicate_cue: cue.to_string(),
                            },
                            query_lang,
                        ));
                    }
                }
            }
            if prefix.starts_with("para que") {
                let surf = strip_leading_article(rest, detect_pt).to_string();
                if !surf.is_empty() {
                    let target = resolve_query_target(memory, &query_lang, &surf);
                    return Some((
                        MemoryQueryKind::WhatUsedFor {
                            surface: surf,
                            target,
                        },
                        query_lang,
                    ));
                }
            } else if let Some(subj_part) = rest.strip_suffix(" used for") {
                let surf = strip_leading_article(subj_part, detect_pt).to_string();
                if !surf.is_empty() {
                    let target = resolve_query_target(memory, &query_lang, &surf);
                    return Some((
                        MemoryQueryKind::WhatUsedFor {
                            surface: surf,
                            target,
                        },
                        query_lang,
                    ));
                }
            } else if let Some(subj_part) = rest.strip_suffix(" part of") {
                let surf = strip_leading_article(subj_part, detect_pt).to_string();
                if !surf.is_empty() {
                    let target = resolve_query_target(memory, &query_lang, &surf);
                    return Some((
                        MemoryQueryKind::WhatHas {
                            surface: surf,
                            target,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }

    // Polar Yes/No location & taxonomic verification (`"Is John in the kitchen?"`,
    // `"Is a dog an animal?"`, `"O João está na cozinha?"`, `M49`).
    for (prefix, seps) in [
        ("is ", &[" in ", " at ", " near ", " on ", " behind ", " under ", " inside "][..]),
        ("was ", &[" in ", " at ", " near ", " on ", " behind ", " under ", " inside "][..]),
        ("está ", &[" em ", " no ", " na ", " sobre ", " atrás de ", " atras de ", " dentro de "][..]),
        ("esta ", &[" em ", " no ", " na ", " sobre ", " atrás de ", " atras de ", " dentro de "][..]),
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            for &sep in seps {
                if let Some((raw_ent, raw_loc)) = rest.split_once(sep) {
                    let entity_surface = strip_leading_article(raw_ent.trim(), detect_pt).to_string();
                    let loc_surface = strip_leading_article(raw_loc.trim(), detect_pt).to_string();
                    if !entity_surface.is_empty() && !loc_surface.is_empty() {
                        let entity = resolve_query_target(memory, &query_lang, &entity_surface);
                        let loc = resolve_query_target(memory, &query_lang, &loc_surface);
                        return Some((
                            MemoryQueryKind::VerifyYesNoLocation {
                                entity_surface,
                                entity,
                                loc_surface,
                                loc,
                            },
                            query_lang,
                        ));
                    }
                }
            }
            if prefix == "is " {
                for sep in [" a ", " an "] {
                    if let Some((raw_subj, raw_tgt)) = rest.split_once(sep) {
                        let subject_surface =
                            strip_leading_article_for_lang(raw_subj.trim(), query_lang.as_str())
                                .to_string();
                        let target_surface =
                            strip_leading_article_for_lang(raw_tgt.trim(), query_lang.as_str())
                                .to_string();
                        if !subject_surface.is_empty() && !target_surface.is_empty() {
                            let subject =
                                resolve_query_target(memory, &query_lang, &subject_surface);
                            let target =
                                resolve_query_target(memory, &query_lang, &target_surface);
                            return Some((
                                MemoryQueryKind::VerifyYesNoRelation {
                                    subject_surface,
                                    subject,
                                    target_surface,
                                    target,
                                },
                                query_lang,
                            ));
                        }
                    }
                }
            }
        }
    }
    // Multilingual polar Yes/No relation checks (`PT`, `ES`, `DE`, `M108`).
    for (prefix, seps) in [
        ("es ", &[" un ", " una "][..]),
        ("ist ", &[" ein ", " eine ", " einen ", " einem "][..]),
        ("é ", &[" um ", " uma "][..]),
        ("e ", &[" um ", " uma "][..]),
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            for &sep in seps {
                if let Some((raw_subj, raw_tgt)) = rest.split_once(sep) {
                    let subject_surface =
                        strip_leading_article_for_lang(raw_subj.trim(), query_lang.as_str())
                            .to_string();
                    let target_surface =
                        strip_leading_article_for_lang(raw_tgt.trim(), query_lang.as_str())
                            .to_string();
                    if !subject_surface.is_empty() && !target_surface.is_empty() {
                        let subject = resolve_query_target(memory, &query_lang, &subject_surface);
                        if subject.is_none() {
                            continue;
                        }
                        let target = resolve_query_target(memory, &query_lang, &target_surface);
                        return Some((
                            MemoryQueryKind::VerifyYesNoRelation {
                                subject_surface,
                                subject,
                                target_surface,
                                target,
                            },
                            query_lang,
                        ));
                    }
                }
            }
        }
    }
    if text.trim().ends_with('?') {
        for sep in [" é um ", " é uma ", " e um ", " e uma ", " es un ", " es una ", " ist ein ", " ist eine "] {
            if let Some((raw_subj, raw_tgt)) = cleaned.split_once(sep) {
                let raw_subj_t = raw_subj.trim();
                if [
                    "o que", "que", "qué", "quais", "quem", "onde", "como", "por que", "por qué",
                    "what", "who", "where", "how", "why", "was", "wer", "wo", "wie", "warum",
                ]
                .iter()
                .any(|qw| raw_subj_t == *qw || raw_subj_t.starts_with(&format!("{qw} ")))
                {
                    continue;
                }
                let subject_surface =
                    strip_leading_article_for_lang(raw_subj_t, query_lang.as_str()).to_string();
                let target_surface =
                    strip_leading_article_for_lang(raw_tgt.trim(), query_lang.as_str())
                        .to_string();
                if !subject_surface.is_empty() && !target_surface.is_empty() {
                    let subject = resolve_query_target(memory, &query_lang, &subject_surface);
                    if subject.is_none() {
                        continue;
                    }
                    let target = resolve_query_target(memory, &query_lang, &target_surface);
                    return Some((
                        MemoryQueryKind::VerifyYesNoRelation {
                            subject_surface,
                            subject,
                            target_surface,
                            target,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }
    if text.trim().ends_with('?') {
        for sep in [" está em ", " está no ", " está na ", " esta em ", " esta no ", " esta na "] {
            if let Some((raw_ent, raw_loc)) = cleaned.split_once(sep) {
                let entity_surface = strip_leading_article(raw_ent.trim(), true).to_string();
                let loc_surface = strip_leading_article(raw_loc.trim(), true).to_string();
                if !entity_surface.is_empty() && !loc_surface.is_empty() {
                    let entity = resolve_query_target(memory, &query_lang, &entity_surface);
                    let loc = resolve_query_target(memory, &query_lang, &loc_surface);
                    return Some((
                        MemoryQueryKind::VerifyYesNoLocation {
                            entity_surface,
                            entity,
                            loc_surface,
                            loc,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }

    for prefix in [
        "what does ",
        "what has ",
        "o que ",
        "do que ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let body = if let Some(s) = rest.strip_suffix(" have") {
                Some(s)
            } else if let Some(s) = rest.strip_suffix(" depend on") {
                Some(s)
            } else if let Some(s) = rest.strip_suffix(" require") {
                Some(s)
            } else if let Some(s) = rest.strip_suffix(" tem") {
                Some(s)
            } else if let Some(s) = rest.strip_suffix(" depende") {
                Some(s)
            } else if let Some(s) = rest.strip_suffix(" faz parte") {
                Some(s)
            } else if prefix == "what has " {
                Some(rest)
            } else {
                None
            };
            if let Some(raw_subj) = body {
                let surf = strip_leading_article(raw_subj, detect_pt).to_string();
                if !surf.is_empty() {
                    let target = resolve_query_target(memory, &query_lang, &surf);
                    return Some((
                        MemoryQueryKind::WhatHas {
                            surface: surf,
                            target,
                        },
                        query_lang,
                    ));
                }
            }
        }
    }

    // 3b. Abstract reasoning, comparison & analogical queries (`M37`/`M108`).
    for (prefix, sep, suffix_opt) in [
        ("compare ", " and ", None),
        ("difference between ", " and ", None),
        ("how do ", " and ", Some(" compare")),
        ("compare ", " e ", None),
        ("diferença entre ", " e ", None),
        ("diferenca entre ", " e ", None),
        ("compara ", " y ", None),
        ("diferencia entre ", " y ", None),
        ("cómo se relacionan ", " y ", None),
        ("como se relacionan ", " y ", None),
        ("vergleiche ", " und ", None),
        ("unterschied zwischen ", " und ", None),
        ("wie unterscheiden sich ", " und ", None),
        ("how are ", " and ", Some(" connected")),
        ("how are ", " and ", Some(" related")),
        ("how is ", " related to ", None),
        ("how is ", " connected to ", None),
        ("como ", " e ", Some(" estão ligados")),
        ("como ", " e ", Some(" estao ligados")),
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let trimmed_rest = match suffix_opt {
                Some(suf) => rest.strip_suffix(suf),
                None => Some(rest),
            };
            if let Some(body) = trimmed_rest {
                if let Some((raw_a, raw_b)) = body.split_once(sep) {
                    let a_surface =
                        strip_leading_article_for_lang(raw_a.trim(), query_lang.as_str())
                            .to_string();
                    let b_surface =
                        strip_leading_article_for_lang(raw_b.trim(), query_lang.as_str())
                            .to_string();
                    if !a_surface.is_empty() && !b_surface.is_empty() {
                        let a = resolve_query_target(memory, &query_lang, &a_surface);
                        let b = resolve_query_target(memory, &query_lang, &b_surface);
                        return Some((
                            MemoryQueryKind::ConnectConcepts {
                                a_surface,
                                a,
                                b_surface,
                                b,
                            },
                            query_lang,
                        ));
                    }
                }
            }
        }
    }

    for (sep1, sep2, sep3) in [
        (" is to ", " as ", " is to "),
        (" está para ", " assim como ", " está para "),
        (" esta para ", " assim como ", " esta para "),
        (" : ", " :: ", " : "),
    ] {
        if let Some((raw_a, after_a)) = cleaned.split_once(sep1) {
            if let Some((raw_b, after_b)) = after_a.split_once(sep2) {
                if let Some((raw_c, _)) = after_b.split_once(sep3) {
                    let a_surface = strip_leading_article(raw_a.trim(), detect_pt).to_string();
                    let b_surface = strip_leading_article(raw_b.trim(), detect_pt).to_string();
                    let c_surface = strip_leading_article(raw_c.trim(), detect_pt).to_string();
                    if !a_surface.is_empty() && !b_surface.is_empty() && !c_surface.is_empty() {
                        let a = resolve_query_target(memory, &query_lang, &a_surface);
                        let b = resolve_query_target(memory, &query_lang, &b_surface);
                        let c = resolve_query_target(memory, &query_lang, &c_surface);
                        return Some((
                            MemoryQueryKind::SolveAnalogy {
                                a_surface,
                                a,
                                b_surface,
                                b,
                                c_surface,
                                c,
                            },
                            query_lang,
                        ));
                    }
                }
            }
        }
    }

    // 4. Definitional / relational concept inspection queries.
    for prefix in [
        "what do you know about ",
        "tell me about ",
        "what is ",
        "what are ",
        "define ",
        "o que você sabe sobre ",
        "o que voce sabe sobre ",
        "fale sobre ",
        "o que é ",
        "o que e ",
        "o que são ",
        "o que sao ",
        "defina ",
        "qué es ",
        "que es ",
        "qué son ",
        "que son ",
        "was ist ",
        "was sind ",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            let surf = strip_leading_article_for_lang(rest, query_lang.as_str()).to_string();
            if !surf.is_empty() {
                let target = resolve_query_target(memory, &query_lang, &surf);
                let is_l3_def = matches!(
                    prefix,
                    "qué es " | "que es " | "qué son " | "que son " | "was ist " | "was sind "
                );
                if is_l3_def && target.is_none() {
                    return None;
                }
                return Some((
                    MemoryQueryKind::DefineConcept {
                        surface: surf,
                        target,
                    },
                    query_lang,
                ));
            }
        }
    }

    None
}

fn answer_define_concept(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    target: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let Some(raw_cid) = target else {
        let answer = if is_pt {
            format!(
                "ainda não conheço '{surface}' na memória; você pode ensinar dizendo '{surface} é um(a) ...'."
            )
        } else {
            format!(
                "I do not know '{surface}' in memory yet; you can teach me by saying '{surface} is a ...'."
            )
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::DefineConcept {
                surface: surface.to_string(),
                target: None,
            },
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let cid = memory.canonical_id(raw_cid);
    let lbl = clean_label(&memory.label_for(cid, lang));
    let mut active_concepts = vec![(cid, 1.0f32)];
    let chain = memory.hypernym_chain(cid, 3);
    let mut chain_labels = Vec::new();
    for (hop_idx, &(tgt, _)) in chain.iter().enumerate() {
        let weight = if hop_idx == 0 { 0.85 } else { 0.65 };
        if !active_concepts.iter().any(|(c, _)| *c == tgt) {
            active_concepts.push((tgt, weight));
        }
        chain_labels.push(clean_label(&memory.label_for(tgt, lang)));
    }

    let node = memory.concept(cid);
    let is_provisional = node.map(|n| n.provisional).unwrap_or(false);
    let is_nameless = node.map(|n| n.nameless).unwrap_or(false);
    let emergent_name = node
        .and_then(|n| n.emergent_category)
        .and_then(|ec_id| memory.emergent_category(ec_id))
        .map(|ec| clean_label(&ec.name));
    let real_def_clean = node
        .and_then(|n| n.definition.as_deref())
        .filter(|d| !is_placeholder_definition(d) && !d.starts_with("is a "))
        .map(dedup_semicolon_segments)
        .filter(|s| !s.is_empty());
    let real_def = real_def_clean.as_deref();
    let modalities = memory.concept_modalities(cid);

    let chain_ids: Vec<ConceptId> = chain.iter().map(|(t, _)| *t).collect();
    let raw_neighbors = memory.top_neighbors(cid, lang, 16);
    let mut neighbors: Vec<String> = raw_neighbors
        .iter()
        .filter(|(nid, _, _)| {
            *nid != cid && !chain_ids.contains(nid) && !memory.is_recall_stop_concept(*nid)
        })
        .take(3)
        .map(|(_, l, _)| clean_label(l))
        .collect();
    if neighbors.is_empty() {
        neighbors = raw_neighbors
            .into_iter()
            .filter(|(nid, _, _)| *nid != cid && !chain_ids.contains(nid))
            .take(3)
            .map(|(_, l, _)| clean_label(&l))
            .collect();
    }

    let mut clauses: Vec<String> = Vec::new();
    if is_nameless && chain_labels.is_empty() && real_def.is_none() {
        let mod_str = node
            .and_then(|n| n.origin_modality.as_ref())
            .map(|m| m.as_str())
            .unwrap_or("sensory");
        if is_pt {
            clauses.push(format!(
                "{lbl} é um padrão sensorial de {mod_str} ainda sem nome definido"
            ));
        } else {
            clauses.push(format!(
                "{lbl} is a nameless {mod_str} pattern without a bound word yet"
            ));
        }
    } else if !chain_labels.is_empty() {
        let chain_text = chain_labels.join(" -> ");
        if is_pt {
            clauses.push(format!("{lbl} é um(a) {chain_text}"));
        } else {
            clauses.push(format!("{lbl} is a {chain_text}"));
        }
    } else if let Some(ref ec_name) = emergent_name {
        if is_pt {
            clauses.push(format!("{lbl} pertence à categoria emergente '{ec_name}'"));
        } else {
            clauses.push(format!("{lbl} belongs to emergent category '{ec_name}'"));
        }
    } else if is_provisional && real_def.is_none() {
        if is_pt {
            clauses.push(format!(
                "'{lbl}' ainda é um conceito provisório sem definição confirmada"
            ));
        } else {
            clauses.push(format!(
                "'{lbl}' is still a provisional concept without a confirmed definition"
            ));
        }
    } else if let Some(def) = real_def {
        if is_pt {
            clauses.push(format!("{lbl}: {def}"));
        } else {
            clauses.push(format!("{lbl} is {def}"));
        }
    } else if is_pt {
        clauses.push(format!("{lbl} ({cid}) está na memória associativa"));
    } else {
        clauses.push(format!("{lbl} ({cid}) is grounded in associative memory"));
    }

    if let Some(ref ec_name) = emergent_name {
        if !chain_labels.is_empty() && !chain_labels.iter().any(|l| l == ec_name) {
            if is_pt {
                clauses.push(format!("categoria '{ec_name}'"));
            } else {
                clauses.push(format!("category '{ec_name}'"));
            }
        }
    }
    if let Some(def) = real_def {
        if !chain_labels.is_empty() || emergent_name.is_some() {
            clauses.push(def.to_string());
        }
    }
    if modalities.len() > 1
        || (modalities.len() == 1 && modalities[0] != ModalityId::text())
    {
        let mod_list: Vec<&str> = modalities.iter().map(|m| m.as_str()).collect();
        if is_pt {
            clauses.push(format!("modalidades: {}", mod_list.join("+")));
        } else {
            clauses.push(format!("modalities: {}", mod_list.join("+")));
        }
    }
    if !neighbors.is_empty() {
        if is_pt {
            clauses.push(format!("ligado a {}", neighbors.join(", ")));
        } else {
            clauses.push(format!("linked to {}", neighbors.join(", ")));
        }
    }

    for (rel, tgt, _) in memory
        .typed_relations_for(cid)
        .into_iter()
        .filter(|(rel, _, _)| !matches!(rel, SemanticRelationKind::Hypernym))
        .take(3)
    {
        let tl = clean_label(&memory.label_for(tgt, lang));
        let fact = if is_pt {
            format!("{} {tl}", rel.label_pt())
        } else {
            format!("{} {tl}", rel.label_en())
        };
        if !clause_already_present(&clauses, &fact) {
            clauses.push(fact);
        }
    }

    let alt_senses: Vec<String> = memory
        .all_senses_for(lang, surface)
        .into_iter()
        .filter(|&alt| alt != cid)
        .filter(|&alt| {
            memory.concept(alt).is_some_and(|n| {
                !n.provisional
                    || memory
                        .concept(cid)
                        .is_none_or(|c| c.canonical_pos != n.canonical_pos)
                    || !memory.top_neighbors(alt, lang, 1).is_empty()
            })
        })
        .take(3)
        .map(|alt| {
            let cat = memory.category_display_name(alt);
            let pos = memory
                .concept(alt)
                .map(|n| format!("{:?}", n.canonical_pos))
                .unwrap_or_else(|| "Unknown".to_string());
            let nbr = memory
                .top_neighbors(alt, lang, 1)
                .into_iter()
                .next()
                .map(|(_, l, _)| format!(", {}", clean_label(&l)))
                .unwrap_or_default();
            format!("{alt} ({cat}/{pos}{nbr})")
        })
        .collect();
    if !alt_senses.is_empty() {
        if is_pt {
            clauses.push(format!("outros sentidos: {}", alt_senses.join(", ")));
        } else {
            clauses.push(format!("other senses: {}", alt_senses.join(", ")));
        }
    }

    MemoryQaResult {
        kind: MemoryQueryKind::DefineConcept {
            surface: surface.to_string(),
            target: Some(cid),
        },
        answer: format!("{}.", clauses.join("; ")),
        active_concepts,
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    }
}

fn dedup_semicolon_segments(raw: &str) -> String {
    let mut seen: Vec<String> = Vec::new();
    let mut out: Vec<String> = Vec::new();
    for seg in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let lower = seg.to_ascii_lowercase();
        if !seen.contains(&lower) {
            seen.push(lower);
            out.push(seg.to_string());
        }
    }
    out.join("; ")
}

fn clause_already_present(clauses: &[String], candidate: &str) -> bool {
    let needle = candidate.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return true;
    }
    clauses.iter().any(|existing| {
        existing
            .split(';')
            .any(|seg| seg.trim().to_ascii_lowercase() == needle)
    })
}

fn answer_examples_of_category(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    target: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let Some(raw_cid) = target else {
        let answer = if is_pt {
            format!("ainda não conheço a categoria '{surface}'.")
        } else {
            format!("I do not recognize category '{surface}' yet.")
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::ExamplesOfCategory {
                surface: surface.to_string(),
                target: None,
            },
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let cid = memory.canonical_id(raw_cid);
    let cat_lbl = clean_label(&memory.label_for(cid, lang));
    let mut ranked: Vec<(u8, f32, ConceptId)> = Vec::new();
    for rel in memory.incoming_relations_for(cid) {
        let s = memory.canonical_id(rel.subject);
        if s != cid {
            let tier = match rel.source {
                RelationSource::HumanDirect => 0,
                RelationSource::Corpus => 2,
                RelationSource::Dictionary => 3,
                RelationSource::InnerVoice | RelationSource::ThoughtHypothesis => 4,
            };
            ranked.push((tier, rel.weight, s));
        }
    }
    for ec in memory.emergent_categories() {
        if memory.canonical_id(ec.anchor_concept) == cid {
            for &m in &ec.members {
                let cm = memory.canonical_id(m);
                if cm != cid {
                    ranked.push((1, 0.0, cm));
                }
            }
        }
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut seen: HashSet<ConceptId> = HashSet::new();
    let member_ids: Vec<ConceptId> = ranked
        .into_iter()
        .filter_map(|(_, _, s)| seen.insert(s).then_some(s))
        .collect();

    let mut active_concepts = vec![(cid, 1.0f32)];
    for &mid in member_ids.iter().take(6) {
        active_concepts.push((mid, 0.80));
    }

    if member_ids.is_empty() {
        let answer = if is_pt {
            format!("ainda não conheço exemplos ligados a '{cat_lbl}'.")
        } else {
            format!("I do not have learned examples linked to '{cat_lbl}' yet.")
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::ExamplesOfCategory {
                surface: surface.to_string(),
                target: Some(cid),
            },
            answer,
            active_concepts,
            target_concept: Some(cid),
            grounded: false,
            polarity: None,
        };
    }

    let names: Vec<String> = member_ids
        .iter()
        .take(6)
        .map(|&m| clean_label(&memory.label_for(m, lang)))
        .collect();
    let answer = if is_pt {
        format!("exemplos de '{cat_lbl}': {}.", names.join(", "))
    } else {
        format!("examples of '{cat_lbl}': {}.", names.join(", "))
    };
    MemoryQaResult {
        kind: MemoryQueryKind::ExamplesOfCategory {
            surface: surface.to_string(),
            target: Some(cid),
        },
        answer,
        active_concepts,
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    }
}

fn answer_recall_episodic(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    modality_filter: Option<ModalityId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let mut seen: HashSet<ConceptId> = HashSet::new();
    let mut recalled_items: Vec<(ConceptId, String, u64)> = Vec::new();
    let mut active_concepts: Vec<(ConceptId, f32)> = Vec::new();

    for ep in memory.episodes().iter().rev() {
        let matches_modality = match &modality_filter {
            None => true,
            Some(req_mod) => {
                if !ep.modalities.is_empty() {
                    ep.modalities.contains(req_mod)
                } else {
                    ep.active_concepts.iter().any(|&(cid, _)| {
                        let canon = memory.canonical_id(cid);
                        memory.concept_modalities(canon).contains(req_mod)
                    })
                }
            }
        };
        if !matches_modality {
            continue;
        }

        let mut ep_concepts = ep.active_concepts.clone();
        ep_concepts.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (raw_cid, w) in ep_concepts {
            let cid = memory.canonical_id(raw_cid);
            let Some(node) = memory.concept(cid) else {
                continue;
            };
            if matches!(
                node.canonical_pos,
                PartOfSpeech::Determiner | PartOfSpeech::Conjunction | PartOfSpeech::Pronoun
            ) && node.category == SemanticCategory::Abstract
            {
                continue;
            }
            if seen.insert(cid) {
                let lbl = clean_label(&memory.label_for(cid, lang));
                recalled_items.push((cid, lbl, ep.origin_epoch));
                active_concepts.push((cid, w.clamp(0.55, 1.0)));
                if recalled_items.len() >= 5 {
                    break;
                }
            }
        }
        if recalled_items.len() >= 5 {
            break;
        }
    }

    if recalled_items.is_empty() {
        let answer = match modality_filter.as_ref().map(|m| m.as_str()) {
            Some("vision") => {
                if is_pt {
                    "ainda não me lembro de ter visto estímulos visuais.".to_string()
                } else {
                    "I do not recall seeing any visual stimuli yet.".to_string()
                }
            }
            Some("audio") => {
                if is_pt {
                    "ainda não me lembro de ter ouvido sons recentes.".to_string()
                } else {
                    "I do not recall hearing any sounds yet.".to_string()
                }
            }
            _ => {
                if is_pt {
                    "ainda não há episódios armazenados na memória recente.".to_string()
                } else {
                    "I do not have stored episodes in recent memory yet.".to_string()
                }
            }
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::RecallEpisodic { modality_filter },
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    }

    let lang_code = lang.as_str();
    let is_pt = lang_code == "pt";
    let is_es = lang_code == "es";
    let is_de = lang_code == "de";
    let formatted: Vec<String> = recalled_items
        .iter()
        .map(|(_, lbl, ep)| {
            if is_pt || is_es {
                format!("{lbl} (época {ep})")
            } else if is_de {
                format!("{lbl} (Epoche {ep})")
            } else {
                format!("{lbl} (epoch {ep})")
            }
        })
        .collect();
    let target_concept = recalled_items.first().map(|(cid, _, _)| *cid);
    let answer = match modality_filter.as_ref().map(|m| m.as_str()) {
        Some("vision") => {
            if is_pt {
                format!("vi recentemente: {}.", formatted.join(", "))
            } else if is_es {
                format!("antes vi: {}.", formatted.join(", "))
            } else if is_de {
                format!("vorhin habe ich gesehen: {}.", formatted.join(", "))
            } else {
                format!("earlier I saw: {}.", formatted.join(", "))
            }
        }
        Some("audio") => {
            if is_pt {
                format!("ouvi recentemente: {}.", formatted.join(", "))
            } else if is_es {
                format!("antes escuché: {}.", formatted.join(", "))
            } else if is_de {
                format!("vorhin habe ich gehört: {}.", formatted.join(", "))
            } else {
                format!("earlier I heard: {}.", formatted.join(", "))
            }
        }
        _ => {
            if is_pt {
                format!("lembro-me recentemente de: {}.", formatted.join(", "))
            } else if is_es {
                format!("recuerdo recientemente: {}.", formatted.join(", "))
            } else if is_de {
                format!("ich erinnere mich an: {}.", formatted.join(", "))
            } else {
                format!("I remember experiencing: {}.", formatted.join(", "))
            }
        }
    };

    MemoryQaResult {
        kind: MemoryQueryKind::RecallEpisodic { modality_filter },
        answer,
        active_concepts,
        target_concept,
        grounded: true,
        polarity: None,
    }
}

fn answer_typed_chain_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    kind: &MemoryQueryKind,
    surface: &str,
    target: Option<ConceptId>,
    rel_kinds: &[SemanticRelationKind],
    allow_incoming_causes: bool,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let Some(raw_cid) = target else {
        let answer = if is_pt {
            format!("ainda não tenho fatos relacionais sobre '{surface}' na memória.")
        } else {
            format!("I do not have grounded relations about '{surface}' yet.")
        };
        return MemoryQaResult {
            kind: kind.clone(),
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let cid = memory.canonical_id(raw_cid);
    let subj_lbl = clean_label(&memory.label_for(cid, lang));
    let mut active_concepts = vec![(cid, 1.0f32)];
    let forward = memory.relation_chain(cid, rel_kinds, 4);
    let mut fragments = Vec::new();

    if !forward.is_empty() {
        let mut cursor_lbl = subj_lbl.clone();
        for (hop_idx, &(tgt, rel)) in forward.iter().enumerate() {
            let tgt_lbl = clean_label(&memory.label_for(tgt, lang));
            let w = (0.88 - 0.10 * (hop_idx as f32)).clamp(0.50, 0.95);
            if !active_concepts.iter().any(|(c, _)| *c == tgt) {
                active_concepts.push((tgt, w));
            }
            let pred = if is_pt { rel.label_pt() } else { rel.label_en() };
            if hop_idx == 0 {
                fragments.push(format!("{cursor_lbl} {pred} {tgt_lbl}"));
            } else {
                let rel_pron = if is_pt { "que" } else { "which" };
                fragments.push(format!("{rel_pron} {pred} {tgt_lbl}"));
            }
            cursor_lbl = tgt_lbl;
        }
    }

    if fragments.is_empty() && allow_incoming_causes {
        let lang_code = lang.as_str();
        let cause_verb = |rel: SemanticRelationKind| -> &'static str {
            match (lang_code, rel) {
                ("pt", _) => rel.label_pt(),
                ("es", SemanticRelationKind::Causes) => "causa",
                ("es", SemanticRelationKind::DependsOn) => "depende de",
                ("de", SemanticRelationKind::Causes) => "verursacht",
                ("de", SemanticRelationKind::DependsOn) => "hängt ab von",
                _ => rel.label_en(),
            }
        };
        let incoming = memory.incoming_typed_relations_for(
            cid,
            &[SemanticRelationKind::Causes, SemanticRelationKind::DependsOn],
        );
        if let Some(&(cause_cid, rel, _)) = incoming.first() {
            let cause_lbl = clean_label(&memory.label_for(cause_cid, lang));
            active_concepts.push((cause_cid, 0.90));
            let pred = cause_verb(rel);
            fragments.push(format!("{cause_lbl} {pred} {subj_lbl}"));
            let upstream = memory.incoming_typed_relations_for(
                cause_cid,
                &[SemanticRelationKind::Causes, SemanticRelationKind::DependsOn],
            );
            if let Some(&(root_cid, root_rel, _)) = upstream.first() {
                let root_lbl = clean_label(&memory.label_for(root_cid, lang));
                active_concepts.push((root_cid, 0.78));
                let rpred = cause_verb(root_rel);
                fragments.push(format!("{root_lbl} {rpred} {cause_lbl}"));
            }
        }
    }

    if fragments.is_empty() {
        let answer = if is_pt {
            format!("conheço '{subj_lbl}', mas não tenho relações registradas para essa pergunta.")
        } else {
            format!("I know '{subj_lbl}', but I have no stored typed relation answering that yet.")
        };
        return MemoryQaResult {
            kind: kind.clone(),
            answer,
            active_concepts,
            target_concept: Some(cid),
            grounded: false,
            polarity: None,
        };
    }

    MemoryQaResult {
        kind: kind.clone(),
        answer: format!("{}.", fragments.join(", ")),
        active_concepts,
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    }
}

/// Helper formatting how long ago `target` was last experienced against `now_unix_secs`.
fn answer_how_long_ago(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    target: Option<ConceptId>,
    now_unix_secs: u64,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let Some(raw_cid) = target else {
        let answer = if is_pt {
            format!("ainda não conheço '{surface}' nem tenho registro temporal na memória.")
        } else {
            format!("I do not recognize '{surface}' or have a timestamped memory of it yet.")
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::HowLongAgo {
                surface: surface.to_string(),
                target: None,
            },
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let cid = memory.canonical_id(raw_cid);
    let lbl = clean_label(&memory.label_for(cid, lang));
    let mut all_targets = resolve_all_query_targets(memory, lang, surface);
    if !all_targets.contains(&cid) {
        all_targets.insert(0, cid);
    }
    let Some(ep) = memory.latest_episode_hierarchical(&all_targets) else {
        let answer = if is_pt {
            format!("conheço '{lbl}', mas ainda não o observei em nenhum episódio recente.")
        } else {
            format!("I know '{lbl}', but I have not observed it in any stored episode yet.")
        };
        return MemoryQaResult {
            kind: MemoryQueryKind::HowLongAgo {
                surface: surface.to_string(),
                target: Some(cid),
            },
            answer,
            active_concepts: vec![(cid, 0.85)],
            target_concept: Some(cid),
            grounded: false,
            polarity: None,
        };
    };

    let answer = if ep.timestamp_unix_secs > 0 && now_unix_secs >= ep.timestamp_unix_secs {
        let delta = now_unix_secs - ep.timestamp_unix_secs;
        let dur = format_relative_duration(delta, is_pt);
        if is_pt {
            format!("observei '{lbl}' pela última vez {dur} (época {}).", ep.origin_epoch)
        } else {
            format!("I last observed '{lbl}' {dur} (epoch {}).", ep.origin_epoch)
        }
    } else if is_pt {
        format!("observei '{lbl}' na época {} (sem carimbo de tempo real).", ep.origin_epoch)
    } else {
        format!("I observed '{lbl}' at epoch {} (no wall-clock timestamp recorded).", ep.origin_epoch)
    };

    MemoryQaResult {
        kind: MemoryQueryKind::HowLongAgo {
            surface: surface.to_string(),
            target: Some(cid),
        },
        answer,
        active_concepts: vec![(cid, 1.0)],
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    }
}

/// Helper listing concepts observed immediately before or after `target` across episodic traces.
fn answer_happened_relative(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    target: Option<ConceptId>,
    is_before: bool,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let make_kind = |tgt: Option<ConceptId>| {
        if is_before {
            MemoryQueryKind::HappenedBefore {
                surface: surface.to_string(),
                target: tgt,
            }
        } else {
            MemoryQueryKind::HappenedAfter {
                surface: surface.to_string(),
                target: tgt,
            }
        }
    };

    let Some(raw_cid) = target else {
        let answer = if is_pt {
            format!("não encontrei '{surface}' na memória episódica para comparar a ordem temporal.")
        } else {
            format!("I have no episodic record of '{surface}' to check sequence order yet.")
        };
        return MemoryQaResult {
            kind: make_kind(None),
            answer,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let cid = memory.canonical_id(raw_cid);
    let lbl = clean_label(&memory.label_for(cid, lang));
    let mut all_targets = resolve_all_query_targets(memory, lang, surface);
    if !all_targets.contains(&cid) {
        all_targets.insert(0, cid);
    }
    let neighbors = if is_before {
        memory.episodes_before_hierarchical(&all_targets, 3)
    } else {
        memory.episodes_after_hierarchical(&all_targets, 3)
    };

    let mut seen: HashSet<ConceptId> = all_targets.iter().copied().collect();
    seen.insert(cid);
    let mut items: Vec<(ConceptId, String, u64)> = Vec::new();
    let mut active_concepts: Vec<(ConceptId, f32)> = vec![(cid, 0.90)];

    for ep in neighbors {
        let mut ep_concepts = ep.active_concepts.clone();
        ep_concepts.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (raw_neighbor, w) in ep_concepts {
            let nbr_cid = memory.canonical_id(raw_neighbor);
            if !seen.insert(nbr_cid) {
                continue;
            }
            let Some(node) = memory.concept(nbr_cid) else {
                continue;
            };
            if matches!(
                node.canonical_pos,
                PartOfSpeech::Determiner | PartOfSpeech::Conjunction | PartOfSpeech::Pronoun
            ) && node.category == SemanticCategory::Abstract
            {
                continue;
            }
            let nbr_lbl = clean_label(&memory.label_for(nbr_cid, lang));
            items.push((nbr_cid, nbr_lbl, ep.origin_epoch));
            active_concepts.push((nbr_cid, w.clamp(0.55, 1.0)));
            if items.len() >= 4 {
                break;
            }
        }
        if items.len() >= 4 {
            break;
        }
    }

    if items.is_empty() {
        let answer = if is_before {
            if is_pt {
                format!("não há episódios registrados antes de '{lbl}' na memória.")
            } else {
                format!("I have no stored episodes recorded before '{lbl}' yet.")
            }
        } else if is_pt {
            format!("não há episódios registrados depois de '{lbl}' na memória.")
        } else {
            format!("I have no stored episodes recorded after '{lbl}' yet.")
        };
        return MemoryQaResult {
            kind: make_kind(Some(cid)),
            answer,
            active_concepts,
            target_concept: Some(cid),
            grounded: false,
            polarity: None,
        };
    }

    let formatted: Vec<String> = items
        .iter()
        .map(|(_, l, ep)| {
            if is_pt {
                format!("{l} (época {ep})")
            } else {
                format!("{l} (epoch {ep})")
            }
        })
        .collect();
    let answer = if is_before {
        if is_pt {
            format!("antes de '{lbl}', observei: {}.", formatted.join(", "))
        } else {
            format!("before '{lbl}', I observed: {}.", formatted.join(", "))
        }
    } else if is_pt {
        format!("depois de '{lbl}', observei: {}.", formatted.join(", "))
    } else {
        format!("after '{lbl}', I observed: {}.", formatted.join(", "))
    };

    MemoryQaResult {
        kind: make_kind(Some(cid)),
        answer,
        active_concepts,
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    }
}

/// Attempts to answer `text` (in `lang`) directly against [`AssociativeMemory`]'s
/// relational graph (`ConceptRelation`) and episodic Modern Hopfield buffer (`EpisodicTrace`)
/// using the current wall clock.
pub fn try_answer_memory_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
) -> Option<MemoryQaResult> {
    try_answer_memory_query_at(memory, lang, text, current_unix_secs())
}

/// Attempts to answer `text` (in `lang`) against [`AssociativeMemory`] at explicit Unix clock
/// timestamp `now_unix_secs` (enabling deterministic relative-time Q&A testing).
pub fn try_answer_memory_query_at(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    now_unix_secs: u64,
) -> Option<MemoryQaResult> {
    try_answer_memory_query_at_with_topic(memory, lang, text, now_unix_secs, &[], &[])
}

pub fn try_answer_memory_query_at_with_topic(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    now_unix_secs: u64,
    topic_vec: &[f32],
    topic_neighbors: &[(ConceptId, f32)],
) -> Option<MemoryQaResult> {
    let (kind, query_lang) = parse_memory_query(memory, lang, text)?;
    let has_topic = !topic_vec.is_empty() || !topic_neighbors.is_empty();
    let res = match &kind {
        MemoryQueryKind::DefineConcept { surface, target } => {
            let resolved_target = if has_topic {
                resolve_query_target_with_topic(
                    memory,
                    &query_lang,
                    surface,
                    topic_vec,
                    topic_neighbors,
                )
                .or(*target)
            } else {
                *target
            };
            answer_define_concept(memory, &query_lang, surface, resolved_target)
        }
        MemoryQueryKind::ExamplesOfCategory { surface, target } => {
            answer_examples_of_category(memory, &query_lang, surface, *target)
        }
        MemoryQueryKind::WhyCauses { surface, target } => answer_typed_chain_query(
            memory,
            &query_lang,
            &kind,
            surface,
            *target,
            &[SemanticRelationKind::Causes, SemanticRelationKind::DependsOn],
            true,
        ),
        MemoryQueryKind::WhereLocated { surface, target } => {
            // Current-conversation episodic location takes precedence over static dictionary
            // PartOf/Meronym edges (e.g. "apple" placed in garden overrides `apple PartOf tree`, M39).
            if let Some(cur_ep_res) =
                answer_episodic_location_scoped(memory, &query_lang, surface, *target, true)
            {
                cur_ep_res
            } else {
                let static_res = answer_typed_chain_query(
                    memory,
                    &query_lang,
                    &kind,
                    surface,
                    *target,
                    &[
                        SemanticRelationKind::LocatedIn,
                        SemanticRelationKind::PartOf,
                        SemanticRelationKind::Meronym,
                    ],
                    false,
                );
                if static_res.grounded {
                    static_res
                } else if let Some(ep_res) =
                    answer_episodic_location_scoped(memory, &query_lang, surface, *target, false)
                {
                    ep_res
                } else {
                    static_res
                }
            }
        }
        MemoryQueryKind::WhereLocatedBefore {
            entity_surface,
            entity,
            ref_surface,
            ref_loc,
        } => answer_episodic_location_before(
            memory,
            &query_lang,
            entity_surface,
            *entity,
            ref_surface,
            *ref_loc,
        ),
        MemoryQueryKind::WhatHas { surface, target } => answer_typed_chain_query(
            memory,
            &query_lang,
            &kind,
            surface,
            *target,
            &[
                SemanticRelationKind::HasProperty,
                SemanticRelationKind::PartOf,
                SemanticRelationKind::DependsOn,
            ],
            false,
        ),
        MemoryQueryKind::WhatUsedFor { surface, target } => answer_typed_chain_query(
            memory,
            &query_lang,
            &kind,
            surface,
            *target,
            &[SemanticRelationKind::UsedFor, SemanticRelationKind::Causes],
            false,
        ),
        MemoryQueryKind::RecallEpisodic { modality_filter } => {
            answer_recall_episodic(memory, &query_lang, modality_filter.clone())
        }
        MemoryQueryKind::HowLongAgo { surface, target } => {
            answer_how_long_ago(memory, &query_lang, surface, *target, now_unix_secs)
        }
        MemoryQueryKind::HappenedBefore { surface, target } => {
            answer_happened_relative(memory, &query_lang, surface, *target, true)
        }
        MemoryQueryKind::HappenedAfter { surface, target } => {
            answer_happened_relative(memory, &query_lang, surface, *target, false)
        }
        MemoryQueryKind::ConnectConcepts {
            a_surface,
            a,
            b_surface,
            b,
        } => answer_connect_concepts(memory, &query_lang, a_surface, *a, b_surface, *b),
        MemoryQueryKind::SolveAnalogy {
            a_surface,
            a,
            b_surface,
            b,
            c_surface,
            c,
        } => answer_solve_analogy(
            memory,
            &query_lang,
            a_surface,
            *a,
            b_surface,
            *b,
            c_surface,
            *c,
        ),
        MemoryQueryKind::VerifyYesNoLocation {
            entity_surface,
            entity,
            loc_surface,
            loc,
        } => answer_verify_yes_no_location(
            memory,
            &query_lang,
            entity_surface,
            *entity,
            loc_surface,
            *loc,
        ),
        MemoryQueryKind::VerifyYesNoRelation {
            subject_surface,
            subject,
            target_surface,
            target,
        } => answer_verify_yes_no_relation(
            memory,
            &query_lang,
            subject_surface,
            *subject,
            target_surface,
            *target,
        ),
        MemoryQueryKind::PredicativeQuery {
            subject_surface,
            subject,
            predicate_cue,
        } => answer_predicative_query(
            memory,
            &query_lang,
            subject_surface,
            *subject,
            predicate_cue,
        ),
        MemoryQueryKind::HowManyCarrying {
            agent_surface,
            agent,
        } => answer_how_many_carrying(memory, &query_lang, agent_surface, *agent),
        MemoryQueryKind::WhatCarrying {
            agent_surface,
            agent,
        } => answer_what_carrying(memory, &query_lang, agent_surface, *agent),
        MemoryQueryKind::TransferQuery {
            ask,
            agent_surface,
            object_surface,
            recipient_surface,
        } => answer_transfer_query(
            memory,
            &query_lang,
            *ask,
            agent_surface.as_deref(),
            object_surface.as_deref(),
            recipient_surface.as_deref(),
        ),
        MemoryQueryKind::SpatialLookup {
            reference_surface,
            dir,
            subject_is_reference,
        } => answer_spatial_lookup(memory, &query_lang, reference_surface, *dir, *subject_is_reference),
        MemoryQueryKind::VerifySpatialRelation {
            subject_surface,
            target_surface,
            cue,
        } => answer_verify_spatial_relation(memory, &query_lang, subject_surface, target_surface, *cue),
        MemoryQueryKind::FindPath {
            from_surface,
            to_surface,
        } => answer_find_path(memory, &query_lang, from_surface, to_surface),
        MemoryQueryKind::AttributeQuery {
            entity_surface,
            entity,
        } => answer_attribute_query(memory, &query_lang, entity_surface, *entity),
        MemoryQueryKind::WhereWillGo {
            agent_surface,
            agent,
        } => answer_where_will_go(memory, &query_lang, agent_surface, *agent),
        MemoryQueryKind::WhyDidAction {
            agent_surface,
            target_surface,
            is_acquire,
        } => answer_why_did_action(memory, &query_lang, agent_surface, target_surface, *is_acquire),
    };
    Some(res)
}

/// Attempts to answer `text` (in `lang`) against [`AssociativeMemory`] using both the standard
/// EN/PT query parser and declarative [`GrammarRuleStore`] `QuestionSchemaRule`s for any
/// immersed L3 language (`M65`, zero hardcoded L3 question templates).
pub fn try_answer_memory_query_with_grammar(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    now_unix_secs: u64,
    grammar: &GrammarRuleStore,
) -> Option<MemoryQaResult> {
    try_answer_memory_query_with_grammar_and_topic(
        memory,
        lang,
        text,
        now_unix_secs,
        grammar,
        &[],
        &[],
    )
}

pub fn try_answer_memory_query_with_grammar_and_topic(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    now_unix_secs: u64,
    grammar: &GrammarRuleStore,
    topic_vec: &[f32],
    topic_neighbors: &[(ConceptId, f32)],
) -> Option<MemoryQaResult> {
    if let Some(res) = try_answer_memory_query_at_with_topic(
        memory,
        lang,
        text,
        now_unix_secs,
        topic_vec,
        topic_neighbors,
    ) {
        return Some(res);
    }
    let norm = normalize_discourse_text_with_grammar(text, lang, false, grammar);
    let tokens = neuroaxis_core::tokenize_words(&norm.normalized);
    let (prefix_len, intent) = grammar.match_question_schema(lang, &tokens)?;
    let target_slice = grammar.strip_leading_determiner(lang, &tokens[prefix_len..]);
    let head_tok = target_slice.last()?;
    let has_topic = !topic_vec.is_empty() || !topic_neighbors.is_empty();

    // Resolve target concept in `lang` (exact lookup, then MDL morphology suffixes).
    let mut target_cid = if has_topic {
        memory
            .resolve_lexeme_with_topic(lang, head_tok, None, topic_vec, topic_neighbors)
            .first()
            .map(|&(c, _, _)| memory.canonical_id(c))
    } else {
        memory
            .resolve_lexeme(lang, head_tok)
            .first()
            .map(|&(c, _)| memory.canonical_id(c))
    };
    if target_cid.is_none() {
        for suf in grammar.morphology_suffixes_for(lang) {
            if let Some(stem) = head_tok.strip_suffix(suf) {
                if stem.chars().count() >= 3 {
                    let hit = if has_topic {
                        memory
                            .resolve_lexeme_with_topic(lang, stem, None, topic_vec, topic_neighbors)
                            .first()
                            .map(|&(c, _, _)| memory.canonical_id(c))
                    } else {
                        memory
                            .resolve_lexeme(lang, stem)
                            .first()
                            .map(|&(c, _)| memory.canonical_id(c))
                    };
                    if let Some(c) = hit {
                        target_cid = Some(c);
                        break;
                    }
                }
            }
        }
    }

    let (rels, kind): (&[SemanticRelationKind], MemoryQueryKind) = match intent {
        "define" => (
            &[SemanticRelationKind::Hypernym, SemanticRelationKind::Similar],
            MemoryQueryKind::DefineConcept {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        "locate" => (
            &[
                SemanticRelationKind::LocatedIn,
                SemanticRelationKind::PartOf,
                SemanticRelationKind::Meronym,
            ],
            MemoryQueryKind::WhereLocated {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        "why" => (
            &[SemanticRelationKind::Causes, SemanticRelationKind::DependsOn],
            MemoryQueryKind::WhyCauses {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        "has" => (
            &[
                SemanticRelationKind::HasProperty,
                SemanticRelationKind::PartOf,
            ],
            MemoryQueryKind::WhatHas {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        "used_for" => (
            &[SemanticRelationKind::UsedFor, SemanticRelationKind::Causes],
            MemoryQueryKind::WhatUsedFor {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        "part_of" => (
            &[SemanticRelationKind::PartOf, SemanticRelationKind::LocatedIn],
            MemoryQueryKind::WhereLocated {
                surface: head_tok.clone(),
                target: target_cid,
            },
        ),
        _ => return None,
    };

    let Some(cid) = target_cid else {
        return Some(MemoryQaResult {
            kind,
            answer: format!("? {head_tok}"),
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        });
    };

    let subj_label = {
        let l = memory.label_for(cid, lang);
        if l.is_empty() || l.starts_with('#') {
            head_tok.clone()
        } else {
            clean_label(&l)
        }
    };

    // Prefer direct outgoing typed relations, falling back to incoming Causes for `"why"`.
    let mut best_edge: Option<(SemanticRelationKind, ConceptId, f32)> = None;
    for &(rel, tgt, w) in &memory.typed_relations_for(cid) {
        if rels.contains(&rel) && best_edge.is_none_or(|(_, _, bw)| w > bw) {
            best_edge = Some((rel, memory.canonical_id(tgt), w));
        }
    }
    if best_edge.is_none() && intent == "why" {
        for &(src, rel, w) in &memory.incoming_typed_relations_for(cid, rels) {
            if best_edge.is_none_or(|(_, _, bw)| w > bw) {
                best_edge = Some((rel, memory.canonical_id(src), w));
            }
        }
    }

    if let Some((rel_kind, obj_cid, _)) = best_edge {
        let obj_label = clean_label(&memory.label_for(obj_cid, lang));
        let rel_pat = grammar
            .best_relation_pattern_for(lang, rel_kind, false)
            .unwrap_or_else(|| "->".to_string());
        let answer = if intent == "why"
            && memory
                .incoming_typed_relations_for(cid, rels)
                .iter()
                .any(|&(s, r, _)| r == rel_kind && memory.canonical_id(s) == obj_cid)
        {
            format!("{obj_label} {rel_pat} {subj_label}.")
        } else {
            format!("{subj_label} {rel_pat} {obj_label}.")
        };
        Some(MemoryQaResult {
            kind,
            answer,
            active_concepts: vec![(cid, 1.0), (obj_cid, 0.90)],
            target_concept: Some(cid),
            grounded: true,
            polarity: None,
        })
    } else {
        Some(MemoryQaResult {
            kind,
            answer: format!("? {subj_label}"),
            active_concepts: vec![(cid, 0.7)],
            target_concept: Some(cid),
            grounded: false,
            polarity: None,
        })
    }
}

fn episode_contains_any(
    memory: &AssociativeMemory,
    ep: &neuroaxis_memory::EpisodicTrace,
    targets: &[ConceptId],
) -> bool {
    ep.active_concepts
        .iter()
        .any(|&(cid, _)| targets.contains(&memory.canonical_id(cid)))
}

fn episode_top_category_concept(
    memory: &AssociativeMemory,
    ep: &neuroaxis_memory::EpisodicTrace,
    category: SemanticCategory,
    exclude: &[ConceptId],
) -> Option<(ConceptId, f32)> {
    let mut best: Option<(ConceptId, f32)> = None;
    for &(raw_cid, w) in &ep.active_concepts {
        let cid = memory.canonical_id(raw_cid);
        if exclude.contains(&cid) || memory.is_quarantined(cid) {
            continue;
        }
        if let Some(node) = memory.concept(cid) {
            if node.category == category && best.is_none_or(|(_, bw)| w > bw) {
                best = Some((cid, w));
            }
        }
    }
    best
}

/// Pure temporal-precedence episodic fallback for `WhereLocated`:
/// 1) Resolves the most recent episode pairing `target` with a `Location` (preferring `EpisodeRoles`).
/// 2) For carried objects, traverses carrier co-occurrence (`object -> Agent -> Location`).
fn answer_episodic_location_scoped(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
    target: Option<ConceptId>,
    current_doc_only: bool,
) -> Option<MemoryQaResult> {
    let raw_cid = target?;
    let cid = memory.canonical_id(raw_cid);
    let mut all_targets = resolve_all_query_targets(memory, lang, surface);
    if !all_targets.contains(&cid) {
        all_targets.insert(0, cid);
    }
    let is_pt = lang.as_str() == "pt";
    let lbl = if !surface.trim().is_empty() {
        surface.trim().to_string()
    } else {
        clean_label(&memory.label_for(cid, lang))
    };

    if let Some(hit) = crate::reasoning::resolve_episodic_entity_location_detailed(
        memory,
        lang,
        &all_targets,
        Some(surface),
        current_doc_only,
    ) {
        let loc_cid = hit.location_cid;
        let loc_epoch = hit.epoch;
        let loc_w = hit.weight;
        let loc_lbl = hit
            .location_surface
            .unwrap_or_else(|| clean_label(&memory.label_for(loc_cid, lang)));
        let is_physical_obj = memory
            .concept(cid)
            .is_some_and(|n| n.category == SemanticCategory::PhysicalObject);
        let (answer, active_concepts) = if is_physical_obj {
            if let Some(carrier_cid) = hit.carrier {
                let carrier_lbl = hit
                    .carrier_surface
                    .unwrap_or_else(|| clean_label(&memory.label_for(carrier_cid, lang)));
                let ans = if is_pt {
                    format!("{lbl} estava com {carrier_lbl} em {loc_lbl} (época {loc_epoch}).")
                } else {
                    format!("{lbl} was last with {carrier_lbl} at {loc_lbl} (epoch {loc_epoch}).")
                };
                (
                    ans,
                    vec![
                        (cid, 0.95),
                        (loc_cid, loc_w.clamp(0.75, 1.0)),
                        (carrier_cid, 0.80),
                    ],
                )
            } else {
                let ans = if is_pt {
                    format!("{lbl} foi visto por último em {loc_lbl} (época {loc_epoch}).")
                } else {
                    format!("{lbl} was last seen at {loc_lbl} (epoch {loc_epoch}).")
                };
                (ans, vec![(cid, 0.95), (loc_cid, loc_w.clamp(0.75, 1.0))])
            }
        } else {
            let ans = if is_pt {
                format!("{lbl} foi visto por último em {loc_lbl} (época {loc_epoch}).")
            } else {
                format!("{lbl} was last seen at {loc_lbl} (epoch {loc_epoch}).")
            };
            (ans, vec![(cid, 0.95), (loc_cid, loc_w.clamp(0.75, 1.0))])
        };
        return Some(MemoryQaResult {
            kind: MemoryQueryKind::WhereLocated {
                surface: surface.to_string(),
                target: Some(cid),
            },
            answer,
            active_concepts,
            target_concept: Some(cid),
            grounded: true,
            polarity: None,
        });
    }

    if current_doc_only {
        return None;
    }

    let latest_direct_loc = memory.episodes().iter().rev().find_map(|ep| {
        if !episode_contains_any(memory, ep, &all_targets) {
            return None;
        }
        let (loc_cid, loc_w) =
            episode_top_category_concept(memory, ep, SemanticCategory::Location, &all_targets)?;
        Some((ep.origin_epoch, loc_cid, loc_w))
    });

    let (loc_epoch, loc_cid, loc_w) = latest_direct_loc?;
    let loc_lbl = clean_label(&memory.label_for(loc_cid, lang));
    let answer = if is_pt {
        format!("{lbl} foi visto por último em {loc_lbl} (época {loc_epoch}).")
    } else {
        format!("{lbl} was last seen at {loc_lbl} (epoch {loc_epoch}).")
    };
    Some(MemoryQaResult {
        kind: MemoryQueryKind::WhereLocated {
            surface: surface.to_string(),
            target: Some(cid),
        },
        answer,
        active_concepts: vec![(cid, 0.95), (loc_cid, loc_w.clamp(0.75, 1.0))],
        target_concept: Some(cid),
        grounded: true,
        polarity: None,
    })
}

fn episode_temporal_order_rank(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ep: &neuroaxis_memory::EpisodicTrace,
) -> Option<i32> {
    let en = LanguageTag::en();
    let check_en = lang.as_str() != "en";
    for &(raw_cid, _) in &ep.active_concepts {
        let cid = memory.canonical_id(raw_cid);
        let check_lbl = |lbl: &str| -> Option<i32> {
            match lbl.trim().to_ascii_lowercase().as_str() {
                "yesterday" | "ontem" => Some(1),
                "morning" | "manhã" | "manha" => Some(2),
                "afternoon" | "tarde" => Some(3),
                "evening" | "night" | "noite" => Some(4),
                _ => None,
            }
        };
        if let Some(rank) = check_lbl(&memory.label_for(cid, lang)) {
            return Some(rank);
        }
        if check_en {
            if let Some(rank) = check_lbl(&memory.label_for(cid, &en)) {
                return Some(rank);
            }
        }
    }
    None
}

fn answer_connect_concepts(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    a_surface: &str,
    a: Option<ConceptId>,
    b_surface: &str,
    b: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let kind = MemoryQueryKind::ConnectConcepts {
        a_surface: a_surface.to_string(),
        a,
        b_surface: b_surface.to_string(),
        b,
    };
    let (Some(raw_a), Some(raw_b)) = (a, b) else {
        let answer = if is_pt {
            format!("ainda não conheço '{a_surface}' e '{b_surface}' o suficiente para conectá-los.")
        } else {
            format!("I do not know both '{a_surface}' and '{b_surface}' well enough to connect them yet.")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: Vec::new(),
            target_concept: a.or(b),
            grounded: false,
            polarity: None,
        };
    };
    let ca = memory.canonical_id(raw_a);
    let cb = memory.canonical_id(raw_b);
    let lang_code = lang.as_str();
    let collect_rels = |cid: ConceptId| -> Vec<(SemanticRelationKind, ConceptId, String)> {
        let mut out = Vec::new();
        for r in memory.all_relations_for(cid) {
            if !r.is_confirmed() || memory.canonical_id(r.subject) != cid {
                continue;
            }
            if !matches!(
                r.relation,
                SemanticRelationKind::Hypernym
                    | SemanticRelationKind::HasProperty
                    | SemanticRelationKind::LocatedIn
                    | SemanticRelationKind::UsedFor
                    | SemanticRelationKind::PartOf
            ) {
                continue;
            }
            let tid = memory.canonical_id(r.target);
            if tid == cid {
                continue;
            }
            let lbl = clean_label(&memory.label_for(tid, lang));
            if !lbl.is_empty() && !out.iter().any(|(_, id, _)| *id == tid) {
                out.push((r.relation, tid, lbl));
            }
        }
        out
    };
    let rels_a = collect_rels(ca);
    let rels_b = collect_rels(cb);
    let mut shared: Vec<(ConceptId, String)> = Vec::new();
    let mut only_a: Vec<(ConceptId, String)> = Vec::new();
    let mut only_b: Vec<(ConceptId, String)> = Vec::new();
    for (rel_a, tid_a, lbl_a) in &rels_a {
        if rels_b.iter().any(|(rel_b, tid_b, _)| tid_b == tid_a && rel_b == rel_a) {
            shared.push((*tid_a, lbl_a.clone()));
        } else {
            only_a.push((*tid_a, lbl_a.clone()));
        }
    }
    for (rel_b, tid_b, lbl_b) in &rels_b {
        if !rels_a.iter().any(|(rel_a, tid_a, _)| tid_a == tid_b && rel_a == rel_b) {
            only_b.push((*tid_b, lbl_b.clone()));
        }
    }
    if !shared.is_empty() || !only_a.is_empty() || !only_b.is_empty() {
        let a_lbl = clean_label(&memory.label_for(ca, lang));
        let b_lbl = clean_label(&memory.label_for(cb, lang));
        let mut active = vec![(ca, 1.0), (cb, 0.95)];
        for &(tid, _) in shared.iter().chain(only_a.iter()).chain(only_b.iter()).take(6) {
            if !active.iter().any(|(c, _)| *c == tid) {
                active.push((tid, 0.80));
            }
        }
        let mut clauses = Vec::new();
        if !shared.is_empty() {
            let s_txt = shared.iter().take(2).map(|(_, l)| l.as_str()).collect::<Vec<_>>().join(", ");
            clauses.push(match lang_code {
                "pt" => format!("{a_lbl} e {b_lbl} compartilham {s_txt}"),
                "es" => format!("{a_lbl} y {b_lbl} comparten {s_txt}"),
                "de" => format!("{a_lbl} und {b_lbl} teilen {s_txt}"),
                _ => format!("both {a_lbl} and {b_lbl} share {s_txt}"),
            });
        }
        if !only_a.is_empty() || !only_b.is_empty() {
            let a_txt = only_a.iter().take(2).map(|(_, l)| l.as_str()).collect::<Vec<_>>().join(", ");
            let b_txt = only_b.iter().take(2).map(|(_, l)| l.as_str()).collect::<Vec<_>>().join(", ");
            let diff = match (lang_code, a_txt.is_empty(), b_txt.is_empty()) {
                ("pt", false, false) => format!("{a_lbl} é {a_txt}, enquanto {b_lbl} é {b_txt}"),
                ("es", false, false) => format!("{a_lbl} es {a_txt}, mientras que {b_lbl} es {b_txt}"),
                ("de", false, false) => format!("{a_lbl} ist {a_txt}, während {b_lbl} {b_txt} ist"),
                (_, false, false) => format!("{a_lbl} is {a_txt}, while {b_lbl} is {b_txt}"),
                ("pt", false, true) => format!("{a_lbl} é {a_txt}"),
                ("es", false, true) => format!("{a_lbl} es {a_txt}"),
                ("de", false, true) => format!("{a_lbl} ist {a_txt}"),
                (_, false, true) => format!("{a_lbl} is {a_txt}"),
                ("pt", true, false) => format!("{b_lbl} é {b_txt}"),
                ("es", true, false) => format!("{b_lbl} es {b_txt}"),
                ("de", true, false) => format!("{b_lbl} ist {b_txt}"),
                (_, true, false) => format!("{b_lbl} is {b_txt}"),
                _ => String::new(),
            };
            if !diff.is_empty() {
                clauses.push(diff);
            }
        }
        return MemoryQaResult {
            kind,
            answer: format!("{}.", clauses.join("; ")),
            active_concepts: active,
            target_concept: Some(ca),
            grounded: true,
            polarity: None,
        };
    }
    let chain = crate::reasoning::AbstractReasoner::infer_transitive_path(memory, ca, cb, 4, lang)
        .or_else(|| {
            crate::reasoning::AbstractReasoner::infer_transitive_path(memory, cb, ca, 4, lang)
        });
    if let Some(ch) = chain {
        let mut active = vec![(ca, 0.95), (cb, 0.90)];
        for step in &ch.steps {
            if !active.iter().any(|(c, _)| *c == step.to) {
                active.push((step.to, 0.78));
            }
        }
        let answer = if is_pt {
            format!("{} (confiança {:.2}).", ch.explanation, ch.confidence)
        } else {
            format!("{} (confidence {:.2}).", ch.explanation, ch.confidence)
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: active,
            target_concept: Some(ca),
            grounded: true,
            polarity: None,
        };
    }
    let answer = if is_pt {
        format!("não encontrei caminho relacional entre '{a_surface}' e '{b_surface}'.")
    } else {
        format!("I found no stored relational path connecting '{a_surface}' and '{b_surface}'.")
    };
    MemoryQaResult {
        kind,
        answer,
        active_concepts: vec![(ca, 0.8), (cb, 0.8)],
        target_concept: Some(ca),
        grounded: false,
        polarity: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn answer_solve_analogy(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    a_surface: &str,
    a: Option<ConceptId>,
    b_surface: &str,
    b: Option<ConceptId>,
    c_surface: &str,
    c: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let kind = MemoryQueryKind::SolveAnalogy {
        a_surface: a_surface.to_string(),
        a,
        b_surface: b_surface.to_string(),
        b,
        c_surface: c_surface.to_string(),
        c,
    };
    let (Some(ra), Some(rb), Some(rc)) = (a, b, c) else {
        let answer = if is_pt {
            format!("não reconheço todos os conceitos da analogia '{a_surface}:{b_surface} :: {c_surface}:?'.")
        } else {
            format!("I do not recognize all concepts in '{a_surface} : {b_surface} :: {c_surface} : ?'.")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: Vec::new(),
            target_concept: c.or(a),
            grounded: false,
            polarity: None,
        };
    };
    let ca = memory.canonical_id(ra);
    let cb = memory.canonical_id(rb);
    let cc = memory.canonical_id(rc);
    if let Some(res) = crate::reasoning::AbstractReasoner::infer_analogy(memory, ca, cb, cc, lang) {
        let answer = if is_pt {
            format!("{} (escore {:.2}).", res.explanation, res.score)
        } else {
            format!("{} (score {:.2}).", res.explanation, res.score)
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: vec![(cc, 0.95), (res.target, 0.92), (ca, 0.70), (cb, 0.70)],
            target_concept: Some(res.target),
            grounded: true,
            polarity: None,
        };
    }
    let answer = if is_pt {
        format!("não encontrei analogia fundamentada para '{a_surface}:{b_surface} :: {c_surface}:?'.")
    } else {
        format!("I could not find a grounded analogy for '{a_surface} : {b_surface} :: {c_surface} : ?'.")
    };
    MemoryQaResult {
        kind,
        answer,
        active_concepts: vec![(ca, 0.75), (cb, 0.75), (cc, 0.85)],
        target_concept: Some(cc),
        grounded: false,
        polarity: None,
    }
}

/// Resolves `"where was <entity> before <ref_loc>?"` from chronologically ordered
/// `EpisodicTrace` sequences (honoring explicit temporal anchors like `yesterday < morning < afternoon < evening`
/// and unifying mid-story provisional sense fissions).
fn answer_episodic_location_before(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    entity_surface: &str,
    entity: Option<ConceptId>,
    ref_surface: &str,
    ref_loc: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let kind = MemoryQueryKind::WhereLocatedBefore {
        entity_surface: entity_surface.to_string(),
        entity,
        ref_surface: ref_surface.to_string(),
        ref_loc,
    };

    let (Some(raw_ent), Some(raw_ref)) = (entity, ref_loc) else {
        let answer = if is_pt {
            format!("não encontrei episódios anteriores de '{entity_surface}' antes de '{ref_surface}'.")
        } else {
            format!("I have no episodic location record for '{entity_surface}' before '{ref_surface}'.")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: Vec::new(),
            target_concept: entity,
            grounded: false,
            polarity: None,
        };
    };

    let ent_cid = crate::reasoning::resolve_world_entity_sense(memory, lang, raw_ent)
        .map(|(c, _)| c)
        .unwrap_or_else(|| memory.canonical_id(raw_ent));
    let ref_cid = crate::reasoning::resolve_world_entity_sense(memory, lang, raw_ref)
        .map(|(c, _)| c)
        .unwrap_or_else(|| memory.canonical_id(raw_ref));
    let mut ent_targets = resolve_all_query_targets(memory, lang, entity_surface);
    if !ent_targets.contains(&ent_cid) {
        ent_targets.insert(0, ent_cid);
    }
    let mut ref_targets = resolve_all_query_targets(memory, lang, ref_surface);
    if !ref_targets.contains(&ref_cid) {
        ref_targets.insert(0, ref_cid);
    }
    let mut exclude = ent_targets.clone();
    exclude.extend_from_slice(&ref_targets);

    // Collect every episodic location observation of `ent_targets`, preferring the current
    // active document/discourse sequence (`M39`) and `EpisodeRoles` surface bindings.
    let ent_surf_low = entity_surface.trim().to_ascii_lowercase();
    let ref_surf_low = ref_surface.trim().to_ascii_lowercase();
    type LocBeforeObs = (Option<i32>, u64, ConceptId, f32, Option<String>);
    let collect_obs = |doc_filter: Option<u64>| -> Vec<LocBeforeObs> {
        let mut out = Vec::new();
        for ep in memory.episodes() {
            if let Some(ds) = doc_filter {
                if ep.document_seq != ds {
                    continue;
                }
            }
            let role_ent_match = ep
                .roles
                .agent
                .is_some_and(|c| ent_targets.contains(&memory.canonical_id(c)))
                || ep
                    .roles
                    .object
                    .is_some_and(|c| ent_targets.contains(&memory.canonical_id(c)))
                || ep
                    .roles
                    .agent_surface
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case(&ent_surf_low))
                || ep.roles.extra_agents.iter().any(|(c, s)| {
                    ent_targets.contains(&memory.canonical_id(*c))
                        || s.eq_ignore_ascii_case(&ent_surf_low)
                });
            let has_ent = role_ent_match
                || episode_contains_any(memory, ep, &ent_targets)
                || ep.active_concepts.iter().any(|&(rc, _)| {
                    crate::reasoning::resolve_world_entity_sense(memory, lang, rc)
                        .is_some_and(|(c, _)| ent_targets.contains(&c))
                });
            if !has_ent {
                continue;
            }
            let (loc_cid, loc_w, loc_surf) = if let Some(rloc) = ep.roles.location {
                let lc = crate::reasoning::resolve_world_entity_sense(memory, lang, rloc)
                    .map(|(c, _)| c)
                    .unwrap_or_else(|| memory.canonical_id(rloc));
                (lc, 1.0f32, ep.roles.location_surface.clone())
            } else {
                let mut best_loc: Option<(ConceptId, f32)> = None;
                for &(rc, w) in &ep.active_concepts {
                    if let Some((lc, cat)) =
                        crate::reasoning::resolve_world_entity_sense(memory, lang, rc)
                    {
                        if cat == SemanticCategory::Location
                            && !ent_targets.contains(&lc)
                            && best_loc.is_none_or(|(_, bw)| w > bw)
                        {
                            best_loc = Some((lc, w));
                        }
                    }
                }
                let Some((lc, lw)) = best_loc.or_else(|| {
                    episode_top_category_concept(memory, ep, SemanticCategory::Location, &ent_targets)
                }) else {
                    continue;
                };
                (lc, lw, None)
            };
            let t_rank = ep
                .roles
                .temporal_rank
                .map(i32::from)
                .or_else(|| episode_temporal_order_rank(memory, lang, ep));
            out.push((t_rank, ep.origin_epoch, loc_cid, loc_w, loc_surf));
        }
        out
    };

    let cur_doc = memory.current_document_seq();
    let mut obs = if cur_doc > 0 {
        let doc_obs = collect_obs(Some(cur_doc));
        if doc_obs.is_empty() {
            collect_obs(None)
        } else {
            doc_obs
        }
    } else {
        collect_obs(None)
    };

    let any_temporal = obs.iter().any(|(r, _, _, _, _)| r.is_some());
    if any_temporal {
        obs.sort_by_key(|(r, ep_num, _, _, _)| (r.unwrap_or(i32::MAX), *ep_num));
    }

    let is_ref_match = |lc: ConceptId, lsurf: Option<&str>| -> bool {
        lc == ref_cid
            || ref_targets.contains(&lc)
            || lsurf.is_some_and(|s| s.eq_ignore_ascii_case(&ref_surf_low))
    };

    let ref_pos = obs
        .iter()
        .rposition(|(_, _, loc_cid, _, lsurf)| is_ref_match(*loc_cid, lsurf.as_deref()));

    if let Some(rp) = ref_pos {
        if let Some((_, prev_epoch, prev_loc_cid, prev_w, prev_surf)) = obs[..rp]
            .iter()
            .rev()
            .find(|(_, _, lc, _, lsurf)| !is_ref_match(*lc, lsurf.as_deref()) && !exclude.contains(lc))
        {
            let ent_lbl = if !entity_surface.trim().is_empty() {
                entity_surface.trim().to_string()
            } else {
                clean_label(&memory.label_for(ent_cid, lang))
            };
            let ref_lbl = if !ref_surface.trim().is_empty() {
                ref_surface.trim().to_string()
            } else {
                clean_label(&memory.label_for(ref_cid, lang))
            };
            let prev_lbl = prev_surf
                .clone()
                .unwrap_or_else(|| clean_label(&memory.label_for(*prev_loc_cid, lang)));
            let answer = if is_pt {
                format!(
                    "antes de {ref_lbl}, {ent_lbl} esteve em {prev_lbl} (época {prev_epoch})."
                )
            } else {
                format!(
                    "before {ref_lbl}, {ent_lbl} was at {prev_lbl} (epoch {prev_epoch})."
                )
            };
            return MemoryQaResult {
                kind,
                answer,
                active_concepts: vec![
                    (ent_cid, 0.90),
                    (*prev_loc_cid, prev_w.clamp(0.75, 1.0)),
                    (ref_cid, 0.70),
                ],
                target_concept: Some(ent_cid),
                grounded: true,
                polarity: None,
            };
        }
    }

    // Carrier-aware causal location history fallback (`M49`): handles objects transported by
    // agents (`"Where was the apple before the bathroom?"`) as well as direct agent movement
    // when explicit temporal-rank cues are absent.
    if !any_temporal {
        let ws = if cur_doc > 0 {
            let doc_ws = crate::reasoning::trace_episodic_world_state_with_doc_filter(
                memory,
                lang,
                Some(cur_doc),
            );
            if doc_ws.entity_location_history.is_empty() {
                crate::reasoning::trace_episodic_world_state_with_doc_filter(memory, lang, None)
            } else {
                doc_ws
            }
        } else {
            crate::reasoning::trace_episodic_world_state_with_doc_filter(memory, lang, None)
        };
        let mut hist_candidates: Vec<ConceptId> = Vec::new();
        if let Some(&sc) = ws.surface_to_entity.get(&ent_surf_low) {
            hist_candidates.push(sc);
        }
        for &t in &ent_targets {
            if !hist_candidates.contains(&t) {
                hist_candidates.push(t);
            }
            if let Some((wc, _)) = crate::reasoning::resolve_world_entity_sense(memory, lang, t) {
                if !hist_candidates.contains(&wc) {
                    hist_candidates.push(wc);
                }
            }
        }
        for cand_ent in hist_candidates {
            if let Some(hist) = ws.entity_location_history.get(&cand_ent) {
                if let Some(rp) = hist
                    .iter()
                    .rposition(|(lc, _, _, lsurf)| is_ref_match(*lc, lsurf.as_deref()))
                {
                    if let Some((prev_loc_cid, prev_epoch, prev_w, prev_surf)) = hist[..rp]
                        .iter()
                        .rev()
                        .find(|(lc, _, _, lsurf)| {
                            !is_ref_match(*lc, lsurf.as_deref()) && !exclude.contains(lc)
                        })
                    {
                        let ent_lbl = if !entity_surface.trim().is_empty() {
                            entity_surface.trim().to_string()
                        } else {
                            clean_label(&memory.label_for(ent_cid, lang))
                        };
                        let ref_lbl = if !ref_surface.trim().is_empty() {
                            ref_surface.trim().to_string()
                        } else {
                            clean_label(&memory.label_for(ref_cid, lang))
                        };
                        let prev_lbl = prev_surf
                            .clone()
                            .unwrap_or_else(|| clean_label(&memory.label_for(*prev_loc_cid, lang)));
                        let answer = if is_pt {
                            format!(
                                "antes de {ref_lbl}, {ent_lbl} esteve em {prev_lbl} (época {prev_epoch})."
                            )
                        } else {
                            format!(
                                "before {ref_lbl}, {ent_lbl} was at {prev_lbl} (epoch {prev_epoch})."
                            )
                        };
                        return MemoryQaResult {
                            kind,
                            answer,
                            active_concepts: vec![
                                (ent_cid, 0.90),
                                (*prev_loc_cid, prev_w.clamp(0.75, 1.0)),
                                (ref_cid, 0.70),
                            ],
                            target_concept: Some(ent_cid),
                            grounded: true,
                            polarity: None,
                        };
                    }
                }
            }
        }
    }

    let ent_lbl = clean_label(&memory.label_for(ent_cid, lang));
    let ref_lbl = clean_label(&memory.label_for(ref_cid, lang));
    let answer = if is_pt {
        format!("não há registro episódico de onde {ent_lbl} estava antes de {ref_lbl}.")
    } else {
        format!("I have no episodic record of where {ent_lbl} was before {ref_lbl}.")
    };
    MemoryQaResult {
        kind,
        answer,
        active_concepts: vec![(ent_cid, 0.80)],
        target_concept: Some(ent_cid),
        grounded: false,
        polarity: None,
    }
}

fn answer_verify_yes_no_location(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    entity_surface: &str,
    entity: Option<ConceptId>,
    loc_surface: &str,
    loc: Option<ConceptId>,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let kind = MemoryQueryKind::VerifyYesNoLocation {
        entity_surface: entity_surface.to_string(),
        entity,
        loc_surface: loc_surface.to_string(),
        loc,
    };
    let Some(ent_cid) = entity else {
        return MemoryQaResult {
            kind,
            answer: if is_pt {
                format!("não sei onde '{entity_surface}' está.")
            } else {
                format!("I do not know where '{entity_surface}' is.")
            },
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let mut ent_targets = resolve_all_query_targets(memory, lang, entity_surface);
    if !ent_targets.contains(&ent_cid) {
        ent_targets.insert(0, ent_cid);
    }
    let loc_targets = resolve_all_query_targets(memory, lang, loc_surface);
    let loc_low = loc_surface.trim().to_ascii_lowercase();
    let ent_lbl = if !entity_surface.trim().is_empty() {
        entity_surface.trim().to_string()
    } else {
        clean_label(&memory.label_for(ent_cid, lang))
    };
    let loc_lbl = if !loc_surface.trim().is_empty() {
        loc_surface.trim().to_string()
    } else if let Some(lcid) = loc {
        clean_label(&memory.label_for(lcid, lang))
    } else {
        loc_surface.to_string()
    };

    let ep_loc = crate::reasoning::resolve_episodic_entity_location_detailed(
        memory,
        lang,
        &ent_targets,
        Some(entity_surface),
        true,
    )
    .or_else(|| {
        crate::reasoning::resolve_episodic_entity_location_detailed(
            memory,
            lang,
            &ent_targets,
            Some(entity_surface),
            false,
        )
    });

    if let Some(m) = ep_loc {
        let actual_lbl = m
            .location_surface
            .clone()
            .unwrap_or_else(|| clean_label(&memory.label_for(m.location_cid, lang)));
        let matches_loc = loc.is_some_and(|l| memory.canonical_id(l) == m.location_cid)
            || loc_targets.contains(&m.location_cid)
            || actual_lbl.eq_ignore_ascii_case(&loc_low);
        let answer = if matches_loc {
            if is_pt {
                format!("sim, {ent_lbl} está em {actual_lbl}.")
            } else {
                format!("yes, {ent_lbl} is in {actual_lbl}.")
            }
        } else if is_pt {
            format!("não, {ent_lbl} está em {actual_lbl} (em vez de {loc_lbl}).")
        } else {
            format!("no, {ent_lbl} is in {actual_lbl} (not {loc_lbl}).")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: vec![(ent_cid, 1.0), (m.location_cid, 0.90)],
            target_concept: Some(ent_cid),
            grounded: true,
            polarity: Some(matches_loc),
        };
    }

    // M53b Epistemic negation & disjunctive uncertainty check (`qa9`, `qa10`)
    let cur_doc = memory.current_document_seq();
    let ep_state = if cur_doc > 0 {
        crate::reasoning::trace_episodic_world_state_with_doc_filter(memory, lang, Some(cur_doc))
    } else {
        crate::reasoning::trace_episodic_world_state_in_lang(memory, lang)
    };
    let mut ent_cands = ent_targets.clone();
    if let Some(&scid) = ep_state
        .surface_to_entity
        .get(&entity_surface.trim().to_ascii_lowercase())
    {
        if !ent_cands.contains(&scid) {
            ent_cands.push(scid);
        }
    }
    for &ec in &ent_cands {
        if let Some(disj) = ep_state.disjunctive_locations.get(&ec) {
            if !disj.is_empty() {
                let in_disj = disj.iter().any(|(dc, ds)| {
                    loc.is_some_and(|l| memory.canonical_id(l) == *dc)
                        || loc_targets.contains(dc)
                        || ds
                            .as_deref()
                            .is_some_and(|s| s.eq_ignore_ascii_case(&loc_low))
                });
                let answer = if in_disj {
                    format!("maybe, {ent_lbl} could be in {loc_lbl}.")
                } else {
                    format!("no, {ent_lbl} is not in {loc_lbl}.")
                };
                return MemoryQaResult {
                    kind,
                    answer,
                    active_concepts: vec![(ent_cid, 1.0)],
                    target_concept: Some(ent_cid),
                    grounded: true,
                    polarity: if in_disj { None } else { Some(false) },
                };
            }
        }
        let is_excluded = ep_state
            .excluded_locations
            .get(&ec)
            .is_some_and(|set| {
                loc.is_some_and(|l| set.contains(&memory.canonical_id(l)))
                    || loc_targets.iter().any(|lt| set.contains(lt))
            })
            || ep_state
                .excluded_location_surfaces
                .get(&ec)
                .is_some_and(|sset| sset.contains(&loc_low));
        if is_excluded {
            return MemoryQaResult {
                kind,
                answer: format!("no, {ent_lbl} is not in {loc_lbl}."),
                active_concepts: vec![(ent_cid, 1.0)],
                target_concept: Some(ent_cid),
                grounded: true,
                polarity: Some(false),
            };
        }
    }

    // Static LocatedIn fallback when no episodic trace exists.
    let static_locs: Vec<ConceptId> = memory
        .all_relations_for(ent_cid)
        .into_iter()
        .filter(|r| {
            memory.canonical_id(r.subject) == ent_cid
                && r.relation == SemanticRelationKind::LocatedIn
                && r.weight >= 0.25
        })
        .map(|r| memory.canonical_id(r.target))
        .collect();
    if let Some(&first_loc) = static_locs.first() {
        let matches_loc = static_locs.iter().any(|&lc| {
            loc.is_some_and(|l| memory.canonical_id(l) == lc)
                || loc_targets.contains(&lc)
                || clean_label(&memory.label_for(lc, lang)).eq_ignore_ascii_case(&loc_low)
        });
        let actual_lbl = clean_label(&memory.label_for(first_loc, lang));
        let answer = if matches_loc {
            if is_pt {
                format!("sim, {ent_lbl} fica em {loc_lbl}.")
            } else {
                format!("yes, {ent_lbl} is in {loc_lbl}.")
            }
        } else if is_pt {
            format!("não, {ent_lbl} fica em {actual_lbl}.")
        } else {
            format!("no, {ent_lbl} is in {actual_lbl} (not {loc_lbl}).")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: vec![(ent_cid, 1.0), (first_loc, 0.85)],
            target_concept: Some(ent_cid),
            grounded: true,
            polarity: Some(matches_loc),
        };
    }

    MemoryQaResult {
        kind,
        answer: if is_pt {
            format!("não tenho evidência sobre onde {ent_lbl} está.")
        } else {
            format!("I do not have grounded evidence of where {ent_lbl} is.")
        },
        active_concepts: vec![(ent_cid, 0.85)],
        target_concept: Some(ent_cid),
        grounded: false,
        polarity: None,
    }
}

fn answer_verify_yes_no_relation(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    subject_surface: &str,
    subject: Option<ConceptId>,
    target_surface: &str,
    target: Option<ConceptId>,
) -> MemoryQaResult {
    let lang_code = lang.as_str();
    let is_pt = lang_code == "pt";
    let kind = MemoryQueryKind::VerifyYesNoRelation {
        subject_surface: subject_surface.to_string(),
        subject,
        target_surface: target_surface.to_string(),
        target,
    };
    let Some(s_cid_raw) = subject else {
        return MemoryQaResult {
            kind,
            answer: match lang_code {
                "pt" => format!("não tenho evidência se '{subject_surface}' é '{target_surface}'."),
                "es" => format!("no tengo evidencia de si '{subject_surface}' es '{target_surface}'."),
                "de" => format!("ich habe keinen Beleg, ob '{subject_surface}' ein '{target_surface}' ist."),
                _ => format!("I do not have grounded evidence whether '{subject_surface}' is '{target_surface}'."),
            },
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };
    let s_cid = memory.canonical_id(s_cid_raw);
    let s_lbl = clean_label(&memory.label_for(s_cid, lang));
    if let Some(t_cid_raw) = target {
        let t_cid = memory.canonical_id(t_cid_raw);
        let t_lbl = clean_label(&memory.label_for(t_cid, lang));
        let direct_match = memory.all_relations_for(s_cid).into_iter().any(|r| {
            r.is_confirmed()
                && memory.canonical_id(r.subject) == s_cid
                && memory.canonical_id(r.target) == t_cid
                && r.weight >= 0.25
                && matches!(
                    r.relation,
                    SemanticRelationKind::Hypernym
                        | SemanticRelationKind::HasProperty
                        | SemanticRelationKind::LocatedIn
                        | SemanticRelationKind::UsedFor
                        | SemanticRelationKind::PartOf
                        | SemanticRelationKind::Causes
                )
        });
        let verdict = AbstractReasoner::test_hypothesis(
            memory,
            s_cid,
            SemanticRelationKind::Hypernym,
            t_cid,
            4,
            lang,
        );
        if direct_match || matches!(verdict, HypothesisVerdict::Supported { .. }) {
            return MemoryQaResult {
                kind,
                answer: match lang_code {
                    "pt" => format!("sim, {s_lbl} é um(a) {t_lbl}."),
                    "es" => format!("sí, {s_lbl} es un(a) {t_lbl}."),
                    "de" => format!("ja, {s_lbl} ist ein {t_lbl}."),
                    _ => format!("yes, {s_lbl} is a {t_lbl}."),
                },
                active_concepts: vec![(s_cid, 1.0), (t_cid, 0.90)],
                target_concept: Some(s_cid),
                grounded: true,
                polarity: Some(true),
            };
        }
    }
    if let Some(other_hyp) = memory
        .all_relations_for(s_cid)
        .into_iter()
        .find(|r| {
            memory.canonical_id(r.subject) == s_cid
                && r.relation == SemanticRelationKind::Hypernym
                && r.weight >= 0.25
        })
        .map(|r| memory.canonical_id(r.target))
    {
        let o_lbl = clean_label(&memory.label_for(other_hyp, lang));
        return MemoryQaResult {
            kind,
            answer: match lang_code {
                "pt" => format!("não, {s_lbl} é um(a) {o_lbl} (não {target_surface})."),
                "es" => format!("no, {s_lbl} es un(a) {o_lbl} (no {target_surface})."),
                "de" => format!("nein, {s_lbl} ist ein {o_lbl} (nicht {target_surface})."),
                _ => format!("no, {s_lbl} is a {o_lbl} (not {target_surface})."),
            },
            active_concepts: vec![(s_cid, 1.0), (other_hyp, 0.85)],
            target_concept: Some(s_cid),
            grounded: true,
            polarity: Some(false),
        };
    }
    let t_lbl = target
        .map(|t| clean_label(&memory.label_for(memory.canonical_id(t), lang)))
        .unwrap_or_else(|| target_surface.to_string());
    MemoryQaResult {
        kind,
        answer: if is_pt {
            format!("não sei se {s_lbl} é {t_lbl}.")
        } else {
            format!("I do not know whether {s_lbl} is a {t_lbl}.")
        },
        active_concepts: vec![(s_cid, 0.85)],
        target_concept: Some(s_cid),
        grounded: false,
        polarity: None,
    }
}

fn answer_predicative_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    subject_surface: &str,
    subject: Option<ConceptId>,
    predicate_cue: &str,
) -> MemoryQaResult {
    let is_pt = lang.as_str() == "pt";
    let kind = MemoryQueryKind::PredicativeQuery {
        subject_surface: subject_surface.to_string(),
        subject,
        predicate_cue: predicate_cue.to_string(),
    };
    let Some(s_cid) = subject else {
        return MemoryQaResult {
            kind,
            answer: if is_pt {
                format!("não conheço '{subject_surface}'.")
            } else {
                format!("I do not know '{subject_surface}'.")
            },
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: false,
            polarity: None,
        };
    };

    let hits = AbstractReasoner::query_inherited_relations(
        memory,
        s_cid,
        &[
            SemanticRelationKind::ActionTarget,
            SemanticRelationKind::HasProperty,
        ],
        3,
    );
    let s_lbl = if !subject_surface.trim().is_empty() {
        subject_surface.trim().to_string()
    } else {
        clean_label(&memory.label_for(s_cid, lang))
    };

    if let Some(&(tgt_cid, _, _, via_anc)) = hits.first() {
        let raw_tgt = clean_label(&memory.label_for(tgt_cid, lang));
        let tgt_lbl = if lang.as_str() == "en" {
            singularize_en_lemma(&raw_tgt)
        } else {
            raw_tgt
        };
        let mut active = vec![(s_cid, 1.0), (tgt_cid, 0.95)];
        let answer = if let Some(anc_cid) = via_anc {
            let anc_lbl = clean_label(&memory.label_for(anc_cid, lang));
            active.push((anc_cid, 0.85));
            if is_pt {
                format!("{s_lbl} é {anc_lbl}, que {predicate_cue} {tgt_lbl}.")
            } else {
                format!("{s_lbl} is a {anc_lbl}, which is {predicate_cue} {tgt_lbl}.")
            }
        } else if is_pt {
            format!("{s_lbl} {predicate_cue} {tgt_lbl}.")
        } else {
            format!("{s_lbl} is {predicate_cue} {tgt_lbl}.")
        };
        return MemoryQaResult {
            kind,
            answer,
            active_concepts: active,
            target_concept: Some(s_cid),
            grounded: true,
            polarity: None,
        };
    }

    MemoryQaResult {
        kind,
        answer: if is_pt {
            format!("não tenho evidência sobre {predicate_cue} para {s_lbl}.")
        } else {
            format!("I have no grounded record of what {s_lbl} is {predicate_cue}.")
        },
        active_concepts: vec![(s_cid, 0.85)],
        target_concept: Some(s_cid),
        grounded: false,
        polarity: None,
    }
}

fn current_doc_or_full_state(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
) -> crate::reasoning::EpisodicWorldState {
    let cur_doc = memory.current_document_seq();
    if cur_doc > 0 {
        crate::reasoning::trace_episodic_world_state_with_doc_filter(memory, lang, Some(cur_doc))
    } else {
        crate::reasoning::trace_episodic_world_state_in_lang(memory, lang)
    }
}

fn resolve_agent_cids_in_state(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    state: &crate::reasoning::EpisodicWorldState,
    agent_surface: &str,
    agent: Option<ConceptId>,
) -> Vec<ConceptId> {
    let mut cands = resolve_all_query_targets(memory, lang, agent_surface);
    if let Some(a) = agent {
        let c = memory.canonical_id(a);
        if !cands.contains(&c) {
            cands.insert(0, c);
        }
    }
    if let Some(&scid) = state
        .surface_to_entity
        .get(&agent_surface.trim().to_ascii_lowercase())
    {
        if !cands.contains(&scid) {
            cands.insert(0, scid);
        }
    }
    cands
}

fn answer_how_many_carrying(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    agent_surface: &str,
    agent: Option<ConceptId>,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::HowManyCarrying {
        agent_surface: agent_surface.to_string(),
        agent,
    };
    let state = current_doc_or_full_state(memory, lang);
    let cands = resolve_agent_cids_in_state(memory, lang, &state, agent_surface, agent);
    let count = state
        .held_by
        .values()
        .filter(|holder| cands.contains(holder))
        .count();
    let word = match count {
        0 => "none",
        1 => "one",
        2 => "two",
        3 => "three",
        4 => "four",
        5 => "five",
        _ => "many",
    };
    MemoryQaResult {
        kind,
        answer: format!("{agent_surface} is carrying {word}."),
        active_concepts: cands.into_iter().take(2).map(|c| (c, 1.0)).collect(),
        target_concept: agent,
        grounded: true,
        polarity: None,
    }
}

fn answer_what_carrying(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    agent_surface: &str,
    agent: Option<ConceptId>,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::WhatCarrying {
        agent_surface: agent_surface.to_string(),
        agent,
    };
    let state = current_doc_or_full_state(memory, lang);
    let cands = resolve_agent_cids_in_state(memory, lang, &state, agent_surface, agent);
    let mut held: Vec<String> = state
        .held_by
        .iter()
        .filter(|(_, holder)| cands.contains(holder))
        .map(|(&obj_cid, _)| {
            state
                .object_surfaces
                .get(&obj_cid)
                .cloned()
                .unwrap_or_else(|| clean_label(&memory.label_for(obj_cid, lang)))
        })
        .collect();
    held.sort();
    held.dedup();
    let answer = if held.is_empty() {
        format!("{agent_surface} is carrying nothing.")
    } else {
        format!("{agent_surface} is carrying {}.", held.join(", "))
    };
    MemoryQaResult {
        kind,
        answer,
        active_concepts: cands.into_iter().take(2).map(|c| (c, 1.0)).collect(),
        target_concept: agent,
        grounded: true,
        polarity: None,
    }
}

fn answer_transfer_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ask: TransferAsk,
    agent_surface: Option<&str>,
    object_surface: Option<&str>,
    recipient_surface: Option<&str>,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::TransferQuery {
        ask,
        agent_surface: agent_surface.map(str::to_string),
        object_surface: object_surface.map(str::to_string),
        recipient_surface: recipient_surface.map(str::to_string),
    };
    let state = current_doc_or_full_state(memory, lang);
    let hit = state.transfers.iter().rev().find(|ev| {
        agent_surface.is_none_or(|a| ev.agent_surface.eq_ignore_ascii_case(a))
            && object_surface.is_none_or(|o| ev.object_surface.eq_ignore_ascii_case(o))
            && recipient_surface.is_none_or(|r| ev.recipient_surface.eq_ignore_ascii_case(r))
    });
    if let Some(ev) = hit {
        let (val, cid_opt) = match ask {
            TransferAsk::Agent => (ev.agent_surface.clone(), ev.agent),
            TransferAsk::Object => (ev.object_surface.clone(), ev.object),
            TransferAsk::Recipient => (ev.recipient_surface.clone(), ev.recipient),
        };
        return MemoryQaResult {
            kind,
            answer: val,
            active_concepts: cid_opt.into_iter().map(|c| (c, 1.0)).collect(),
            target_concept: cid_opt,
            grounded: true,
            polarity: None,
        };
    }
    MemoryQaResult {
        kind,
        answer: "I have no grounded record of that transfer.".to_string(),
        active_concepts: Vec::new(),
        target_concept: None,
        grounded: false,
        polarity: None,
    }
}

fn answer_spatial_lookup(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    reference_surface: &str,
    dir: SpatialRelationCue,
    subject_is_reference: bool,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::SpatialLookup {
        reference_surface: reference_surface.to_string(),
        dir,
        subject_is_reference,
    };
    let state = current_doc_or_full_state(memory, lang);
    // "What is the bathroom east of?" -> bathroom is East of X <=> X is West of bathroom
    let lookup_dir = if subject_is_reference {
        dir.opposite()
    } else {
        dir
    };
    if let Some(ans) = state.spatial.direct_neighbor(reference_surface, lookup_dir) {
        let target = resolve_query_target(memory, lang, &ans);
        return MemoryQaResult {
            kind,
            answer: ans,
            active_concepts: target.into_iter().map(|c| (c, 1.0)).collect(),
            target_concept: target,
            grounded: true,
            polarity: None,
        };
    }
    MemoryQaResult {
        kind,
        answer: format!("I have no grounded spatial record for {reference_surface}."),
        active_concepts: Vec::new(),
        target_concept: None,
        grounded: false,
        polarity: None,
    }
}

fn answer_verify_spatial_relation(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    subject_surface: &str,
    target_surface: &str,
    cue: SpatialRelationCue,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::VerifySpatialRelation {
        subject_surface: subject_surface.to_string(),
        target_surface: target_surface.to_string(),
        cue,
    };
    let state = current_doc_or_full_state(memory, lang);
    let verdict: Option<bool> = match cue {
        SpatialRelationCue::BiggerThan => {
            state.spatial.is_bigger_than(subject_surface, target_surface)
        }
        SpatialRelationCue::FitsInside => {
            state.spatial.is_bigger_than(target_surface, subject_surface)
        }
        other => state
            .spatial
            .relative_coords(subject_surface, target_surface)
            .map(|(dx, dy)| match other {
                SpatialRelationCue::LeftOf | SpatialRelationCue::WestOf => dx < 0,
                SpatialRelationCue::RightOf | SpatialRelationCue::EastOf => dx > 0,
                SpatialRelationCue::Above | SpatialRelationCue::NorthOf => dy > 0,
                SpatialRelationCue::Below | SpatialRelationCue::SouthOf => dy < 0,
                SpatialRelationCue::BiggerThan | SpatialRelationCue::FitsInside => false,
            }),
    };
    if let Some(is_true) = verdict {
        return MemoryQaResult {
            kind,
            answer: if is_true {
                "yes.".to_string()
            } else {
                "no.".to_string()
            },
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: true,
            polarity: Some(is_true),
        };
    }
    MemoryQaResult {
        kind,
        answer: "I do not have grounded spatial evidence for that relation.".to_string(),
        active_concepts: Vec::new(),
        target_concept: None,
        grounded: false,
        polarity: None,
    }
}

fn answer_find_path(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    from_surface: &str,
    to_surface: &str,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::FindPath {
        from_surface: from_surface.to_string(),
        to_surface: to_surface.to_string(),
    };
    let state = current_doc_or_full_state(memory, lang);
    if let Some(steps) = state.spatial.shortest_compass_path(from_surface, to_surface) {
        let path_str: String = steps
            .iter()
            .map(char::to_string)
            .collect::<Vec<_>>()
            .join(",");
        return MemoryQaResult {
            kind,
            answer: path_str,
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: true,
            polarity: None,
        };
    }
    MemoryQaResult {
        kind,
        answer: format!("I do not know a path from {from_surface} to {to_surface}."),
        active_concepts: Vec::new(),
        target_concept: None,
        grounded: false,
        polarity: None,
    }
}

fn answer_attribute_query(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    entity_surface: &str,
    entity: Option<ConceptId>,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::AttributeQuery {
        entity_surface: entity_surface.to_string(),
        entity,
    };
    let state = current_doc_or_full_state(memory, lang);
    let key = entity_surface.trim().to_ascii_lowercase();
    // 1. Direct observed attribute
    if let Some(attrs) = state.entity_attributes.get(&key) {
        if let Some(latest) = attrs.last() {
            return MemoryQaResult {
                kind,
                answer: format!("{entity_surface} is {latest}."),
                active_concepts: entity.into_iter().map(|c| (c, 1.0)).collect(),
                target_concept: entity,
                grounded: true,
                polarity: None,
            };
        }
    }
    // 2. Taxonomic exemplar induction across peers of the same class (`Osherson et al. 1990`, `qa16`)
    if let Some(cls) = state.entity_classes.get(&key) {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for (peer, peer_cls) in &state.entity_classes {
            if peer != &key && peer_cls == cls {
                if let Some(attrs) = state.entity_attributes.get(peer) {
                    for a in attrs {
                        *counts.entry(a.as_str()).or_insert(0) += 1;
                    }
                }
            }
        }
        if let Some((&best_attr, _)) = counts
            .iter()
            .max_by(|(a1, c1), (a2, c2)| c1.cmp(c2).then_with(|| a2.cmp(a1)))
        {
            return MemoryQaResult {
                kind,
                answer: format!("{entity_surface} is {best_attr}."),
                active_concepts: entity.into_iter().map(|c| (c, 1.0)).collect(),
                target_concept: entity,
                grounded: true,
                polarity: None,
            };
        }
    }
    MemoryQaResult {
        kind,
        answer: format!("I do not know the attribute of {entity_surface}."),
        active_concepts: entity.into_iter().map(|c| (c, 0.8)).collect(),
        target_concept: entity,
        grounded: false,
        polarity: None,
    }
}

fn answer_where_will_go(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    agent_surface: &str,
    agent: Option<ConceptId>,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::WhereWillGo {
        agent_surface: agent_surface.to_string(),
        agent,
    };
    let state = current_doc_or_full_state(memory, lang);
    let key = agent_surface.trim().to_ascii_lowercase();
    if let Some(st) = state.agent_states.get(&key) {
        // 1. Episodic learned habit `state -> destination`
        if let Some(dest) = state.state_to_destination.get(st) {
            return MemoryQaResult {
                kind,
                answer: format!("{agent_surface} will go to the {dest}."),
                active_concepts: agent.into_iter().map(|c| (c, 1.0)).collect(),
                target_concept: agent,
                grounded: true,
                polarity: None,
            };
        }
        // 2. General semantic memory graph traversal (`state --[Causes / LocatedIn / UsedFor]--> Location`)
        if let Some(st_cid) = resolve_query_target(memory, lang, st) {
            for (rel_kind, tgt, _) in memory.relations_for(st_cid) {
                if matches!(
                    rel_kind,
                    SemanticRelationKind::Causes
                        | SemanticRelationKind::LocatedIn
                        | SemanticRelationKind::UsedFor
                ) && memory
                    .concept(tgt)
                    .is_some_and(|n| n.category == SemanticCategory::Location)
                {
                    let dest = clean_label(&memory.label_for(tgt, lang));
                    return MemoryQaResult {
                        kind,
                        answer: format!("{agent_surface} will go to the {dest}."),
                        active_concepts: vec![(st_cid, 1.0), (tgt, 0.9)],
                        target_concept: Some(tgt),
                        grounded: true,
                        polarity: None,
                    };
                }
            }
        }
    }
    MemoryQaResult {
        kind,
        answer: format!("I do not know where {agent_surface} will go."),
        active_concepts: agent.into_iter().map(|c| (c, 0.8)).collect(),
        target_concept: agent,
        grounded: false,
        polarity: None,
    }
}

fn answer_why_did_action(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    agent_surface: &str,
    target_surface: &str,
    is_acquire: bool,
) -> MemoryQaResult {
    let kind = MemoryQueryKind::WhyDidAction {
        agent_surface: agent_surface.to_string(),
        target_surface: target_surface.to_string(),
        is_acquire,
    };
    let state = current_doc_or_full_state(memory, lang);
    let a_low = agent_surface.trim().to_ascii_lowercase();
    let t_low = target_surface.trim().to_ascii_lowercase();
    let reason = if is_acquire {
        state
            .last_acquire_reason
            .get(&(a_low.clone(), t_low))
            .or_else(|| state.agent_states.get(&a_low))
    } else {
        state
            .last_move_reason
            .get(&(a_low.clone(), t_low))
            .or_else(|| state.agent_states.get(&a_low))
    };
    if let Some(st) = reason {
        return MemoryQaResult {
            kind,
            answer: format!("because {agent_surface} is {st}."),
            active_concepts: Vec::new(),
            target_concept: None,
            grounded: true,
            polarity: None,
        };
    }
    MemoryQaResult {
        kind,
        answer: format!("I do not know why {agent_surface} did that."),
        active_concepts: Vec::new(),
        target_concept: None,
        grounded: false,
        polarity: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{SemanticRelationKind, deterministic_unit_vec, stable_hash};
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};

    #[test]
    fn m53b_babi20_cognitive_primitives_and_episode_roles_serde_compat() {
        use neuroaxis_core::{EpisodeActionRole, EpisodeRoles, SpatialRelationCue};

        // 1. Backwards-compatible JSON deserialization of legacy EpisodeRoles without M53b fields
        let legacy_json = r#"{"agent":1,"agent_surface":"john","action_role":"Move"}"#;
        let parsed: EpisodeRoles = serde_json::from_str(legacy_json).expect("legacy roles serde");
        assert_eq!(parsed.agent, Some(ConceptId(1)));
        assert_eq!(parsed.action_role, EpisodeActionRole::Move);
        assert!(parsed.recipient.is_none());
        assert!(parsed.spatial_rel.is_none());
        assert!(parsed.attribute.is_none());

        // 2. SpatialMentalModel 2D offsets, path-finding BFS, and transitive size DAG
        let mut sm = crate::reasoning::SpatialMentalModel::default();
        sm.record("bedroom", SpatialRelationCue::NorthOf, "hallway");
        sm.record("bathroom", SpatialRelationCue::NorthOf, "bedroom");
        assert_eq!(
            sm.direct_neighbor("hallway", SpatialRelationCue::NorthOf).as_deref(),
            Some("bedroom")
        );
        assert_eq!(
            sm.shortest_compass_path("bathroom", "hallway"),
            Some(vec!['s', 's'])
        );
        sm.record("red square", SpatialRelationCue::Below, "blue square");
        sm.record("red square", SpatialRelationCue::LeftOf, "pink rectangle");
        let (dx, dy) = sm
            .relative_coords("blue square", "pink rectangle")
            .expect("2d coords");
        assert!(dx < 0 && dy > 0, "expected dx<0, dy>0 got ({dx},{dy})");

        sm.record("suitcase", SpatialRelationCue::FitsInside, "box");
        sm.record("chocolate", SpatialRelationCue::FitsInside, "suitcase");
        assert_eq!(sm.is_bigger_than("box", "chocolate"), Some(true));
        assert_eq!(sm.is_bigger_than("chocolate", "box"), Some(false));

        // 3. Plural anaphora in DiscourseMemory (`qa13`)
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let john = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("john".into()),
                deterministic_unit_vec(901, 32),
                None,
                0,
            )
            .expect("john");
        mem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);
        let mary = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("mary".into()),
                deterministic_unit_vec(902, 32),
                None,
                0,
            )
            .expect("mary");
        mem.bind_lexeme_hebbian("mary", en.clone(), mary, 0.95);
        let mut dm = crate::discourse::DiscourseMemory::default();
        let group_roles = EpisodeRoles {
            agent: Some(mary),
            agent_surface: Some("mary".into()),
            extra_agents: vec![(john, "john".into())],
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        };
        dm.observe_active_with_roles(&mem, &[(john, 1.0), (mary, 1.0)], Some(&group_roles), &en);
        let (rewritten, binds) = dm.resolve_pronouns_in_clause("Then they went to the bathroom.", &en);
        assert_eq!(rewritten, "Then john and mary went to the bathroom.");
        assert_eq!(binds.len(), 2);
    }

    #[test]
    fn relational_qa_walks_multi_hop_in_en_and_pt_without_hallucinating_unknown() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let towards = mem.resolve_lexeme(&en, "towards")[0].0;
        let dir = mem
            .induce_anchor_noun("direction", en.clone(), &deterministic_unit_vec(7, 32), 1)
            .expect("induce direction");
        let orient = mem
            .induce_anchor_noun("orientation", en.clone(), &deterministic_unit_vec(8, 32), 1)
            .expect("induce orientation");
        mem.learn_definitional_relation(towards, SemanticRelationKind::Hypernym, dir, 0.5, 2);
        mem.learn_definitional_relation(dir, SemanticRelationKind::Hypernym, orient, 0.5, 3);

        let en_res = try_answer_memory_query(&mem, &en, "what is towards?")
            .expect("parsed EN relational query");
        assert!(en_res.grounded);
        assert!(
            en_res.answer.contains("direction") && en_res.answer.contains("orientation"),
            "expected multi-hop chain in EN answer, got: {}",
            en_res.answer
        );

        let pt_res = try_answer_memory_query(&mem, &pt, "o que é towards?")
            .expect("parsed PT relational query");
        assert!(pt_res.grounded);
        assert!(
            pt_res.answer.contains("direction") && pt_res.answer.contains("orientation"),
            "expected multi-hop chain in PT answer, got: {}",
            pt_res.answer
        );

        let ex_res = try_answer_memory_query(&mem, &en, "examples of direction")
            .expect("parsed ExamplesOfCategory query");
        assert!(ex_res.grounded);
        assert!(
            ex_res.answer.contains("towards"),
            "expected 'towards' listed as example of direction: {}",
            ex_res.answer
        );

        let unk = try_answer_memory_query(&mem, &en, "what is blargle?")
            .expect("parsed unknown query");
        assert!(!unk.grounded);
    }

    #[test]
    fn episodic_qa_reflects_nameless_percept_then_updates_automatically_after_unification() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        mem.bind_lexeme_hebbian("praia", pt.clone(), beach_id, 0.95);

        let vis_obs = deterministic_unit_vec(stable_hash(b"qa:unseen_shore"), 32);
        let (c_vis, _, induced) = mem
            .match_or_induce_perceptual_concept(ModalityId::vision(), &vis_obs, 0.60, &[], 4)
            .expect("induce nameless vision");
        assert!(induced);

        mem.store_episodic_trace_with_modalities(
            vis_obs.clone(),
            vec![(c_vis, 1.0)],
            0.85,
            4,
            vec![ModalityId::vision()],
        );

        let before = try_answer_memory_query(&mem, &en, "what did you see earlier?")
            .expect("parsed vision episodic query");
        assert!(before.grounded);
        assert!(
            before.answer.contains("vision:"),
            "expected nameless tag before sleep unification, got: {}",
            before.answer
        );

        // Unify during sleep: historical episode lookup automatically resolves canonical `beach`/`praia`.
        mem.record_explicit_identity(c_vis, beach_id, 5);
        let sleep_report = mem.consolidate_sleep_at_cycle(&SleepConfig::default(), &[], 1);
        assert_eq!(sleep_report.unified_concepts.len(), 1);

        let after_en = try_answer_memory_query(&mem, &en, "what did you see earlier?")
            .expect("parsed post-sleep EN query");
        assert!(
            after_en.answer.contains("beach"),
            "expected unified 'beach' in EN answer: {}",
            after_en.answer
        );

        let after_pt = try_answer_memory_query(&mem, &pt, "o que você viu?")
            .expect("parsed post-sleep PT query");
        assert!(
            after_pt.answer.contains("praia"),
            "expected unified 'praia' in PT answer: {}",
            after_pt.answer
        );
    }

    #[test]
    fn multi_hop_typed_qa_handles_why_where_has_used_for_contractions_and_refusal() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let storm = mem.induce_anchor_noun("storm", en.clone(), &deterministic_unit_vec(1, 32), 1).unwrap();
        let outage = mem.induce_anchor_noun("outage", en.clone(), &deterministic_unit_vec(2, 32), 1).unwrap();
        let server = mem.induce_anchor_noun("server", en.clone(), &deterministic_unit_vec(3, 32), 1).unwrap();
        let rack = mem.induce_anchor_noun("rack", en.clone(), &deterministic_unit_vec(4, 32), 1).unwrap();
        let battery = mem.induce_anchor_noun("battery", en.clone(), &deterministic_unit_vec(5, 32), 1).unwrap();

        mem.learn_definitional_relation(storm, SemanticRelationKind::Causes, outage, 0.4, 2);
        let t_id = timeout_id(&mut mem, &en);
        mem.learn_definitional_relation(outage, SemanticRelationKind::Causes, t_id, 0.4, 2);
        mem.learn_definitional_relation(server, SemanticRelationKind::LocatedIn, rack, 0.4, 3);
        mem.learn_definitional_relation(rack, SemanticRelationKind::HasProperty, battery, 0.4, 3);
        mem.learn_definitional_relation(battery, SemanticRelationKind::UsedFor, storm, 0.4, 4);

        let why_res = try_answer_memory_query(&mem, &en, "Why did timeout happen?").expect("why");
        assert!(why_res.grounded && why_res.answer.contains("outage") && why_res.answer.contains("storm"), "got: {}", why_res.answer);

        let where_res = try_answer_memory_query(&mem, &en, "Where's the server?").expect("where");
        assert!(where_res.grounded && where_res.answer.contains("rack"), "got: {}", where_res.answer);

        let has_res = try_answer_memory_query(&mem, &en, "What does rack have?").expect("what has");
        assert!(has_res.grounded && has_res.answer.contains("battery"), "got: {}", has_res.answer);

        let used_res = try_answer_memory_query(&mem, &pt, "Para que serve battery?").expect("used for");
        assert!(used_res.grounded && used_res.answer.contains("storm"), "got: {}", used_res.answer);

        let unk = try_answer_memory_query(&mem, &en, "Where is blargle?").expect("refusal");
        assert!(!unk.grounded);
    }

    fn timeout_id(mem: &mut AssociativeMemory, en: &LanguageTag) -> ConceptId {
        mem.induce_anchor_noun("timeout", en.clone(), &deterministic_unit_vec(6, 32), 1).unwrap()
    }

    #[test]
    fn define_concept_deduplicates_legacy_definition_clauses_and_typed_facts() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        let dog = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("domesticated canine; has fur; has fur".to_string()),
                Some("n:02084071".to_string()),
                deterministic_unit_vec(11, 32),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("wolfhound", en.clone(), dog, 0.96);
        let fur = mem
            .induce_anchor_noun("fur", en.clone(), &deterministic_unit_vec(12, 32), 0)
            .unwrap();
        let animal = mem
            .induce_anchor_noun("animal", en.clone(), &deterministic_unit_vec(13, 32), 0)
            .unwrap();
        mem.learn_definitional_relation(dog, SemanticRelationKind::Hypernym, animal, 0.2, 1);
        mem.learn_definitional_relation(dog, SemanticRelationKind::HasProperty, fur, 0.2, 1);

        let res = try_answer_memory_query(&mem, &en, "what is wolfhound?").expect("define wolfhound");
        let count = res.answer.to_lowercase().matches("has fur").count();
        assert_eq!(count, 1, "expected 'has fur' at most once, got: {}", res.answer);
    }

    #[test]
    fn examples_of_category_prioritizes_human_direct_over_dictionary_hyponyms() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        let dir = mem
            .induce_anchor_noun("direction", en.clone(), &deterministic_unit_vec(20, 32), 0)
            .unwrap();
        for i in 0..8usize {
            let name = format!("bearing{i}");
            let hyp = mem
                .induce_anchor_noun(&name, en.clone(), &deterministic_unit_vec(30 + i as u64, 32), 0)
                .unwrap();
            mem.learn_relation_with_source(
                hyp,
                SemanticRelationKind::Hypernym,
                dir,
                0.2,
                1,
                RelationSource::Dictionary,
            );
        }
        let towards = mem
            .induce_anchor_noun("towards", en.clone(), &deterministic_unit_vec(99, 32), 1)
            .unwrap();
        mem.learn_definitional_relation(towards, SemanticRelationKind::Hypernym, dir, 0.2, 2);

        let res = try_answer_memory_query(&mem, &en, "examples of direction")
            .expect("examples of direction");
        assert!(
            res.grounded && res.answer.contains("towards"),
            "expected HumanDirect 'towards' ahead of 8 Dictionary hyponyms, got: {}",
            res.answer
        );
    }

    #[test]
    fn temporal_qa_answers_how_long_ago_before_and_after_in_en_and_pt_and_refuses_unknown() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let dog = mem
            .induce_anchor_noun("dog", en.clone(), &deterministic_unit_vec(101, 32), 1)
            .unwrap();
        mem.bind_lexeme_hebbian("cão", pt.clone(), dog, 0.96);
        let rain = mem
            .induce_anchor_noun("rain", en.clone(), &deterministic_unit_vec(102, 32), 1)
            .unwrap();
        let rainbow = mem
            .induce_anchor_noun("rainbow", en.clone(), &deterministic_unit_vec(103, 32), 1)
            .unwrap();

        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(101, 32),
            vec![(dog, 1.0)],
            0.3,
            10,
            vec![ModalityId::vision()],
            10_000,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(102, 32),
            vec![(rain, 1.0)],
            0.4,
            11,
            vec![ModalityId::audio()],
            10_300,
        );
        mem.store_episodic_trace_with_modalities_and_timestamp(
            deterministic_unit_vec(103, 32),
            vec![(rainbow, 1.0)],
            0.5,
            12,
            vec![ModalityId::vision()],
            10_600,
        );

        let now = 11_200u64;
        let ago_en =
            try_answer_memory_query_at(&mem, &en, "How long ago did you see dog?", now)
                .expect("how long ago EN");
        assert!(
            ago_en.grounded && ago_en.answer.contains("20m ago"),
            "got: {}",
            ago_en.answer
        );

        let ago_pt =
            try_answer_memory_query_at(&mem, &pt, "Há quanto tempo você viu cão?", now)
                .expect("how long ago PT");
        assert!(
            ago_pt.grounded && ago_pt.answer.contains("há 20 min"),
            "got: {}",
            ago_pt.answer
        );

        let before_en =
            try_answer_memory_query_at(&mem, &en, "What happened before rain?", now)
                .expect("before EN");
        assert!(
            before_en.grounded && before_en.answer.contains("dog"),
            "got: {}",
            before_en.answer
        );

        let after_pt =
            try_answer_memory_query_at(&mem, &pt, "O que aconteceu depois de rain?", now)
                .expect("after PT");
        assert!(
            after_pt.grounded && after_pt.answer.contains("rainbow"),
            "got: {}",
            after_pt.answer
        );

        let unk =
            try_answer_memory_query_at(&mem, &en, "How long ago did you see unicorn?", now)
                .expect("unknown temporal refusal");
        assert!(!unk.grounded, "expected grounded=false for unknown unicorn");
    }

    #[test]
    fn episodic_location_qa_tracks_latest_motion_and_two_hop_carrier_in_en_and_pt() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let mary = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("person".to_string()),
                deterministic_unit_vec(101, 32),
                None,
                0,
            )
            .expect("mary");
        mem.bind_lexeme_hebbian("mary", en.clone(), mary, 0.95);
        mem.bind_lexeme_hebbian("maria", pt.clone(), mary, 0.95);

        let kitchen = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("room".to_string()),
                deterministic_unit_vec(102, 32),
                None,
                0,
            )
            .expect("kitchen");
        mem.bind_lexeme_hebbian("kitchen", en.clone(), kitchen, 0.95);
        mem.bind_lexeme_hebbian("cozinha", pt.clone(), kitchen, 0.95);

        let hallway = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("corridor".to_string()),
                deterministic_unit_vec(103, 32),
                None,
                0,
            )
            .expect("hallway");
        mem.bind_lexeme_hebbian("hallway", en.clone(), hallway, 0.95);
        mem.bind_lexeme_hebbian("corredor", pt.clone(), hallway, 0.95);

        let football = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("ball".to_string()),
                deterministic_unit_vec(104, 32),
                None,
                0,
            )
            .expect("football");
        mem.bind_lexeme_hebbian("football", en.clone(), football, 0.95);
        mem.bind_lexeme_hebbian("bola", pt.clone(), football, 0.95);

        let v = deterministic_unit_vec(105, 32);
        mem.store_episodic_trace(v.clone(), vec![(mary, 1.0), (kitchen, 0.9)], 0.2, 1);
        mem.store_episodic_trace(v.clone(), vec![(mary, 1.0), (football, 0.9)], 0.2, 2);
        mem.store_episodic_trace(v, vec![(mary, 1.0), (hallway, 0.9)], 0.2, 3);

        let r_mary = try_answer_memory_query(&mem, &en, "Where is Mary?").expect("qa mary");
        assert!(r_mary.grounded && r_mary.answer.contains("hallway"), "got: {}", r_mary.answer);

        let r_ball = try_answer_memory_query(&mem, &en, "Where is the football?").expect("qa ball");
        assert!(r_ball.grounded && r_ball.answer.contains("hallway"), "got: {}", r_ball.answer);

        let r_pt = try_answer_memory_query(&mem, &pt, "Onde está a bola?").expect("qa pt ball");
        assert!(r_pt.grounded && r_pt.answer.contains("corredor"), "got: {}", r_pt.answer);
    }

    #[test]
    fn episodic_location_before_qa_answers_prior_location_and_refuses_missing() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        let mary = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("person".to_string()),
                deterministic_unit_vec(201, 32),
                None,
                0,
            )
            .expect("mary");
        mem.bind_lexeme_hebbian("mary", en.clone(), mary, 0.95);

        let garden = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("yard".to_string()),
                deterministic_unit_vec(202, 32),
                None,
                0,
            )
            .expect("garden");
        mem.bind_lexeme_hebbian("garden", en.clone(), garden, 0.95);

        let kitchen = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("room".to_string()),
                deterministic_unit_vec(203, 32),
                None,
                0,
            )
            .expect("kitchen");
        mem.bind_lexeme_hebbian("kitchen", en.clone(), kitchen, 0.95);

        let v = deterministic_unit_vec(204, 32);
        mem.store_episodic_trace(v.clone(), vec![(mary, 1.0), (garden, 0.9)], 0.2, 1);
        mem.store_episodic_trace(v, vec![(mary, 1.0), (kitchen, 0.9)], 0.2, 2);

        let res = try_answer_memory_query(&mem, &en, "Where was Mary before the kitchen?")
            .expect("qa before");
        assert!(res.grounded && res.answer.contains("garden"), "got: {}", res.answer);

        let missing = try_answer_memory_query(&mem, &en, "Where was Mary before the garden?")
            .expect("qa before first");
        assert!(!missing.grounded, "expected refusal when no prior location exists");
    }

    #[test]
    fn qa_temporal_before_orders_out_of_sequence_time_anchors_and_fission() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let mk = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory, seed: u64| {
            let cid = m
                .insert_concept(cat, PartOfSpeech::Noun, Some(w.to_string()), deterministic_unit_vec(seed, 32), None, 0)
                .expect(w);
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
            cid
        };
        let mary = mk(&mut mem, "mary", SemanticCategory::LivingBeing, 301);
        let cinema = mk(&mut mem, "cinema", SemanticCategory::Location, 302);
        let office = mk(&mut mem, "office", SemanticCategory::Location, 303);
        let morning = mk(&mut mem, "morning", SemanticCategory::Abstract, 304);
        let yesterday = mk(&mut mem, "yesterday", SemanticCategory::Abstract, 305);

        let v = deterministic_unit_vec(306, 32);
        // Arrives OUT of chronological order: morning (epoch 1) before yesterday (epoch 2)!
        mem.store_episodic_trace(v.clone(), vec![(mary, 1.0), (cinema, 0.95), (morning, 0.9)], 0.2, 1);
        mem.store_episodic_trace(v, vec![(mary, 1.0), (office, 0.95), (yesterday, 0.9)], 0.2, 2);

        let res = try_answer_memory_query(&mem, &en, "Where was Mary before the cinema?")
            .expect("qa temporal before");
        assert!(res.grounded && res.answer.contains("office"), "got: {}", res.answer);
    }

    #[test]
    fn qa_connects_multihop_concepts_and_solves_analogies_in_chat() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let tree = mem.resolve_lexeme(&en, "tree")[0].0;
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;
        let water = mem.resolve_lexeme(&en, "water")[0].0;
        let river = mem.resolve_lexeme(&en, "river")[0].0;

        mem.learn_relation_with_source(tree, SemanticRelationKind::PartOf, forest, 0.9, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(forest, SemanticRelationKind::DependsOn, water, 0.9, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(water, SemanticRelationKind::PartOf, river, 0.9, 1, RelationSource::HumanDirect);

        let conn = try_answer_memory_query(&mem, &en, "How are tree and water connected?")
            .expect("connect query");
        assert!(conn.grounded && conn.answer.contains("forest"), "got: {}", conn.answer);

        let ana = try_answer_memory_query(&mem, &en, "tree is to forest as water is to what?")
            .expect("analogy query");
        assert!(ana.grounded && ana.answer.contains("river"), "got: {}", ana.answer);
    }

    #[test]
    fn current_doc_episodic_location_overrides_static_partof_and_uses_episodic_surface() {
        use neuroaxis_core::{EpisodeActionRole, EpisodeRoles, deterministic_unit_vec};
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();

        let seed = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory, s: u64| -> ConceptId {
            let cid = m
                .insert_concept(cat, PartOfSpeech::Noun, Some(format!("{w} def")), deterministic_unit_vec(s, 32), None, 0)
                .unwrap();
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
            cid
        };
        let apple = seed(&mut mem, "apple", SemanticCategory::PhysicalObject, 401);
        let apple_tree = seed(&mut mem, "apple_tree", SemanticCategory::LivingBeing, 402);
        let garden = seed(&mut mem, "garden", SemanticCategory::Location, 403);
        let bill = seed(&mut mem, "bill", SemanticCategory::Abstract, 404);
        let cinema = seed(&mut mem, "cinema", SemanticCategory::Abstract, 405);
        mem.set_canonical_label(cinema, en.clone(), "film");
        let server = seed(&mut mem, "server", SemanticCategory::PhysicalObject, 406);
        let rack = seed(&mut mem, "rack", SemanticCategory::Location, 407);

        // Static WordNet PartOf edge on apple + static LocatedIn edge on server.
        mem.seed_dictionary_relations_bulk(&[
            (apple, SemanticRelationKind::PartOf, apple_tree, 0.80),
            (server, SemanticRelationKind::LocatedIn, rack, 0.85),
        ]);

        // Start a fresh conversation document.
        mem.begin_new_document();
        let v = deterministic_unit_vec(410, 32);
        mem.store_episodic_trace(v.clone(), vec![(bill, 1.0), (cinema, 0.9)], 0.2, 10);
        mem.set_latest_episode_roles(EpisodeRoles {
            agent: Some(bill),
            agent_surface: Some("bill".to_string()),
            location: Some(cinema),
            location_surface: Some("cinema".to_string()),
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        });
        mem.store_episodic_trace(v.clone(), vec![(bill, 1.0), (apple, 0.9)], 0.2, 11);
        mem.set_latest_episode_roles(EpisodeRoles {
            agent: Some(bill),
            agent_surface: Some("bill".to_string()),
            object: Some(apple),
            object_surface: Some("apple".to_string()),
            action_role: EpisodeActionRole::Acquire,
            ..EpisodeRoles::default()
        });
        mem.store_episodic_trace(v, vec![(bill, 1.0), (garden, 0.9)], 0.2, 12);
        mem.set_latest_episode_roles(EpisodeRoles {
            agent: Some(bill),
            agent_surface: Some("bill".to_string()),
            location: Some(garden),
            location_surface: Some("garden".to_string()),
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        });

        let r_apple = try_answer_memory_query(&mem, &en, "Where is the apple?").expect("apple qa");
        assert!(
            r_apple.grounded && r_apple.answer.contains("garden"),
            "current-doc episodic location must override static PartOf: {}",
            r_apple.answer
        );
        let r_server = try_answer_memory_query(&mem, &en, "Where is the server?").expect("server qa");
        assert!(
            r_server.grounded && r_server.answer.contains("rack"),
            "static LocatedIn must still answer when entity is not in current-doc episodes: {}",
            r_server.answer
        );
        let r_before = try_answer_memory_query(&mem, &en, "Where was Bill before the garden?").expect("before qa");
        assert!(
            r_before.grounded && r_before.answer.contains("cinema"),
            "episodic location_surface 'cinema' should be preserved over canonical 'film': {}",
            r_before.answer
        );
    }

    #[test]
    fn polar_yes_no_and_inherited_predicative_qa_work_cleanly() {
        use neuroaxis_core::{EpisodeActionRole, EpisodeRoles};
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let v = deterministic_unit_vec(4910, 32);
        let john = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, Some("john".into()), deterministic_unit_vec(4911, 32), None, 1)
            .expect("john");
        mem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);
        let kitchen = mem.resolve_lexeme(&en, "kitchen")[0].0;
        let garden = mem
            .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, Some("garden".into()), deterministic_unit_vec(4912, 32), None, 1)
            .expect("garden");
        mem.bind_lexeme_hebbian("garden", en.clone(), garden, 0.95);

        mem.store_episodic_trace(v, vec![(john, 1.0), (garden, 0.9)], 0.2, 2);
        mem.set_latest_episode_roles(EpisodeRoles {
            agent: Some(john),
            agent_surface: Some("john".into()),
            location: Some(garden),
            location_surface: Some("garden".into()),
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        });

        let r_yes = try_answer_memory_query(&mem, &en, "Is John in the garden?").expect("yes");
        assert!(r_yes.grounded && r_yes.answer.starts_with("yes"), "{}", r_yes.answer);
        let r_no = try_answer_memory_query(&mem, &en, "Is John in the kitchen?").expect("no");
        assert!(r_no.grounded && r_no.answer.starts_with("no"), "{}", r_no.answer);
        let _ = kitchen;

        let winona = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, Some("winona".into()), deterministic_unit_vec(4913, 32), None, 1)
            .expect("winona");
        mem.bind_lexeme_hebbian("winona", en.clone(), winona, 0.95);
        let sheep = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, Some("sheep".into()), deterministic_unit_vec(4914, 32), None, 1)
            .expect("sheep");
        mem.bind_lexeme_hebbian("sheep", en.clone(), sheep, 0.95);
        let mouse = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, Some("mouse".into()), deterministic_unit_vec(4915, 32), None, 1)
            .expect("mouse");
        mem.bind_lexeme_hebbian("mouse", en.clone(), mouse, 0.95);
        mem.learn_relation_with_source(
            winona,
            SemanticRelationKind::Hypernym,
            sheep,
            0.9,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            sheep,
            SemanticRelationKind::ActionTarget,
            mouse,
            0.9,
            1,
            RelationSource::HumanDirect,
        );

        let r_pred = try_answer_memory_query(&mem, &en, "What is Winona afraid of?").expect("pred");
        assert!(
            r_pred.grounded && r_pred.answer.contains("mouse"),
            "expected inherited 'mouse', got: {}",
            r_pred.answer
        );
    }

    #[test]
    fn spatial_preposition_polar_qa_and_relation_induction() {
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();
        let rules = crate::grammar_rules::default_grammar_rule_store();
        let ws = vec![0.0_f32; 32];

        let ind1 = crate::discourse::try_induce_typed_relations_with_grammar(
            &mut mem,
            &en,
            "marble is on pedestal",
            &ws,
            1,
            RelationSource::HumanDirect,
            rules,
        )
        .expect("induce on");
        assert!(ind1.is_some(), "expected 'marble is on pedestal' to induce LocatedIn");

        let ind2 = crate::discourse::try_induce_typed_relations_with_grammar(
            &mut mem,
            &en,
            "sphere is behind wall",
            &ws,
            2,
            RelationSource::HumanDirect,
            rules,
        )
        .expect("induce behind");
        assert!(ind2.is_some(), "expected 'sphere is behind wall' to induce LocatedIn");

        let r_on = try_answer_memory_query(&mem, &en, "Is marble on pedestal?").expect("polar on");
        assert!(r_on.grounded && r_on.answer.starts_with("yes"), "{}", r_on.answer);
        let r_beh = try_answer_memory_query(&mem, &en, "Is sphere behind wall?").expect("polar behind");
        assert!(r_beh.grounded && r_beh.answer.starts_with("yes"), "{}", r_beh.answer);
        let r_no = try_answer_memory_query(&mem, &en, "Is marble behind wall?").expect("polar no");
        assert!(r_no.grounded && r_no.answer.starts_with("no"), "{}", r_no.answer);
    }
}

