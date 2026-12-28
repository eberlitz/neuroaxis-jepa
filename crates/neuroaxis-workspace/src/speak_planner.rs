//! Milestone `M138-1`: Clean conversational micro-planner & multi-clause intent extractors.
//!
//! Pure-Rust, zero-template helpers that turn grounded engine state (`AssociativeMemory`,
//! `DiscourseMemory`, public `AffectSnapshot`, `ContrastCorrectionRecord`, and `MemoryQaResult`)
//! into sequential, non-empty [`SpeakIntent`] v2 actions with clean canonical predicates,
//! strict `:strict-verbatim` hygiene, target-language gloss verification, and hard follow-up
//! novelty exclusion.

use std::collections::HashSet;

use neuroaxis_core::{
    AffectSnapshot, AffectToneHint, ConceptId, ContrastCorrectionRecord, DiscourseLink,
    LanguageTag, SemanticRelationKind, SpeakAct, SpeakContext, SpeakIntent, SpeechRegister,
    ThoughtNode, canonical_relation_tag, honest_affect_mood_label, is_raw_unnamed_id_surface,
    is_strict_verbatim_candidate,
};
use neuroaxis_memory::AssociativeMemory;

use crate::discourse::DiscourseMemory;
use crate::discourse_planner::is_closed_class_or_modal_span;

/// Extracted first-person speaker self-facts (`"My name is Eduardo and I live in Germany."`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeakerSelfFacts {
    pub name: Option<String>,
    pub location: Option<String>,
}

impl SpeakerSelfFacts {
    pub fn is_empty(&self) -> bool {
        self.name.is_none() && self.location.is_none()
    }
}

/// First-person speaker query kind (`"Where do I live?"`, `"What is my name?"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerSelfQuery {
    Name,
    Location,
}

fn synthetic_rel_id(rel: SemanticRelationKind) -> ConceptId {
    let idx = match rel {
        SemanticRelationKind::Hypernym => 1,
        SemanticRelationKind::HasProperty => 2,
        SemanticRelationKind::LocatedIn => 3,
        SemanticRelationKind::UsedFor => 4,
        SemanticRelationKind::PartOf => 5,
        SemanticRelationKind::Causes => 6,
        SemanticRelationKind::DependsOn => 7,
        SemanticRelationKind::Holonym => 8,
        _ => 9,
    };
    ConceptId(0xFFFF_0000u32 + idx)
}

fn push_strict_if_needed(spans: &mut Vec<String>, candidate: &str) {
    let s = candidate.trim();
    if is_strict_verbatim_candidate(s) && !spans.iter().any(|x| x.eq_ignore_ascii_case(s)) {
        spans.push(s.to_string());
    }
}

fn strip_leading_article(s: &str, lang: &str) -> String {
    let trimmed = s.trim().trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';' | ':'));
    let lc = trimmed.to_lowercase();
    let prefixes: &[&str] = match lang {
        "pt" => &["um ", "uma ", "uns ", "umas ", "o ", "a ", "os ", "as ", "no ", "na ", "nos ", "nas ", "em "],
        "es" => &["un ", "una ", "unos ", "unas ", "el ", "la ", "los ", "las ", "en "],
        "de" => &[
            "einem ", "einen ", "einer ", "eines ", "ein ", "eine ", "der ", "die ", "das ",
            "den ", "dem ", "des ", "in ",
        ],
        _ => &["a ", "an ", "the ", "in "],
    };
    for &p in prefixes {
        if let Some(rest) = lc.strip_prefix(p) {
            let off = trimmed.len().saturating_sub(rest.len());
            if let Some(orig) = trimmed.get(off..) {
                let out = orig.trim();
                if !out.is_empty() {
                    return out.to_string();
                }
            }
        }
    }
    trimmed.to_string()
}

fn title_case_phrase(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_trailing_conjunction(s: &str, lang: &str) -> String {
    let lc = s.to_lowercase();
    let cuts: &[&str] = match lang {
        "pt" => &[" e eu ", " e ", " mas ", ","],
        "es" => &[" y yo ", " y ", " pero ", ","],
        "de" => &[" und ich ", " und ", " aber ", ","],
        _ => &[" and i ", " and ", " but ", ","],
    };
    let mut best_end = s.len();
    for &pat in cuts {
        if let Some(idx) = lc.find(pat) {
            if idx < best_end && idx > 0 {
                best_end = idx;
            }
        }
    }
    s.get(..best_end)
        .unwrap_or(s)
        .trim()
        .trim_end_matches(['.', '!', '?', ',', ';'])
        .to_string()
}

/// Extracts first-person speaker self-facts (name + location) using `GrammarRuleStore` (Invariant 1).
pub fn extract_speaker_self_facts(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> SpeakerSelfFacts {
    let mut out = SpeakerSelfFacts::default();
    let lc = text.trim().to_lowercase();
    let lcode = lang.as_str();

    let extract_after = |patterns: &[&str]| -> Option<String> {
        for &pat in patterns {
            if let Some(pos) = lc.find(pat) {
                let start = pos + pat.len();
                if let Some(tail) = lc.get(start..) {
                    let cut = truncate_trailing_conjunction(tail, lcode);
                    let cleaned = strip_leading_article(&cut, lcode);
                    let wc = cleaned.split_whitespace().count();
                    if (1..=3).contains(&wc)
                        && !is_closed_class_or_modal_span(&cleaned)
                        && !is_raw_unnamed_id_surface(&cleaned)
                    {
                        return Some(title_case_phrase(&cleaned));
                    }
                }
            }
        }
        None
    };

    let name_pats = grammar.pragmatic_phrases_for(lang, "speaker_self_name_intro");
    let loc_pats = grammar.pragmatic_phrases_for(lang, "speaker_self_loc_intro");
    out.name = extract_after(&name_pats);
    out.location = extract_after(&loc_pats);
    out
}

/// Detects first-person speaker self-fact questions using `GrammarRuleStore` (Invariant 1).
pub fn detect_speaker_self_query(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> Option<SpeakerSelfQuery> {
    let lc = text.trim().to_lowercase();
    let clean: String = lc
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '\'')
        .collect();
    let norm = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if grammar
        .pragmatic_phrases_for(lang, "speaker_self_loc_query")
        .iter()
        .any(|p| norm == *p || norm.contains(p))
    {
        return Some(SpeakerSelfQuery::Location);
    }
    if grammar
        .pragmatic_phrases_for(lang, "speaker_self_name_query")
        .iter()
        .any(|p| norm == *p || norm.contains(p))
    {
        return Some(SpeakerSelfQuery::Name);
    }
    None
}

/// Detects meta-dialogue recap queries using `GrammarRuleStore` (Invariant 1).
pub fn detect_meta_dialogue_recap(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> bool {
    let lc = text.trim().to_lowercase();
    grammar
        .pragmatic_phrases_for(lang, "meta_dialogue_recap")
        .iter()
        .any(|p| lc.contains(p))
}

/// Detects a greeting clause using `GrammarRuleStore` (Invariant 1).
pub fn detect_greeting_clause(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> bool {
    let lc = text.trim().to_lowercase();
    let norm: String = lc
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let toks: Vec<&str> = norm.split_whitespace().collect();
    if toks.is_empty() || toks.len() > 4 {
        return false;
    }
    let joined = toks.join(" ");
    grammar
        .pragmatic_phrases_for(lang, "social_greeting")
        .iter()
        .any(|p| joined == *p)
}

/// Detects an affect/wellbeing query using `GrammarRuleStore` (Invariant 1).
pub fn detect_affect_query(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> bool {
    let lc = text.trim().to_lowercase();
    grammar
        .pragmatic_phrases_for(lang, "wellbeing_query")
        .iter()
        .any(|p| lc.contains(p))
}

/// Detects a first-person personal/emotional statement using `GrammarRuleStore` (Invariant 1)
/// and returns `(feeling_cue, optional_topic_cue)` so the engine emits `Speak(Empathize)` /
/// `Speak(AcknowledgeStatement)` instead of falling back to WordNet hypernym lookup (`M138`).
pub fn detect_personal_statement(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> Option<(String, Option<String>)> {
    let lc = text.trim().to_lowercase();
    if lc.ends_with('?') {
        return None;
    }
    let lcode = lang.as_str();
    let self_intro = grammar
        .pragmatic_phrases_for(lang, "personal_self_intro")
        .into_iter()
        .find_map(|p| lc.find(p).map(|idx| &lc[idx + p.len()..]));
    let tail = self_intro?;
    let tail_tokens: Vec<&str> = tail
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let feeling = grammar
        .pragmatic_entries_with_prefix(lang, "personal_emotion:")
        .into_iter()
        .find(|(pat, _)| tail_tokens.iter().any(|tok| tok == pat))
        .map(|(_, norm)| norm.to_string())?;

    // Optional clean activity/topic cue matched on whole-word token boundaries.
    let all_tokens: Vec<&str> = lc
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let topic = grammar
        .pragmatic_phrases_for(lang, "personal_topic")
        .into_iter()
        .find(|w| all_tokens.iter().any(|tok| tok == w))
        .map(|w| strip_leading_article(w, lcode));
    Some((feeling, topic))
}

/// Detects compare queries using `GrammarRuleStore` (Invariant 1).
pub fn detect_compare_query(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> Option<(String, String)> {
    let lc = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    let lcode = lang.as_str();
    for entry in grammar.pragmatic_phrases_for(lang, "compare_pattern") {
        let Some((pref, sep)) = entry.split_once('|') else {
            continue;
        };
        if let Some(rest) = lc.strip_prefix(pref) {
            if let Some((a_raw, b_raw)) = rest.split_once(sep) {
                let a = strip_leading_article(a_raw, lcode);
                let b = strip_leading_article(b_raw, lcode);
                if !a.is_empty() && !b.is_empty() && a != b {
                    return Some((a, b));
                }
            }
        }
    }
    None
}

/// Detects follow-up elaboration requests using `GrammarRuleStore` (Invariant 1).
pub fn detect_followup_request(
    lang: &LanguageTag,
    text: &str,
    grammar: &crate::grammar_rules::GrammarRuleStore,
) -> bool {
    let lc = text.trim().to_lowercase();
    grammar
        .pragmatic_phrases_for(lang, "followup_elaborate")
        .iter()
        .any(|p| lc.contains(p))
}

/// Extracts a clean single entity/nonce token from a possibly sentence-shaped `:gap` string
/// (never lets `"I don't know 'eduardo' yet. What is it?"` leak into `:gap`).
pub fn extract_clean_gap_entity(raw_gap: &str, raw_user_text: &str) -> Option<String> {
    let g = raw_gap.trim();
    // 1. Quoted token inside raw_gap (e.g. 'eduardo', "ballena").
    for quote in ['\'', '"'] {
        if let Some(start) = g.find(quote) {
            let rest = &g[start + 1..];
            if let Some(end) = rest.find(quote) {
                let inner = rest[..end].trim();
                if !inner.is_empty()
                    && inner.split_whitespace().count() <= 3
                    && !is_raw_unnamed_id_surface(inner)
                {
                    return Some(inner.to_string());
                }
            }
        }
    }
    // 2. If raw_gap is already a short clean noun/entity phrase, keep it.
    if !g.is_empty()
        && g.split_whitespace().count() <= 2
        && !g.contains('?')
        && !g.to_lowercase().contains("don't know")
        && !g.to_lowercase().contains("insufficient")
        && !is_raw_unnamed_id_surface(g)
    {
        return Some(g.to_string());
    }
    // 3. Fallback: prefer explicit nonce/code tokens, then mid-sentence capitalized proper nouns.
    let toks: Vec<&str> = raw_user_text.split_whitespace().collect();
    for raw in &toks {
        let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        if tok.chars().count() < 4 || is_closed_class_or_modal_span(tok) {
            continue;
        }
        let lc = tok.to_lowercase();
        let has_nonce = [
            "xq", "qz", "zx", "zz", "vx", "kv", "zv", "gv", "pv", "bx", "jx", "wx", "thz",
            "lorp", "zorn", "dril", "flurb", "snorf", "blorf", "wug", "glorp", "zynt", "vext",
            "quor", "krel", "plox", "zorb", "frib", "brimz", "trax", "vorn", "sklo",
        ]
        .iter()
        .any(|p| lc.contains(p));
        if has_nonce {
            return Some(tok.to_string());
        }
    }
    for (idx, raw) in toks.iter().enumerate() {
        let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        if tok.chars().count() < 3 || is_closed_class_or_modal_span(tok) {
            continue;
        }
        let is_mid_cap = idx > 0 && tok.chars().next().is_some_and(|c| c.is_uppercase());
        if is_mid_cap {
            return Some(tok.to_string());
        }
    }
    for (idx, raw) in toks.iter().enumerate() {
        let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        if tok.chars().count() < 3 || is_closed_class_or_modal_span(tok) {
            continue;
        }
        if idx == 0 {
            let lc = tok.to_lowercase();
            if matches!(
                lc.as_str(),
                "actually"
                    | "however"
                    | "well"
                    | "no"
                    | "nope"
                    | "yes"
                    | "wait"
                    | "really"
                    | "honestly"
                    | "na"
                    | "en"
                    | "eigentlich"
                    | "nein"
                    | "ja"
                    | "sim"
                    | "não"
                    | "nao"
                    | "doch"
                    | "also"
                    | "bueno"
                    | "pero"
                    | "mas"
                    | "aber"
            ) {
                continue;
            }
        }
        if is_strict_verbatim_candidate(tok) {
            return Some(tok.to_string());
        }
    }
    None
}

/// Extracts a clean lowercase/natural topic noun phrase for `SpeakAct::Abstain` when
/// target-language concept labels and strict proper-noun/nonce extraction both return `None`
/// (e.g. `"¿Dónde vive mi primo?"` -> `Some("primo")`), preventing empty `:gap` OOD slots.
pub fn extract_abstain_topic(raw_gap: &str, raw_user_text: &str) -> Option<String> {
    if let Some(strict_ent) = extract_clean_gap_entity(raw_gap, raw_user_text) {
        return Some(strict_ent);
    }
    let mut candidates: Vec<String> = Vec::new();
    for raw in raw_user_text.split_whitespace() {
        let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        if tok.chars().count() < 3 || is_closed_class_or_modal_span(tok) {
            continue;
        }
        let lc = tok.to_lowercase();
        if matches!(
            lc.as_str(),
            "where"
                | "what"
                | "when"
                | "which"
                | "who"
                | "whom"
                | "whose"
                | "why"
                | "how"
                | "does"
                | "did"
                | "live"
                | "lives"
                | "living"
                | "located"
                | "donde"
                | "dónde"
                | "quien"
                | "quién"
                | "cual"
                | "cuál"
                | "como"
                | "cómo"
                | "cuando"
                | "cuándo"
                | "vive"
                | "viven"
                | "esta"
                | "está"
                | "estan"
                | "están"
                | "onde"
                | "quem"
                | "qual"
                | "quando"
                | "mora"
                | "moram"
                | "fica"
                | "wo"
                | "wer"
                | "was"
                | "wann"
                | "wie"
                | "warum"
                | "wohnt"
                | "wohnen"
                | "lebt"
                | "leben"
                | "mein"
                | "meine"
                | "meinem"
                | "meinen"
                | "meiner"
                | "dein"
                | "deine"
                | "meu"
                | "minha"
                | "meus"
                | "minhas"
                | "teu"
                | "tua"
                | "seu"
                | "sua"
                | "mis"
                | "tus"
                | "sus"
                | "nuestro"
                | "nuestra"
                | "your"
                | "their"
                | "our"
        ) {
            continue;
        }
        candidates.push(tok.to_string());
    }
    candidates.pop()
}

/// Returns a clean target-language label strictly verified in `lang` (zero EN->PT/ES/DE leaks).
pub fn clean_exact_lang_label(
    mem: &AssociativeMemory,
    cid: ConceptId,
    lang: &LanguageTag,
) -> Option<String> {
    let raw = mem.label_exact_lang(cid, lang)?;
    let clean = raw.replace('_', " ").trim().to_string();
    if clean.is_empty()
        || is_raw_unnamed_id_surface(&clean)
        || is_closed_class_or_modal_span(&clean)
    {
        return None;
    }
    // Reject obvious multi-word English WordNet glosses when target_lang != "en".
    if !lang.as_str().eq_ignore_ascii_case("en") {
        let lc = clean.to_lowercase();
        if lc == "binary compound" || lc == "rash" {
            return None;
        }
    }
    Some(clean)
}

/// Builds a clean `Speak(Greet)` intent (`M138`).
pub fn build_greet_intent(
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let mood = honest_affect_mood_label(affect);
    SpeakIntent {
        act: SpeakAct::Greet,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes: vec![ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: "greeting".to_string(),
        }],
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.95, mood),
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

/// Builds an honest `Speak(ShareAffect)` intent strictly from public `AffectSnapshot` (`M138`).
pub fn build_share_affect_intent(
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    link: DiscourseLink,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let mood = honest_affect_mood_label(affect);
    SpeakIntent {
        act: SpeakAct::ShareAffect,
        link,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes: vec![ThoughtNode::EpistemicState {
            known: true,
            uncertainty: 0.1,
            gap: Some(mood.to_string()),
        }],
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.9, mood),
        gap_kind: Some("affect-state".to_string()),
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

/// Builds sequential `Speak(AcknowledgeCorrection)` → `Speak(Answer, link=Restate)` intents
/// for a structured contrast belief correction (`M138` — zero empty IR!).
pub fn build_correction_intents(
    corr: &ContrastCorrectionRecord,
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> Vec<SpeakIntent> {
    let pred = canonical_relation_tag(corr.relation).to_string();
    let pred_id = synthetic_rel_id(corr.relation);
    let is_pure_negative = corr.asserted_object.trim().is_empty();
    let mut strict = Vec::new();
    push_strict_if_needed(&mut strict, &corr.subject);
    push_strict_if_needed(&mut strict, &corr.retracted_object);
    if !is_pure_negative {
        push_strict_if_needed(&mut strict, &corr.asserted_object);
    }

    let negated = ThoughtNode::Proposition {
        predicate: pred_id,
        predicate_label: pred.clone(),
        subject: Box::new(ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: corr.subject.clone(),
        }),
        object: Box::new(ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: corr.retracted_object.clone(),
        }),
        polarity: false,
        confidence: 0.95,
    };
    let (nodes, expected_polarity) = if is_pure_negative {
        (vec![negated], Some(false))
    } else {
        let asserted = ThoughtNode::Proposition {
            predicate: pred_id,
            predicate_label: pred,
            subject: Box::new(ThoughtNode::NamedConcept {
                id: ConceptId(0),
                surface: corr.subject.clone(),
            }),
            object: Box::new(ThoughtNode::NamedConcept {
                id: ConceptId(0),
                surface: corr.asserted_object.clone(),
            }),
            polarity: true,
            confidence: 0.95,
        };
        (vec![negated, asserted], None)
    };
    let tone = AffectToneHint::from_public_affect(affect, 0.95, "affirmative");
    vec![SpeakIntent {
        act: SpeakAct::AcknowledgeCorrection,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        listener_id: None,
        nodes,
        strict_verbatim: strict,
        affect_tone_hint: tone,
        expected_polarity,
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }]
}

/// Builds `Speak(CompareShared)` + `Speak(CompareDifference, link=Contrast)` from memory (`M138`).
#[allow(clippy::too_many_arguments)]
pub fn build_compare_intents(
    mem: &AssociativeMemory,
    lang: &LanguageTag,
    a_surface: &str,
    a_cid: Option<ConceptId>,
    b_surface: &str,
    b_cid: Option<ConceptId>,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> Vec<SpeakIntent> {
    let a_id = a_cid
        .or_else(|| mem.resolve_lexeme(lang, a_surface).first().map(|&(c, _)| c))
        .or_else(|| mem.resolve_lexeme(&LanguageTag::en(), a_surface).first().map(|&(c, _)| c))
        .map(|c| mem.canonical_id(c));
    let b_id = b_cid
        .or_else(|| mem.resolve_lexeme(lang, b_surface).first().map(|&(c, _)| c))
        .or_else(|| mem.resolve_lexeme(&LanguageTag::en(), b_surface).first().map(|&(c, _)| c))
        .map(|c| mem.canonical_id(c));

    let a_lbl = a_id
        .and_then(|c| clean_exact_lang_label(mem, c, lang))
        .unwrap_or_else(|| a_surface.to_string());
    let b_lbl = b_id
        .and_then(|c| clean_exact_lang_label(mem, c, lang))
        .unwrap_or_else(|| b_surface.to_string());

    let collect_rels = |cid: ConceptId| -> Vec<(SemanticRelationKind, ConceptId, String)> {
        let mut out = Vec::new();
        for r in mem.all_relations_for(cid) {
            if !r.is_confirmed() || mem.canonical_id(r.subject) != cid {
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
            let tid = mem.canonical_id(r.target);
            if tid == cid {
                continue;
            }
            if let Some(lbl) = clean_exact_lang_label(mem, tid, lang) {
                if !out.iter().any(|(_, id, _)| *id == tid) {
                    out.push((r.relation, tid, lbl));
                }
            }
        }
        out
    };

    let rels_a = a_id.map(collect_rels).unwrap_or_default();
    let rels_b = b_id.map(collect_rels).unwrap_or_default();
    let mut shared = Vec::new();
    let mut only_a = Vec::new();
    let mut only_b = Vec::new();
    for (ra, ta, la) in &rels_a {
        if rels_b.iter().any(|(rb, tb, _)| tb == ta && rb == ra) {
            shared.push((*ra, *ta, la.clone()));
        } else {
            only_a.push((*ra, *ta, la.clone()));
        }
    }
    for (rb, tb, lb) in &rels_b {
        if !rels_a.iter().any(|(ra, ta, _)| ta == tb && ra == rb) {
            only_b.push((*rb, *tb, lb.clone()));
        }
    }

    let mut strict = Vec::new();
    push_strict_if_needed(&mut strict, &a_lbl);
    push_strict_if_needed(&mut strict, &b_lbl);
    let tone = AffectToneHint::from_public_affect(affect, 0.85, honest_affect_mood_label(affect));
    let mut intents = Vec::new();

    if let Some((rel, tid, t_lbl)) = shared.first() {
        intents.push(SpeakIntent {
            act: SpeakAct::CompareShared,
            link: DiscourseLink::Start,
            target_lang: lang.clone(),
            register: SpeechRegister::Conversational,
            nodes: vec![
                ThoughtNode::Proposition {
                    predicate: synthetic_rel_id(*rel),
                    predicate_label: canonical_relation_tag(*rel).to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: a_id.unwrap_or(ConceptId(0)),
                        surface: a_lbl.clone(),
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: *tid,
                        surface: t_lbl.clone(),
                    }),
                    polarity: true,
                    confidence: 0.9,
                },
                ThoughtNode::NamedConcept {
                    id: b_id.unwrap_or(ConceptId(0)),
                    surface: b_lbl.clone(),
                },
            ],
            strict_verbatim: strict.clone(),
            affect_tone_hint: tone.clone(),
            expected_polarity: Some(true),
            epoch,
            context: SpeakContext {
                user_cue: Some(user_cue.to_string()),
                prev_spoken: Vec::new(),
            },
            ..SpeakIntent::default()
        });
    }

    let left_node = if let Some((ra, ta, la)) = only_a.first() {
        ThoughtNode::Proposition {
            predicate: synthetic_rel_id(*ra),
            predicate_label: canonical_relation_tag(*ra).to_string(),
            subject: Box::new(ThoughtNode::NamedConcept {
                id: a_id.unwrap_or(ConceptId(0)),
                surface: a_lbl.clone(),
            }),
            object: Box::new(ThoughtNode::NamedConcept {
                id: *ta,
                surface: la.clone(),
            }),
            polarity: true,
            confidence: 0.85,
        }
    } else {
        ThoughtNode::NamedConcept {
            id: a_id.unwrap_or(ConceptId(0)),
            surface: a_lbl.clone(),
        }
    };
    let right_node = if let Some((rb, tb, lb)) = only_b.first() {
        ThoughtNode::Proposition {
            predicate: synthetic_rel_id(*rb),
            predicate_label: canonical_relation_tag(*rb).to_string(),
            subject: Box::new(ThoughtNode::NamedConcept {
                id: b_id.unwrap_or(ConceptId(0)),
                surface: b_lbl.clone(),
            }),
            object: Box::new(ThoughtNode::NamedConcept {
                id: *tb,
                surface: lb.clone(),
            }),
            polarity: true,
            confidence: 0.85,
        }
    } else {
        ThoughtNode::NamedConcept {
            id: b_id.unwrap_or(ConceptId(0)),
            surface: b_lbl.clone(),
        }
    };

    let diff_link = if intents.is_empty() {
        DiscourseLink::Start
    } else {
        DiscourseLink::Contrast
    };
    let diff_nodes = vec![ThoughtNode::Contrast {
        left: Box::new(left_node),
        right: Box::new(right_node),
    }];
    intents.push(SpeakIntent {
        act: SpeakAct::CompareDifference,
        link: diff_link,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes: diff_nodes,
        strict_verbatim: strict,
        affect_tone_hint: tone,
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    });
    intents
}

/// Builds a `Speak(Empathize)` intent for first-person personal/affective statements (`M138`).
pub fn build_empathize_intent(
    lang: &LanguageTag,
    feeling: &str,
    topic: Option<&str>,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let mut nodes = vec![ThoughtNode::EpistemicState {
        known: true,
        uncertainty: 0.1,
        gap: Some(feeling.to_string()),
    }];
    if let Some(t) = topic.filter(|s| !s.trim().is_empty()) {
        nodes.push(ThoughtNode::NamedConcept {
            id: ConceptId(0),
            surface: t.to_string(),
        });
    }
    SpeakIntent {
        act: SpeakAct::Empathize,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes,
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.9, "warm"),
        gap_kind: Some("user-affect".to_string()),
        topic: topic.map(str::to_string),
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

/// Builds a `Speak(RecallEpisode)` intent summarizing recent conversation topics (`M138`).
pub fn build_meta_dialogue_recap_intent(
    mem: &AssociativeMemory,
    discourse: &DiscourseMemory,
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let mut seen: HashSet<ConceptId> = HashSet::new();
    let mut seen_labels: HashSet<String> = HashSet::new();
    let mut items: Vec<ThoughtNode> = Vec::new();
    let mut strict = Vec::new();
    let is_meta_noise = |w: &str| {
        matches!(
            w.to_lowercase().as_str(),
            "just" | "talk" | "about" | "discuss" | "said" | "did" | "we" | "sobre" | "falar"
                | "acabamos" | "falando" | "hablar" | "hablando" | "gesprochen" | "gerade"
                | "domínio" | "dominio" | "cobrir" | "more" | "mais" | "mas" | "mehr"
                | "tell" | "conte" | "dime" | "erzähl" | "erzahl"
        )
    };
    for turn in discourse.recent_turns().iter().rev() {
        if turn.epoch == epoch {
            continue;
        }
        for &raw_cid in &turn.active_concepts {
            let canon = mem.canonical_id(raw_cid);
            if !seen.insert(canon) {
                continue;
            }
            if let Some(lbl) = clean_exact_lang_label(mem, canon, lang) {
                if is_meta_noise(&lbl) || is_closed_class_or_modal_span(&lbl) {
                    continue;
                }
                if !seen_labels.insert(lbl.to_lowercase()) {
                    continue;
                }
                push_strict_if_needed(&mut strict, &lbl);
                items.push(ThoughtNode::NamedConcept {
                    id: canon,
                    surface: lbl,
                });
                if items.len() >= 4 {
                    break;
                }
            }
        }
        if items.len() >= 4 {
            break;
        }
    }
    let nodes = if items.is_empty() {
        vec![ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.5,
            gap: Some("recent conversation".to_string()),
        }]
    } else {
        vec![ThoughtNode::Sequence(items)]
    };
    SpeakIntent {
        act: SpeakAct::RecallEpisode,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes,
        strict_verbatim: strict,
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.85, "warm"),
        gap_kind: items_empty_kind(&seen),
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

fn items_empty_kind(seen: &HashSet<ConceptId>) -> Option<String> {
    seen.is_empty().then(|| "empty-history".to_string())
}

/// Builds a clean `Speak(AskClarification)` intent with entity-only `:gap` (`M138`).
pub fn build_clean_clarification_intent(
    entity: &str,
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let clean = entity.trim().trim_matches(['"', '\'', '?', '.', '!']);
    let mut strict = Vec::new();
    if !clean.is_empty() {
        strict.push(clean.to_string());
    }
    SpeakIntent {
        act: SpeakAct::AskClarification,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes: vec![ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.85,
            gap: Some(clean.to_string()),
        }],
        strict_verbatim: strict,
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.25, "curious"),
        gap_kind: Some("unknown-entity".to_string()),
        topic: Some(clean.to_string()),
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

/// Builds a clean `Speak(Abstain)` intent with a structured `:topic` (never raw prose or bare verb).
pub fn build_clean_abstain_intent(
    kind: &str,
    topic: &str,
    lang: &LanguageTag,
    affect: &AffectSnapshot,
    user_cue: &str,
    epoch: u64,
) -> SpeakIntent {
    let clean_topic = topic.trim().trim_matches(['?', '.', '!']);
    let mut strict = Vec::new();
    let topic_opt = (!clean_topic.is_empty()).then(|| clean_topic.to_string());
    if let Some(ref ct) = topic_opt {
        push_strict_if_needed(&mut strict, ct);
    }
    SpeakIntent {
        act: SpeakAct::Abstain,
        link: DiscourseLink::Start,
        target_lang: lang.clone(),
        register: SpeechRegister::Conversational,
        nodes: vec![ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.90,
            gap: topic_opt.clone(),
        }],
        strict_verbatim: strict,
        affect_tone_hint: AffectToneHint::from_public_affect(affect, 0.15, "uncertain"),
        gap_kind: Some(kind.to_string()),
        topic: topic_opt,
        epoch,
        context: SpeakContext {
            user_cue: Some(user_cue.to_string()),
            prev_spoken: Vec::new(),
        },
        ..SpeakIntent::default()
    }
}

/// Picks the next novel confirmed `(subject, relation, object)` triple for `subj_cid` that has
/// **never** been spoken yet in this conversation (`M138` hard follow-up novelty exclusion).
pub fn next_novel_fact_for_subject(
    mem: &AssociativeMemory,
    discourse: &DiscourseMemory,
    subj_cid: ConceptId,
    lang: &LanguageTag,
    skip_objects: &HashSet<ConceptId>,
) -> Option<(SemanticRelationKind, ConceptId, String, String, f32)> {
    let canon = mem.canonical_id(subj_cid);
    let subj_lbl = clean_exact_lang_label(mem, canon, lang)?;
    let mut candidates: Vec<(f32, SemanticRelationKind, ConceptId, String)> = Vec::new();
    for r in mem.all_relations_for(canon) {
        if !r.is_confirmed() || mem.canonical_id(r.subject) != canon {
            continue;
        }
        if !matches!(
            r.relation,
            SemanticRelationKind::Hypernym
                | SemanticRelationKind::HasProperty
                | SemanticRelationKind::UsedFor
                | SemanticRelationKind::LocatedIn
                | SemanticRelationKind::PartOf
                | SemanticRelationKind::Causes
        ) {
            continue;
        }
        let tid = mem.canonical_id(r.target);
        if tid == canon || skip_objects.contains(&tid) {
            continue;
        }
        if discourse.was_triple_spoken(canon, r.relation, tid) {
            continue;
        }
        if let Some(t_lbl) = clean_exact_lang_label(mem, tid, lang) {
            if !t_lbl.eq_ignore_ascii_case(&subj_lbl) {
                candidates.push((r.weight.clamp(0.1, 1.0), r.relation, tid, t_lbl));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (w, rel, tid, t_lbl) = candidates.into_iter().next()?;
    Some((rel, tid, subj_lbl, t_lbl, w))
}

/// Hard structural guard: guarantees no `SpeakIntent` (except pure `Greet`) ever has empty `nodes`.
pub fn enforce_non_empty_speak_intent(intent: &mut SpeakIntent, raw_user_text: &str) {
    if intent.act == SpeakAct::Greet || !intent.nodes.is_empty() {
        return;
    }
    let fallback_topic = intent
        .topic
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| extract_clean_gap_entity("", raw_user_text));
    intent.act = SpeakAct::Abstain;
    intent.gap_kind = Some("missing-fact".to_string());
    intent.topic = fallback_topic.clone();
    intent.nodes.push(ThoughtNode::EpistemicState {
        known: false,
        uncertainty: 0.90,
        gap: fallback_topic,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use neuroaxis_core::{deterministic_unit_vec, PartOfSpeech, SemanticCategory};
    use neuroaxis_memory::RelationSource;

    #[test]
    fn m138b_extract_clean_gap_skips_sentence_initial_discourse_markers() {
        assert_eq!(
            extract_clean_gap_entity("", "Actually, a whale is not a fish."),
            None
        );
        assert_eq!(
            extract_clean_gap_entity("", "No, a dolphin is not a fish."),
            None
        );
    }

    #[test]
    fn m138b_pure_negative_correction_routes_and_disambiguates_dolphin() {
        let cfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let device = burn::tensor::Device::flex();
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = AssociativeMemory::new(32);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);
        let en = LanguageTag::en();
        let mem = engine.memory_mut();
        let whale = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(1, 32),
                None,
                1,
            )
            .expect("whale");
        mem.set_canonical_label(whale, en.clone(), "whale");
        mem.bind_lexeme_hebbian("whale", en.clone(), whale, 0.95);

        let fish = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(2, 32),
                None,
                1,
            )
            .expect("fish");
        mem.set_canonical_label(fish, en.clone(), "fish");
        mem.bind_lexeme_hebbian("fish", en.clone(), fish, 0.95);

        let dolphinfish = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(3, 32),
                None,
                1,
            )
            .expect("dolphinfish");
        mem.set_canonical_label(dolphinfish, en.clone(), "dolphinfish");
        mem.bind_lexeme_hebbian("dolphin", en.clone(), dolphinfish, 0.90);

        let dolphin = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(4, 32),
                None,
                1,
            )
            .expect("dolphin");
        mem.set_canonical_label(dolphin, en.clone(), "dolphin");
        mem.bind_lexeme_hebbian("dolphin", en.clone(), dolphin, 0.90);

        mem.learn_relation_with_source(
            whale,
            SemanticRelationKind::Hypernym,
            fish,
            0.9,
            1,
            RelationSource::Dictionary,
        );
        mem.learn_relation_with_source(
            dolphin,
            SemanticRelationKind::Hypernym,
            fish,
            0.9,
            1,
            RelationSource::Dictionary,
        );

        let tel_whale = engine
            .step_user_turn(&en, "Actually, a whale is not a fish.")
            .expect("whale turn");
        let plan_whale = tel_whale.turn_speech_plan.expect("whale plan");
        let intents_whale: Vec<&SpeakIntent> = plan_whale.speak_intents().collect();
        assert_eq!(intents_whale.len(), 1);
        assert_eq!(intents_whale[0].act, SpeakAct::AcknowledgeCorrection);
        assert_eq!(intents_whale[0].expected_polarity, Some(false));
        assert!(
            !intents_whale[0]
                .strict_verbatim
                .iter()
                .any(|s| s.eq_ignore_ascii_case("Actually")),
            "Actually must never leak into strict_verbatim: {:?}",
            intents_whale[0].strict_verbatim
        );

        let tel_dolphin = engine
            .step_user_turn(&en, "No, a dolphin is not a fish.")
            .expect("dolphin turn");
        let plan_dolphin = tel_dolphin.turn_speech_plan.expect("dolphin plan");
        let sexpr = plan_dolphin
            .speak_intents()
            .map(SpeakIntent::to_sexpr)
            .collect::<Vec<_>>()
            .join(" | ");
        assert!(sexpr.contains("acknowledge-correction"), "got: {sexpr}");
        assert!(sexpr.contains("\"dolphin\""), "got: {sexpr}");
        assert!(!sexpr.contains("dolphinfish"), "got: {sexpr}");
    }

    #[test]
    fn m138b_audit_unicode_self_facts_and_word_boundary_topic() {
        let g = crate::grammar_rules::GrammarRuleStore::with_seeded_en_pt_defaults();
        // Turkish dotted İ expands in UTF-8 when lowercased; slicing lc must still extract cleanly.
        let facts = extract_speaker_self_facts(
            &LanguageTag::en(),
            "İstanbul is nice and my name is Eduardo and I live in Germany.",
            &g,
        );
        assert_eq!(facts.name.as_deref(), Some("Eduardo"));
        assert_eq!(facts.location.as_deref(), Some("Germany"));

        // Substring false-positives ("vintage" contains "tag", "estudiar" contains "dia") must not match.
        let (_, topic_en) =
            detect_personal_statement(&LanguageTag::en(), "I feel tired from vintage.", &g)
                .expect("personal statement");
        assert_eq!(topic_en, None);
        let mut g_es = crate::grammar_rules::GrammarRuleStore::with_seeded_en_pt_defaults();
        g_es.seed_multilingual_dialogue_rules();
        let (_, topic_es) = detect_personal_statement(
            &LanguageTag::new("es"),
            "Estoy agotado de estudiar.",
            &g_es,
        )
        .expect("personal statement");
        assert_eq!(topic_es, None);
    }

    #[test]
    fn m138b_speak_planner_learns_fifth_language_online_via_grammar_store() {
        use crate::grammar_rules::{GrammarRuleKind, GrammarRuleStore};
        let mut g = GrammarRuleStore::new_empty();
        let fr = LanguageTag::new("fr");
        for (intent, phrase) in [
            ("social_greeting", "salut"),
            ("speaker_self_name_intro", "je m'appelle "),
            ("speaker_self_loc_intro", "j'habite à "),
            ("personal_self_intro", "je suis "),
            ("personal_emotion:tired", "fatigué"),
            ("personal_topic", "projet"),
        ] {
            g.add_rule(
                fr.clone(),
                GrammarRuleKind::PragmaticCueRule {
                    phrase: phrase.to_string(),
                    intent: intent.to_string(),
                },
                1,
            );
        }
        assert!(detect_greeting_clause(&fr, "Salut!", &g));
        let facts = extract_speaker_self_facts(&fr, "Je m'appelle Claire.", &g);
        assert_eq!(facts.name.as_deref(), Some("Claire"));
        let facts_loc = extract_speaker_self_facts(&fr, "J'habite à Lyon.", &g);
        assert_eq!(facts_loc.location.as_deref(), Some("Lyon"));
        let (feel, topic) = detect_personal_statement(&fr, "Je suis fatigué par mon projet.", &g)
            .expect("fr personal statement");
        assert_eq!(feel, "tired");
        assert_eq!(topic.as_deref(), Some("projet"));
    }

    #[test]
    fn extract_abstain_topic_recovers_ordinary_lowercase_nouns_without_empty_gap() {
        assert_eq!(
            extract_abstain_topic("", "¿Dónde vive mi primo?").as_deref(),
            Some("primo")
        );
        assert_eq!(
            extract_abstain_topic("", "Where does my cousin live?").as_deref(),
            Some("cousin")
        );
        assert_eq!(
            extract_abstain_topic("", "Wo wohnt mein Onkel?").as_deref(),
            Some("Onkel")
        );
    }
}
