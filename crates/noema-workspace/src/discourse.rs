//! Milestone 18 Continuous Discourse Reader: contraction normalization, lightweight
//! technical/diff hygiene, clause segmentation, rolling working-memory coreference,
//! and table-driven EN/PT typed relation induction without an LLM or separate code brain.

use noema_core::{
    CognitiveAction, ConceptId, EpisodeRoles, LanguageTag, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, normalize_token, tokenize_words,
};
use noema_memory::{AssociativeMemory, MemoryError, RelationLearnStatus, RelationSource};

/// Technical log/diff status cue extracted directly via standard text ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TechnicalCue {
    Added,
    Removed,
    Error,
    Failed,
    Passed,
    Warning,
    Panic,
    Timeout,
}

impl TechnicalCue {
    /// Clean lexical word injected into discourse tokens for normal conceptual grounding.
    pub const fn surface_word(self) -> &'static str {
        match self {
            Self::Added => "addition",
            Self::Removed => "removal",
            Self::Error => "error",
            Self::Failed => "failure",
            Self::Passed => "pass",
            Self::Warning => "warning",
            Self::Panic => "panic",
            Self::Timeout => "timeout",
        }
    }
}

/// Result of normalizing contractions, `snake_case`/`camelCase`, and diff/log markers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscourseNormalized {
    pub normalized: String,
    pub contractions_expanded: usize,
    pub split_identifiers: Vec<String>,
    pub technical_cues: Vec<TechnicalCue>,
}

const EN_CONTRACTIONS: &[(&str, &str)] = &[
    ("what's", "what is"),
    ("whats", "what is"),
    ("who's", "who is"),
    ("where's", "where is"),
    ("wheres", "where is"),
    ("why's", "why is"),
    ("whys", "why is"),
    ("how's", "how is"),
    ("that's", "that is"),
    ("there's", "there is"),
    ("it's", "it is"),
    ("he's", "he is"),
    ("she's", "she is"),
    ("i'm", "i am"),
    ("you're", "you are"),
    ("we're", "we are"),
    ("they're", "they are"),
    ("don't", "do not"),
    ("dont", "do not"),
    ("doesn't", "does not"),
    ("doesnt", "does not"),
    ("didn't", "did not"),
    ("didnt", "did not"),
    ("can't", "cannot"),
    ("cant", "cannot"),
    ("won't", "will not"),
    ("wont", "will not"),
    ("isn't", "is not"),
    ("isnt", "is not"),
    ("aren't", "are not"),
    ("arent", "are not"),
    ("wasn't", "was not"),
    ("wasnt", "was not"),
    ("weren't", "were not"),
    ("werent", "were not"),
    ("haven't", "have not"),
    ("havent", "have not"),
    ("hasn't", "has not"),
    ("hasnt", "has not"),
];

const PT_CONTRACTIONS: &[(&str, &str)] = &[
    ("pra", "para"),
    ("tá", "está"),
    ("ta", "está"),
    ("vc", "você"),
    ("d'água", "de água"),
];

fn lookup_contraction(tok_lower: &str, lang: &LanguageTag) -> Option<&'static str> {
    if lang.as_str() == "pt" {
        if let Some(&(_, exp)) = PT_CONTRACTIONS.iter().find(|&&(c, _)| c == tok_lower) {
            return Some(exp);
        }
    }
    EN_CONTRACTIONS
        .iter()
        .find(|&&(c, _)| c == tok_lower)
        .map(|&(_, exp)| exp)
}

fn split_identifier_subtokens(raw_core: &str) -> Option<Vec<String>> {
    if !raw_core.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let has_underscore = raw_core.contains('_') && raw_core.split('_').filter(|p| !p.is_empty()).count() >= 2;
    let has_camel = raw_core
        .chars()
        .zip(raw_core.chars().skip(1))
        .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase());
    if !has_underscore && !has_camel {
        return None;
    }

    let mut out = Vec::new();
    for seg in raw_core.split('_').filter(|s| !s.is_empty()) {
        let mut buf = String::new();
        let mut prev_lower = false;
        for ch in seg.chars() {
            if prev_lower && ch.is_ascii_uppercase() && !buf.is_empty() {
                out.push(buf.to_lowercase());
                buf.clear();
            }
            buf.push(ch);
            prev_lower = ch.is_ascii_lowercase();
        }
        if !buf.is_empty() {
            out.push(buf.to_lowercase());
        }
    }
    (out.len() >= 2).then_some(out)
}

fn push_cue(cues: &mut Vec<TechnicalCue>, cue: TechnicalCue) {
    if !cues.contains(&cue) {
        cues.push(cue);
    }
}

fn detect_token_cue(tok_lower: &str, cues: &mut Vec<TechnicalCue>) {
    match tok_lower {
        "error" | "err" => push_cue(cues, TechnicalCue::Error),
        "failed" | "fail" | "failure" => push_cue(cues, TechnicalCue::Failed),
        "passed" | "pass" | "ok" => push_cue(cues, TechnicalCue::Passed),
        "warning" | "warn" => push_cue(cues, TechnicalCue::Warning),
        "panic" | "panicked" => push_cue(cues, TechnicalCue::Panic),
        "timeout" | "timedout" => push_cue(cues, TechnicalCue::Timeout),
        "added" => push_cue(cues, TechnicalCue::Added),
        "removed" | "deleted" => push_cue(cues, TechnicalCue::Removed),
        _ => {}
    }
}

/// Normalizes EN/PT contractions, extracts log/diff cues while preserving sentence boundaries
/// (`?`, `.`, `!`, `;`), and splits `camelCase` (plus optionally `snake_case`) identifiers.
pub fn normalize_discourse_text_with_options(
    raw: &str,
    lang: &LanguageTag,
    split_snake_identifiers: bool,
) -> DiscourseNormalized {
    let unified_quotes = raw.replace(['’', '‘'], "'");
    let mut out_lines = Vec::new();
    let mut contractions_expanded = 0usize;
    let mut split_identifiers = Vec::new();
    let mut technical_cues = Vec::new();

    for line in unified_quotes.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let body = if let Some(rest) = trimmed.strip_prefix("+ ") {
            if !trimmed.starts_with("+++") {
                push_cue(&mut technical_cues, TechnicalCue::Added);
                rest.trim()
            } else {
                trimmed
            }
        } else if let Some(rest) = trimmed.strip_prefix("- ") {
            if !trimmed.starts_with("---") {
                push_cue(&mut technical_cues, TechnicalCue::Removed);
                rest.trim()
            } else {
                trimmed
            }
        } else {
            trimmed
        };

        let mut tokens_out = Vec::new();
        for piece in body.split_whitespace() {
            let lead_end = piece
                .char_indices()
                .find(|&(_, c)| c.is_alphanumeric() || c == '\'' || c == '_')
                .map(|(idx, _)| idx)
                .unwrap_or(piece.len());
            let lead = &piece[..lead_end];
            let rem = &piece[lead_end..];
            let trail_start = rem
                .char_indices()
                .rev()
                .find(|&(_, c)| c.is_alphanumeric() || c == '\'' || c == '_')
                .map(|(idx, ch)| idx + ch.len_utf8())
                .unwrap_or(0);
            let core = &rem[..trail_start];
            let trail = &rem[trail_start..];
            if core.is_empty() {
                if !piece.is_empty() {
                    tokens_out.push(piece.to_string());
                }
                continue;
            }

            let core_lower = core.to_lowercase();
            detect_token_cue(&core_lower, &mut technical_cues);

            if let Some(expanded) = lookup_contraction(&core_lower, lang) {
                contractions_expanded += 1;
                tokens_out.push(format!("{lead}{expanded}{trail}"));
            } else if split_snake_identifiers || !core.contains('_') {
                if let Some(subtokens) = split_identifier_subtokens(core) {
                    split_identifiers.push(core.to_string());
                    for sub in &subtokens {
                        detect_token_cue(sub, &mut technical_cues);
                    }
                    let joined = subtokens.join(" ");
                    tokens_out.push(format!("{lead}{joined}{trail}"));
                } else {
                    tokens_out.push(piece.to_string());
                }
            } else {
                for seg in core.split('_').filter(|s| !s.is_empty()) {
                    detect_token_cue(&seg.to_lowercase(), &mut technical_cues);
                }
                tokens_out.push(piece.to_string());
            }
        }

        if !tokens_out.is_empty() {
            out_lines.push(tokens_out.join(" "));
        }
    }

    let mut normalized = out_lines.join(". ");
    for cue in &technical_cues {
        let word = cue.surface_word();
        let lower_norm = normalized.to_lowercase();
        if !lower_norm.split(|c: char| !c.is_alphanumeric()).any(|w| w == word) {
            if !normalized.is_empty() && !normalized.ends_with(['.', '!', '?', ';']) {
                normalized.push('.');
            }
            if !normalized.is_empty() {
                normalized.push(' ');
            }
            normalized.push_str(word);
        }
    }

    DiscourseNormalized {
        normalized,
        contractions_expanded,
        split_identifiers,
        technical_cues,
    }
}

/// Normalizes EN/PT contractions, splits `snake_case`/`camelCase` identifiers into readable
/// concepts, and extracts log/diff cues while preserving sentence boundaries (`?`, `.`, `!`, `;`).
pub fn normalize_discourse_text(raw: &str, lang: &LanguageTag) -> DiscourseNormalized {
    normalize_discourse_text_with_options(raw, lang, true)
}

/// Normalizes a single live engine utterance: expands contractions, splits `camelCase`, and
/// extracts log/diff cues while keeping `snake_case` compound tokens intact as single concepts.
pub fn normalize_utterance_for_engine(raw: &str, lang: &LanguageTag) -> DiscourseNormalized {
    normalize_discourse_text_with_options(raw, lang, false)
}

/// Splits multi-sentence / compound prose into ordered standalone clauses.
pub fn segment_clauses(text: &str) -> Vec<String> {
    let mut work = text.replace(['\r', '\n'], "\n");
    for conn in [
        ", because ",
        ", so ",
        ", but ",
        ", which ",
        ", while ",
        ", therefore ",
        ", and then ",
        ", porque ",
        ", mas ",
        ", pois ",
        ", portanto ",
    ] {
        work = work.replace(conn, "\n");
    }

    let mut clauses = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = work.chars().collect();
    for (idx, &ch) in chars.iter().enumerate() {
        let is_delim = ch == '\n' || ch == ';' || ch == '!' || ch == '?';
        let is_period_break = ch == '.'
            && chars
                .get(idx + 1)
                .map(|next| next.is_whitespace())
                .unwrap_or(true);
        if is_delim || is_period_break {
            if ch == '?' {
                buf.push('?');
            }
            let cleaned = buf.trim().to_string();
            if !cleaned.is_empty() {
                clauses.push(cleaned);
            }
            buf.clear();
        } else {
            buf.push(ch);
        }
    }
    let tail = buf.trim().to_string();
    if !tail.is_empty() {
        clauses.push(tail);
    }
    clauses
}

/// Rolling working-memory coreference state tracking salient referents across clauses.
#[derive(Debug, Clone, Default)]
pub struct DiscourseMemory {
    last_person: Option<(ConceptId, String)>,
    last_location: Option<(ConceptId, String)>,
    last_object: Option<(ConceptId, String)>,
    last_entity: Option<(ConceptId, String)>,
    last_entity_is_grounded_person: bool,
}

impl DiscourseMemory {
    pub fn clear(&mut self) {
        self.last_person = None;
        self.last_location = None;
        self.last_object = None;
        self.last_entity = None;
        self.last_entity_is_grounded_person = false;
    }

    /// Updates salient entity antecedents from the highest-weighted resolved concepts of a clause.
    pub fn observe_active(
        &mut self,
        memory: &AssociativeMemory,
        active: &[(ConceptId, f32)],
        lang: &LanguageTag,
    ) {
        self.observe_active_with_roles(memory, active, None, lang);
    }

    /// Updates salient entity antecedents from both resolved concepts and construction-grammar
    /// [`EpisodeRoles`] (`M39`), ensuring proper names whose static dictionary tag is non-person
    /// (e.g. `john -> toilet`, `mary -> Action`, or freshly induced names) still anchor `"he"`/`"she"`.
    pub fn observe_active_with_roles(
        &mut self,
        memory: &AssociativeMemory,
        active: &[(ConceptId, f32)],
        roles: Option<&EpisodeRoles>,
        lang: &LanguageTag,
    ) {
        let mut sorted = active.to_vec();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(raw_cid, w) in sorted.iter().take(6).rev() {
            if w < 0.45 {
                continue;
            }
            let cid = memory.canonical_id(raw_cid);
            let Some(node) = memory.concept(cid) else {
                continue;
            };
            if matches!(
                node.canonical_pos,
                PartOfSpeech::Determiner
                    | PartOfSpeech::Pronoun
                    | PartOfSpeech::Conjunction
                    | PartOfSpeech::Preposition
                    | PartOfSpeech::SpatialPreposition
                    | PartOfSpeech::Verb
                    | PartOfSpeech::MotionVerb
                    | PartOfSpeech::Adverb
            ) {
                continue;
            }
            let lbl = memory.label_for(cid, lang);
            if lbl.is_empty() || lbl.starts_with('#') {
                continue;
            }
            // Unify mid-story provisional sense fissions (`category=Unknown`, `provisional=true`)
            // back onto their canonical grounded entity category so anaphoric pronouns ("he"/"she")
            // never lose track of the latest person/location/object (`M37`).
            let (eff_cid, eff_cat, is_grounded_person) = if node.provisional
                && node.category == SemanticCategory::Unknown
                && !matches!(
                    node.canonical_pos,
                    PartOfSpeech::Verb | PartOfSpeech::MotionVerb
                ) {
                let mut anchor: Option<(ConceptId, SemanticCategory, bool, f32)> = None;
                let en = LanguageTag::en();
                let langs: [&LanguageTag; 2] = [lang, &en];
                for scan_lang in langs {
                    for (cand_raw, conf) in memory.resolve_lexeme(scan_lang, &lbl) {
                        let cand = memory.canonical_id(cand_raw);
                        if cand == cid || memory.is_quarantined(cand) {
                            continue;
                        }
                        if let Some(cn) = memory.concept(cand) {
                            if cn.provisional || cn.canonical_pos == PartOfSpeech::Pronoun {
                                continue;
                            }
                            if matches!(
                                cn.category,
                                SemanticCategory::LivingBeing
                                    | SemanticCategory::Location
                                    | SemanticCategory::PhysicalObject
                            ) && anchor.is_none_or(|(_, _, _, bc)| conf > bc)
                            {
                                let gp = cn.category == SemanticCategory::LivingBeing
                                    && !cn.definition.as_deref().is_some_and(|d| {
                                        d.starts_with("Induced ") || d.starts_with("Provisional ")
                                    });
                                anchor = Some((cand, cn.category, gp, conf));
                            }
                        }
                    }
                    if anchor.is_some() || lang.as_str() == "en" {
                        break;
                    }
                }
                if let Some((a_cid, a_cat, gp, _)) = anchor {
                    (a_cid, a_cat, gp)
                } else {
                    (cid, node.category, false)
                }
            } else {
                let gp = node.category == SemanticCategory::LivingBeing
                    && !node.provisional
                    && !node.definition.as_deref().is_some_and(|d| {
                        d.starts_with("Induced ") || d.starts_with("Provisional ")
                    });
                (cid, node.category, gp)
            };
            let entry = (eff_cid, lbl);
            match eff_cat {
                SemanticCategory::LivingBeing => {
                    self.last_person = Some(entry.clone());
                    self.last_entity = Some(entry);
                    self.last_entity_is_grounded_person = is_grounded_person;
                }
                SemanticCategory::Location => {
                    self.last_location = Some(entry.clone());
                    self.last_entity = Some(entry);
                    self.last_entity_is_grounded_person = false;
                }
                SemanticCategory::PhysicalObject => {
                    self.last_object = Some(entry.clone());
                    self.last_entity = Some(entry);
                    self.last_entity_is_grounded_person = false;
                }
                SemanticCategory::Action | SemanticCategory::Property => {}
                _ => {
                    self.last_entity = Some(entry);
                    self.last_entity_is_grounded_person = false;
                }
            }
        }
        if let Some(r) = roles {
            if let Some(loc_cid) = r.location {
                let c = memory.canonical_id(loc_cid);
                let lbl = r
                    .location_surface
                    .clone()
                    .unwrap_or_else(|| memory.label_for(c, lang));
                if !lbl.is_empty() && !lbl.starts_with('#') {
                    self.last_location = Some((c, lbl));
                }
            }
            if let Some(obj_cid) = r.object {
                let c = memory.canonical_id(obj_cid);
                let lbl = r
                    .object_surface
                    .clone()
                    .unwrap_or_else(|| memory.label_for(c, lang));
                if !lbl.is_empty() && !lbl.starts_with('#') {
                    self.last_object = Some((c, lbl));
                }
            }
            if let Some(agent_cid) = r.agent {
                let c = memory.canonical_id(agent_cid);
                let lbl = r
                    .agent_surface
                    .clone()
                    .unwrap_or_else(|| memory.label_for(c, lang));
                if !lbl.is_empty() && !lbl.starts_with('#') {
                    let entry = (c, lbl);
                    self.last_person = Some(entry.clone());
                    self.last_entity = Some(entry);
                    self.last_entity_is_grounded_person = true;
                }
            }
        }
    }

    fn referent_for_pronoun(&self, tok_lower: &str, lang: &LanguageTag) -> Option<&(ConceptId, String)> {
        let is_pt = lang.as_str() == "pt";
        match tok_lower {
            "he" | "him" => self.last_person.as_ref().or(self.last_entity.as_ref()),
            "she" | "her" => self.last_person.as_ref().or(self.last_entity.as_ref()),
            "it" | "its" => {
                if self.last_entity.is_some() && !self.last_entity_is_grounded_person {
                    self.last_entity.as_ref()
                } else {
                    self.last_object
                        .as_ref()
                        .or(self.last_location.as_ref())
                        .or(self.last_entity.as_ref())
                }
            }
            "they" | "them" => self.last_entity.as_ref(),
            "ele" if is_pt || self.last_entity.is_some() => self
                .last_entity
                .as_ref()
                .or(self.last_person.as_ref())
                .or(self.last_object.as_ref()),
            "ela" if is_pt || self.last_entity.is_some() => self
                .last_entity
                .as_ref()
                .or(self.last_person.as_ref())
                .or(self.last_object.as_ref()),
            "isso" | "isto" => {
                if self.last_entity.is_some() && !self.last_entity_is_grounded_person {
                    self.last_entity.as_ref()
                } else {
                    self.last_object
                        .as_ref()
                        .or(self.last_location.as_ref())
                        .or(self.last_entity.as_ref())
                }
            }
            _ => None,
        }
    }

    /// Rewrites anaphoric pronouns inside `clause` using tracked antecedents and returns
    /// `(rewritten_clause, [(antecedent_id, pronoun_surface, antecedent_label)])`.
    pub fn resolve_pronouns_in_clause(
        &self,
        clause: &str,
        lang: &LanguageTag,
    ) -> (String, Vec<(ConceptId, String, String)>) {
        let mut resolved = Vec::new();
        let mut out_tokens = Vec::new();
        let pieces: Vec<&str> = clause.split_whitespace().collect();

        for (idx, &piece) in pieces.iter().enumerate() {
            let trimmed = piece.trim_end_matches(['?', '!', '.', ',', ';']);
            let trail = &piece[trimmed.len()..];
            let lower = normalize_token(trimmed);
            let is_question_copula = lower == "it"
                && idx > 0
                && pieces
                    .get(idx - 1)
                    .map(|p| normalize_token(p) == "is")
                    .unwrap_or(false)
                && idx <= 2;
            let next1 = pieces.get(idx + 1).map(|p| normalize_token(p));
            let next2 = pieces.get(idx + 2).map(|p| normalize_token(p));
            let is_dummy_intro_copula = (lower == "it"
                && matches!(next1.as_deref(), Some("is" | "was"))
                && matches!(next2.as_deref(), Some("a" | "an")))
                || (matches!(lower.as_str(), "isso" | "isto")
                    && matches!(next1.as_deref(), Some("é" | "e" | "era"))
                    && matches!(next2.as_deref(), Some("um" | "uma")));

            if !is_question_copula && !is_dummy_intro_copula {
                if let Some((cid, label)) = self.referent_for_pronoun(&lower, lang) {
                    if !label.is_empty() && *label != lower {
                        resolved.push((*cid, lower, label.clone()));
                        out_tokens.push(format!("{label}{trail}"));
                        continue;
                    }
                }
            }
            out_tokens.push(piece.to_string());
        }

        (out_tokens.join(" "), resolved)
    }
}

const TYPED_RELATION_PATTERNS: &[(&[&str], SemanticRelationKind)] = &[
    (&["is located in", "fica em", "está em", "esta em", "is in", "lives in"], SemanticRelationKind::LocatedIn),
    (&["is part of", "belongs to", "faz parte de"], SemanticRelationKind::PartOf),
    (&["is used for", "serves for", "serve para", "é usado para", "e usado para"], SemanticRelationKind::UsedFor),
    (&["depends on", "depende de", "requires", "needs", "precisa de"], SemanticRelationKind::DependsOn),
    (&["causes", "triggers", "leads to", "produces", "causa", "provoca", "gera"], SemanticRelationKind::Causes),
    (&["has", "contains", "features", "tem", "possui"], SemanticRelationKind::HasProperty),
];

fn strip_leading_det(tokens: &[String]) -> &[String] {
    if let Some(first) = tokens.first() {
        if matches!(
            first.as_str(),
            "the" | "a" | "an" | "o" | "os" | "as" | "um" | "uma"
        ) {
            return &tokens[1..];
        }
    }
    tokens
}

fn is_question_or_stop(tokens: &[String], raw: &str) -> bool {
    if raw.trim_end().ends_with('?') {
        return true;
    }
    tokens.first().is_some_and(|t| {
        matches!(
            t.as_str(),
            "what" | "why" | "where" | "who" | "when" | "how" | "quais" | "qual" | "onde" | "porque" | "por"
        )
    })
}

fn resolve_or_induce_term(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    phrase_tokens: &[String],
    default_pos_cat: (PartOfSpeech, SemanticCategory),
    context_hint: &[f32],
    epoch: u64,
) -> Result<Option<(ConceptId, String)>, MemoryError> {
    let trimmed = strip_leading_det(phrase_tokens);
    let Some(head_tok) = trimmed.last() else {
        return Ok(None);
    };
    if head_tok.chars().count() < 2
        || matches!(
            head_tok.as_str(),
            "it" | "he" | "she" | "they" | "ele" | "ela" | "isso" | "what" | "which" | "who"
        )
    {
        return Ok(None);
    }

    let compound = if trimmed.len() >= 2 {
        Some(trimmed.join("_"))
    } else {
        None
    };

    if let Some(ref comp) = compound {
        if let Some(&(cid, _)) = memory.resolve_lexeme(lang, comp).first() {
            return Ok(Some((memory.canonical_id(cid), comp.replace('_', " "))));
        }
    }
    let hinted = memory.resolve_lexeme_with_hint(lang, head_tok, Some(default_pos_cat.0));
    if let Some(&(cid, _)) = hinted.first() {
        return Ok(Some((memory.canonical_id(cid), head_tok.clone())));
    }
    let plain = memory.resolve_lexeme(lang, head_tok);
    if let Some(&(cid, _)) = plain.first() {
        return Ok(Some((memory.canonical_id(cid), head_tok.clone())));
    }
    if lang.as_str() != "en" {
        if let Some(&(cid, _)) = memory.resolve_lexeme(&LanguageTag::en(), head_tok).first() {
            return Ok(Some((memory.canonical_id(cid), head_tok.clone())));
        }
    }

    let surface = compound.unwrap_or_else(|| head_tok.clone());
    let cid = memory.induce_anchor_noun(&surface, lang.clone(), context_hint, epoch)?;
    Ok(Some((cid, surface.replace('_', " "))))
}

fn contains_negation_cue(tokens: &[String]) -> bool {
    tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "not" | "never" | "no" | "não" | "nao" | "nunca" | "nem"
        )
    })
}

fn resolve_existing_term_no_induce(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    phrase_tokens: &[String],
) -> Option<(ConceptId, String)> {
    let trimmed = strip_leading_det(phrase_tokens);
    let head_tok = trimmed.last()?;
    if head_tok.chars().count() < 2
        || matches!(
            head_tok.as_str(),
            "it" | "he" | "she" | "they" | "ele" | "ela" | "isso" | "what" | "which" | "who"
        )
    {
        return None;
    }

    if trimmed.len() >= 2 {
        let comp = trimmed.join("_");
        if let Some(&(cid, _)) = memory.resolve_lexeme(lang, &comp).first() {
            return Some((memory.canonical_id(cid), comp.replace('_', " ")));
        }
    }
    if let Some(&(cid, _)) = memory
        .resolve_lexeme_with_hint(lang, head_tok, Some(PartOfSpeech::Noun))
        .first()
    {
        return Some((memory.canonical_id(cid), head_tok.clone()));
    }
    if let Some(&(cid, _)) = memory.resolve_lexeme(lang, head_tok).first() {
        return Some((memory.canonical_id(cid), head_tok.clone()));
    }
    if lang.as_str() != "en" {
        if let Some(&(cid, _)) = memory.resolve_lexeme(&LanguageTag::en(), head_tok).first() {
            return Some((memory.canonical_id(cid), head_tok.clone()));
        }
    }
    None
}

const NEGATED_RELATION_PATTERNS: &[(&[&str], SemanticRelationKind)] = &[
    (
        &[
            "is not located in",
            "are not located in",
            "is not in",
            "are not in",
            "não está em",
            "nao esta em",
            "não fica em",
            "nao fica em",
        ],
        SemanticRelationKind::LocatedIn,
    ),
    (
        &[
            "is not part of",
            "are not part of",
            "does not belong to",
            "do not belong to",
            "não faz parte de",
            "nao faz parte de",
            "não pertence a",
            "nao pertence a",
        ],
        SemanticRelationKind::PartOf,
    ),
    (
        &[
            "is not used for",
            "are not used for",
            "não serve para",
            "nao serve para",
            "não é usado para",
            "nao e usado para",
        ],
        SemanticRelationKind::UsedFor,
    ),
    (
        &[
            "does not depend on",
            "do not depend on",
            "does not require",
            "do not require",
            "não depende de",
            "nao depende de",
            "não precisa de",
            "nao precisa de",
        ],
        SemanticRelationKind::DependsOn,
    ),
    (
        &[
            "does not cause",
            "do not cause",
            "does not trigger",
            "não causa",
            "nao causa",
            "não provoca",
            "nao provoca",
        ],
        SemanticRelationKind::Causes,
    ),
    (
        &[
            "does not have a",
            "does not have an",
            "does not have",
            "do not have a",
            "do not have an",
            "do not have",
            "has no",
            "have no",
            "não tem um",
            "não tem uma",
            "não tem",
            "nao tem um",
            "nao tem uma",
            "nao tem",
            "não possui",
            "nao possui",
        ],
        SemanticRelationKind::HasProperty,
    ),
    (
        &[
            "is not a",
            "is not an",
            "is not",
            "are not a",
            "are not an",
            "are not",
            "não é um",
            "não é uma",
            "não é",
            "nao e um",
            "nao e uma",
            "nao e",
        ],
        SemanticRelationKind::Hypernym,
    ),
];

/// Result of contradicting an existing typed relation from a natural-language EN/PT correction.
#[derive(Debug, Clone)]
pub struct TypedRelationContradiction {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub summary: String,
}

/// Parses natural-language EN/PT negations (`"dog is not a case"`, `"a dog does not have a case"`,
/// `"um gato não é um tutor"`) and demotes/removes any matching stored relation without inducing
/// new anchor concepts or falling through to positive relation learning.
pub fn try_contradict_typed_relation(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    epoch: u64,
) -> Option<TypedRelationContradiction> {
    let tokens = tokenize_words(clause_text);
    if tokens.len() < 4 || tokens.len() > 14 || is_question_or_stop(&tokens, clause_text) {
        return None;
    }

    let mut matched: Option<(usize, usize, SemanticRelationKind)> = None;
    'outer: for &(patterns, rel_kind) in NEGATED_RELATION_PATTERNS {
        for &pat in patterns {
            let pat_words: Vec<&str> = pat.split_whitespace().collect();
            let plen = pat_words.len();
            if plen == 0 || tokens.len() < plen + 2 {
                continue;
            }
            for start in 1..=(tokens.len() - plen - 1) {
                let slice_match = pat_words
                    .iter()
                    .enumerate()
                    .all(|(k, &pw)| tokens[start + k] == pw);
                if slice_match {
                    matched = Some((start, start + plen, rel_kind));
                    break 'outer;
                }
            }
        }
    }

    let (rel_start, rel_end, rel_kind) = matched?;
    let subj_slice = strip_leading_det(&tokens[..rel_start]);
    let obj_slice = strip_leading_det(&tokens[rel_end..]);
    if subj_slice.is_empty() || obj_slice.is_empty() || subj_slice.len() > 4 || obj_slice.len() > 4 {
        return None;
    }

    let (subj_id, subj_surface) = resolve_existing_term_no_induce(memory, lang, subj_slice)?;
    let (tgt_id, tgt_surface) = resolve_existing_term_no_induce(memory, lang, obj_slice)?;
    if subj_id == tgt_id {
        return None;
    }

    if !memory.contradict_relation(subj_id, Some(rel_kind), tgt_id, epoch) {
        return None;
    }

    let is_pt = lang.as_str() == "pt";
    let rel_phrase = if is_pt {
        rel_kind.label_pt()
    } else {
        rel_kind.label_en()
    };
    let summary = if is_pt {
        format!("memória atualizada: removida relação '{subj_surface} {rel_phrase} {tgt_surface}'.")
    } else {
        format!("updated memory: removed '{subj_surface} {rel_phrase} {tgt_surface}'.")
    };
    Some(TypedRelationContradiction {
        active_concepts: vec![(subj_id, 1.0), (tgt_id, 0.85)],
        summary,
    })
}

/// Result of inducing a structured typed relation from a single normalized clause.
#[derive(Debug, Clone)]
pub struct TypedRelationInduction {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub actions: Vec<CognitiveAction>,
}

/// Attempts table-driven EN/PT typed relation induction (`HasProperty`, `PartOf`, `LocatedIn`,
/// `Causes`, `UsedFor`, `DependsOn`) from `clause_text` with explicit provenance `source`.
pub fn try_induce_typed_relations_with_source(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    context_hint: &[f32],
    epoch: u64,
    source: RelationSource,
) -> Result<Option<TypedRelationInduction>, MemoryError> {
    let tokens = tokenize_words(clause_text);
    if tokens.len() < 3
        || tokens.len() > 14
        || is_question_or_stop(&tokens, clause_text)
        || contains_negation_cue(&tokens)
    {
        return Ok(None);
    }

    let mut matched: Option<(usize, usize, SemanticRelationKind)> = None;
    'outer: for &(patterns, rel_kind) in TYPED_RELATION_PATTERNS {
        for &pat in patterns {
            let pat_words: Vec<&str> = pat.split_whitespace().collect();
            let plen = pat_words.len();
            if plen == 0 || tokens.len() < plen + 2 {
                continue;
            }
            for start in 1..=(tokens.len() - plen - 1) {
                let slice_match = pat_words
                    .iter()
                    .enumerate()
                    .all(|(k, &pw)| tokens[start + k] == pw);
                if slice_match {
                    matched = Some((start, start + plen, rel_kind));
                    break 'outer;
                }
            }
        }
    }

    let Some((rel_start, rel_end, rel_kind)) = matched else {
        return Ok(None);
    };
    let subj_slice = strip_leading_det(&tokens[..rel_start]);
    let obj_slice = strip_leading_det(&tokens[rel_end..]);
    if subj_slice.is_empty() || obj_slice.is_empty() || subj_slice.len() > 4 || obj_slice.len() > 4 {
        return Ok(None);
    }

    let Some((subj_id, subj_surface)) = resolve_or_induce_term(
        memory,
        lang,
        subj_slice,
        (PartOfSpeech::Noun, SemanticCategory::PhysicalObject),
        context_hint,
        epoch,
    )?
    else {
        return Ok(None);
    };
    if source == RelationSource::Corpus {
        if let Some(head_tok) = obj_slice.last() {
            if memory.is_generic_corpus_surface(subj_id, rel_kind, head_tok) {
                return Ok(None);
            }
        }
    }
    let Some((tgt_id, tgt_surface)) = resolve_or_induce_term(
        memory,
        lang,
        obj_slice,
        (PartOfSpeech::Noun, SemanticCategory::Abstract),
        context_hint,
        epoch,
    )?
    else {
        return Ok(None);
    };
    if subj_id == tgt_id {
        return Ok(None);
    }

    let status =
        memory.learn_relation_with_source_status(subj_id, rel_kind, tgt_id, 0.35, epoch, source);
    let mut actions = Vec::new();
    match status {
        RelationLearnStatus::Rejected => return Ok(None),
        RelationLearnStatus::Staged => {}
        RelationLearnStatus::Confirmed {
            revised_provisional,
        } => {
            actions.push(CognitiveAction::LearnRelation {
                subject: subj_id,
                subject_surface: subj_surface,
                relation: rel_kind,
                target: tgt_id,
                target_surface: tgt_surface,
                revised_provisional,
            });
        }
    }
    Ok(Some(TypedRelationInduction {
        active_concepts: vec![(subj_id, 1.0), (tgt_id, 0.92)],
        actions,
    }))
}

/// Attempts table-driven EN/PT typed relation induction (`HasProperty`, `PartOf`, `LocatedIn`,
/// `Causes`, `UsedFor`, `DependsOn`) from `clause_text` using direct interactive provenance.
pub fn try_induce_typed_relations(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    context_hint: &[f32],
    epoch: u64,
) -> Result<Option<TypedRelationInduction>, MemoryError> {
    try_induce_typed_relations_with_source(
        memory,
        lang,
        clause_text,
        context_hint,
        epoch,
        RelationSource::HumanDirect,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn contractions_tech_identifiers_and_diff_cues_normalize_cleanly() {
        let en = LanguageTag::en();
        let norm = normalize_discourse_text(
            "+ added worker_pool retryBackoff\n[ERROR] cacheMiss caused timeout; What's wrong?",
            &en,
        );
        assert!(norm.contractions_expanded >= 1);
        assert!(norm.technical_cues.contains(&TechnicalCue::Added));
        assert!(norm.technical_cues.contains(&TechnicalCue::Error));
        assert!(norm.technical_cues.contains(&TechnicalCue::Timeout));
        assert!(norm.split_identifiers.iter().any(|s| s == "worker_pool"));
        assert!(norm.split_identifiers.iter().any(|s| s == "retryBackoff"));
        assert!(norm.normalized.to_lowercase().contains("what is"));
        assert!(norm.normalized.to_lowercase().contains("worker pool"));
        assert!(norm.normalized.to_lowercase().contains("retry backoff"));
        assert!(norm.normalized.ends_with('?') || norm.normalized.contains('?'));
    }

    #[test]
    fn en_and_pt_paragraph_coreference_resolves_pronouns_to_antecedents() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let rover = mem.induce_anchor_noun("rover", en.clone(), &[], 1).unwrap();
        let mars = mem.induce_anchor_noun("mars", en.clone(), &[], 1).unwrap();
        let mut dm = DiscourseMemory::default();

        let clauses = segment_clauses("The rover reached mars. It has a battery; it depends on sun.");
        assert_eq!(clauses.len(), 3);
        dm.observe_active(&mem, &[(mars, 0.7), (rover, 0.95)], &en);

        let (rewritten_it, binds) = dm.resolve_pronouns_in_clause(&clauses[1], &en);
        assert!(rewritten_it.to_lowercase().starts_with("rover has"));
        assert_eq!(binds.first().map(|b| b.0), Some(rover));

        // PT paragraph check with `ele` -> `sensor`
        let sensor = mem.induce_anchor_noun("sensor", pt.clone(), &[], 2).unwrap();
        let mut dm_pt = DiscourseMemory::default();
        dm_pt.observe_active(&mem, &[(sensor, 0.9)], &pt);
        let (rewritten_pt, binds_pt) = dm_pt.resolve_pronouns_in_clause("Ele causa alerta.", &pt);
        assert!(rewritten_pt.to_lowercase().starts_with("sensor causa"));
        assert_eq!(binds_pt.first().map(|b| b.0), Some(sensor));

        // Induced LivingBeing subject still binds `it` over a secondary PhysicalObject,
        // whereas a grounded LivingBeing (`traveler`) binds `he` while `it` keeps the object.
        let probe = mem
            .induce_concept(
                "probe",
                en.clone(),
                PartOfSpeech::Noun,
                SemanticCategory::LivingBeing,
                &[],
                &[],
                3,
            )
            .unwrap();
        let compass = mem
            .induce_concept(
                "compass",
                en.clone(),
                PartOfSpeech::Noun,
                SemanticCategory::PhysicalObject,
                &[],
                &[],
                3,
            )
            .unwrap();
        let traveler = mem
            .resolve_lexeme(&en, "traveler")
            .first()
            .map(|&(c, _)| c)
            .expect("seeded traveler");

        let mut dm_ind = DiscourseMemory::default();
        dm_ind.observe_active(&mem, &[(probe, 0.95), (compass, 0.80)], &en);
        let (rew_ind, _) = dm_ind.resolve_pronouns_in_clause("It has battery.", &en);
        assert!(rew_ind.to_lowercase().starts_with("probe has"), "got: {rew_ind}");

        let mut dm_per = DiscourseMemory::default();
        dm_per.observe_active(&mem, &[(traveler, 0.95), (compass, 0.80)], &en);
        let (rew_he, _) = dm_per.resolve_pronouns_in_clause("He holds shield.", &en);
        let (rew_obj, _) = dm_per.resolve_pronouns_in_clause("It glows.", &en);
        assert!(rew_he.to_lowercase().starts_with("traveler holds"), "got: {rew_he}");
        assert!(rew_obj.to_lowercase().starts_with("compass glows"), "got: {rew_obj}");
    }

    #[test]
    fn table_driven_typed_relation_induction_covers_all_new_kinds() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let cases = [
            ("the rover has solar", &en, SemanticRelationKind::HasProperty),
            ("solar is part of rover", &en, SemanticRelationKind::PartOf),
            ("rover is located in mars", &en, SemanticRelationKind::LocatedIn),
            ("storm causes outage", &en, SemanticRelationKind::Causes),
            ("battery is used for backup", &en, SemanticRelationKind::UsedFor),
            ("backup depends on battery", &en, SemanticRelationKind::DependsOn),
            ("bateria fica em servidor", &pt, SemanticRelationKind::LocatedIn),
            ("falha causa alerta", &pt, SemanticRelationKind::Causes),
        ];

        for (idx, (clause, lang, expected_rel)) in cases.iter().enumerate() {
            let res = try_induce_typed_relations(&mut mem, lang, clause, &[], (idx + 1) as u64)
                .expect("relation induction ok")
                .expect("expected pattern match");
            assert!(
                res.actions.iter().any(|a| matches!(
                    a,
                    CognitiveAction::LearnRelation { relation, .. } if *relation == *expected_rel
                )),
                "clause '{clause}' should induce {expected_rel:?}"
            );
        }
    }

    #[test]
    fn en_and_pt_negation_contradicts_wrong_relations_and_blocks_positive_learning() {
        let mut mem = seed_english_lexicon(16);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let dog = mem.induce_anchor_noun("dog", en.clone(), &[], 1).unwrap();
        let case_c = mem.induce_anchor_noun("case", en.clone(), &[], 1).unwrap();
        let tutor = mem.induce_anchor_noun("tutor", en.clone(), &[], 1).unwrap();
        let gato = mem.induce_anchor_noun("gato", pt.clone(), &[], 1).unwrap();
        let dog_canon = dog;

        mem.learn_definitional_relation(dog_canon, SemanticRelationKind::Hypernym, tutor, 0.4, 2);
        mem.learn_definitional_relation(dog_canon, SemanticRelationKind::HasProperty, case_c, 0.4, 2);
        mem.learn_definitional_relation(gato, SemanticRelationKind::Hypernym, tutor, 0.4, 2);

        let c1 = try_contradict_typed_relation(&mut mem, &en, "a dog is not a tutor", 3)
            .expect("should contradict EN hypernym");
        assert!(c1.summary.contains("removed"));
        assert!(mem
            .typed_relations_for(dog_canon)
            .iter()
            .all(|&(rel, tgt, _)| !(rel == SemanticRelationKind::Hypernym && tgt == tutor)));

        let c2 = try_contradict_typed_relation(&mut mem, &en, "a dog does not have a case", 4)
            .expect("should contradict EN HasProperty");
        assert!(c2.summary.contains("removed"));
        assert!(mem.typed_relations_for(dog_canon).is_empty());

        let c3 = try_contradict_typed_relation(&mut mem, &pt, "um gato não é um tutor", 5)
            .expect("should contradict PT hypernym");
        assert!(c3.summary.contains("removida"));
        assert!(mem.typed_relations_for(gato).is_empty());

        assert!(
            try_induce_typed_relations(&mut mem, &en, "a dog does not have fur", &[], 6)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn discourse_coreference_survives_mid_story_provisional_sense_fission() {
        use noema_core::deterministic_unit_vec;
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let mary = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("babi mary".to_string()),
                deterministic_unit_vec(901, 32),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("mary", en.clone(), mary, 0.95);
        let john = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("babi john".to_string()),
                deterministic_unit_vec(902, 32),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);

        let john_fiss = mem
            .induce_polysemous_sense(
                "john",
                en.clone(),
                PartOfSpeech::Unknown,
                SemanticCategory::Unknown,
                &deterministic_unit_vec(903, 32),
                &[],
                5,
            )
            .unwrap();

        let mut dm = DiscourseMemory::default();
        dm.observe_active(&mem, &[(mary, 0.95)], &en);
        dm.observe_active(&mem, &[(john_fiss, 0.85)], &en);
        let (rewritten, binds) = dm.resolve_pronouns_in_clause("After that he went to garden.", &en);
        assert!(
            rewritten.to_lowercase().contains("john"),
            "expected 'he' to resolve to 'john' across sense fission, got: {rewritten}"
        );
        assert!(binds.iter().any(|(c, _, _)| *c == john));
    }

    #[test]
    fn discourse_coreference_tracks_role_agent_even_when_static_category_is_non_person() {
        use noema_core::{EpisodeActionRole, deterministic_unit_vec};
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let mary_act = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("Induced Action concept for 'mary'".to_string()),
                deterministic_unit_vec(911, 32),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("mary", en.clone(), mary_act, 0.94);

        let mut dm = DiscourseMemory::default();
        let roles = EpisodeRoles {
            agent: Some(mary_act),
            agent_surface: Some("mary".to_string()),
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        };
        dm.observe_active_with_roles(&mem, &[(mary_act, 0.95)], Some(&roles), &en);
        let (rewritten, binds) = dm.resolve_pronouns_in_clause("Afterwards she went to the cinema.", &en);
        assert!(
            rewritten.to_lowercase().contains("mary"),
            "expected 'she' to resolve to 'mary' via EpisodeRoles::agent, got: {rewritten}"
        );
        assert!(binds.iter().any(|(c, _, _)| *c == mary_act));
    }
}
