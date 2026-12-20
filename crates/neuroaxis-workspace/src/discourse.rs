//! Milestone 18 Continuous Discourse Reader: contraction normalization, lightweight
//! technical/diff hygiene, clause segmentation, rolling working-memory coreference,
//! and table-driven EN/PT typed relation induction without an LLM or separate code brain.

use std::collections::VecDeque;

use neuroaxis_core::{
    CognitiveAction, ConceptId, EpisodeRoles, LanguageTag, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, normalize_token, singularize_en_lemma, tokenize_words,
};
use neuroaxis_memory::{AssociativeMemory, MemoryError, RelationLearnStatus, RelationSource};

use crate::grammar_rules::{
    GrammarRuleStore, PronounReferentClass, default_grammar_rule_store,
};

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

fn lookup_contraction<'a>(
    tok_lower: &str,
    lang: &LanguageTag,
    grammar: &'a GrammarRuleStore,
) -> Option<&'a str> {
    grammar.lookup_contraction(lang, tok_lower)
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

/// Normalizes contractions via declarative [`GrammarRuleStore`], extracts log/diff cues while
/// preserving sentence boundaries (`?`, `.`, `!`, `;`), and splits `camelCase` (plus optionally `snake_case`).
pub fn normalize_discourse_text_with_grammar(
    raw: &str,
    lang: &LanguageTag,
    split_snake_identifiers: bool,
    grammar: &GrammarRuleStore,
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

            if let Some(expanded) = lookup_contraction(&core_lower, lang, grammar) {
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

/// Normalizes EN/PT contractions using the default declarative [`GrammarRuleStore`].
pub fn normalize_discourse_text_with_options(
    raw: &str,
    lang: &LanguageTag,
    split_snake_identifiers: bool,
) -> DiscourseNormalized {
    normalize_discourse_text_with_grammar(
        raw,
        lang,
        split_snake_identifiers,
        default_grammar_rule_store(),
    )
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

/// Splits multi-sentence / compound prose into ordered standalone clauses using declarative
/// [`GrammarRuleStore`] clause-connective rules (`M65`, zero hardcoded surface tables).
pub fn segment_clauses_with_grammar(
    text: &str,
    lang: &LanguageTag,
    grammar: &GrammarRuleStore,
) -> Vec<String> {
    let mut work = text.replace(['\r', '\n'], "\n");
    for conn in grammar.clause_connectives(lang) {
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

/// Splits multi-sentence / compound prose into ordered standalone clauses using the default
/// declarative [`GrammarRuleStore`].
pub fn segment_clauses(text: &str) -> Vec<String> {
    segment_clauses_with_grammar(text, &LanguageTag::en(), default_grammar_rule_store())
}

/// Number of conversational turns kept in [`DiscourseMemory`]'s dialogue ring (`M97`).
pub const DIALOGUE_HISTORY_TURNS: usize = 6;

/// Who produced a [`DialogueTurn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogueSpeaker {
    User,
    System,
}

/// Coarse dialogue act of a turn (`M97`; the neural tagger in `M98` refines it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogueAct {
    Query,
    Assert,
    LexicalCorrect,
    FactualCorrect,
    Clarify,
}

/// Referent of a 1st/2nd-person deictic token (`M97`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeicticReferent {
    /// The current dialogue speaker (ToM speaker concept from `M79` when identified).
    Speaker(Option<ConceptId>),
    /// The system itself (`SelfModel`).
    SelfModel,
}

/// A relational claim made during a turn, the target of later factual corrections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DialogueClaim {
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
}

/// One conversational turn in the [`DiscourseMemory`] dialogue ring (`M97`).
#[derive(Debug, Clone, PartialEq)]
pub struct DialogueTurn {
    pub speaker: DialogueSpeaker,
    /// ToM speaker concept (`EpistemicWorldState`) for user turns, when identified.
    pub speaker_id: Option<ConceptId>,
    pub raw_text: String,
    pub parsed_act: DialogueAct,
    pub active_concepts: Vec<ConceptId>,
    pub primed_surfaces: Vec<(ConceptId, String)>,
    pub deixis: Vec<(String, DeicticReferent)>,
    /// Relational claim made in this turn, if any.
    pub claim: Option<DialogueClaim>,
}

/// Rolling working-memory coreference state tracking salient referents across clauses, plus a
/// bounded multi-turn dialogue ring (`M97`).
#[derive(Debug, Clone, Default)]
pub struct DiscourseMemory {
    last_person: Option<(ConceptId, String)>,
    last_location: Option<(ConceptId, String)>,
    last_object: Option<(ConceptId, String)>,
    last_entity: Option<(ConceptId, String)>,
    last_entity_is_grounded_person: bool,
    last_plural_agents: Vec<(ConceptId, String)>,
    turns: VecDeque<DialogueTurn>,
    active_speaker: Option<ConceptId>,
}

impl DiscourseMemory {
    pub fn clear(&mut self) {
        self.last_person = None;
        self.last_location = None;
        self.last_object = None;
        self.last_entity = None;
        self.last_entity_is_grounded_person = false;
        self.last_plural_agents.clear();
        self.turns.clear();
    }

    /// Appends a turn, evicting the oldest beyond [`DIALOGUE_HISTORY_TURNS`].
    pub fn push_turn(&mut self, turn: DialogueTurn) {
        if self.turns.len() >= DIALOGUE_HISTORY_TURNS {
            self.turns.pop_front();
        }
        self.turns.push_back(turn);
    }

    /// Dialogue turns, oldest first.
    pub fn dialogue_turns(&self) -> impl Iterator<Item = &DialogueTurn> {
        self.turns.iter()
    }

    /// Most recent relational claim in the dialogue ring (either party).
    pub fn last_claim(&self) -> Option<DialogueClaim> {
        self.turns.iter().rev().find_map(|t| t.claim)
    }

    /// Binds the current dialogue speaker to a ToM speaker concept (`M79`), or `None` for an
    /// unidentified text user.
    pub fn set_active_speaker(&mut self, speaker: Option<ConceptId>) {
        self.active_speaker = speaker;
    }

    pub fn active_speaker(&self) -> Option<ConceptId> {
        self.active_speaker
    }

    /// Resolves a deictic pronoun class to its dialogue referent.
    pub fn deictic_referent(&self, class: PronounReferentClass) -> Option<DeicticReferent> {
        match class {
            PronounReferentClass::Speaker => Some(DeicticReferent::Speaker(self.active_speaker)),
            PronounReferentClass::Addressee => Some(DeicticReferent::SelfModel),
            _ => None,
        }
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
    /// (e.g. `john -> toilet`, `mary -> Action`, or freshly induced names) still anchor `"he"`/`"she"`,
    /// while non-person moving agents (`"The thermal_probe walked toward core_bay"`) still allow `"it"`.
    pub fn observe_active_with_roles(
        &mut self,
        memory: &AssociativeMemory,
        active: &[(ConceptId, f32)],
        roles: Option<&EpisodeRoles>,
        lang: &LanguageTag,
    ) {
        let is_grounded_person_cid = |cid: ConceptId| -> bool {
            memory.concept(cid).is_some_and(|node| {
                node.category == SemanticCategory::LivingBeing
                    && !node.provisional
                    && !node.definition.as_deref().is_some_and(|d| {
                        d.starts_with("Induced ") || d.starts_with("Provisional ")
                    })
            })
        };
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
                                let gp = is_grounded_person_cid(cand);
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
                (cid, node.category, is_grounded_person_cid(cid))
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
                    if !r.extra_agents.is_empty() {
                        let mut group: Vec<(ConceptId, String)> = r
                            .extra_agents
                            .iter()
                            .map(|(ec, es)| (memory.canonical_id(*ec), es.clone()))
                            .collect();
                        group.push((c, lbl.clone()));
                        self.last_plural_agents = group;
                    }
                    let entry = (c, lbl);
                    self.last_person = Some(entry.clone());
                    self.last_entity = Some(entry);
                    // Only suppress `"it"` -> `agent` when the agent is genuinely a grounded person
                    // OR an explicit direct-object referent (`r.object`) accompanies the event.
                    self.last_entity_is_grounded_person =
                        is_grounded_person_cid(c) || r.object.is_some();
                }
            }
        }
    }

    fn referent_for_class(&self, class: PronounReferentClass) -> Option<&(ConceptId, String)> {
        match class {
            PronounReferentClass::Person => self.last_person.as_ref().or(self.last_entity.as_ref()),
            PronounReferentClass::EntityOrObject => {
                if self.last_entity.is_some() && !self.last_entity_is_grounded_person {
                    self.last_entity.as_ref()
                } else {
                    self.last_object
                        .as_ref()
                        .or(self.last_location.as_ref())
                        .or(self.last_entity.as_ref())
                }
            }
            PronounReferentClass::PersonOrEntity => self
                .last_entity
                .as_ref()
                .or(self.last_person.as_ref())
                .or(self.last_object.as_ref()),
            PronounReferentClass::PluralAgents => self.last_entity.as_ref(),
            // Deixis binds to dialogue participants, never to a lexical antecedent.
            PronounReferentClass::Speaker | PronounReferentClass::Addressee => None,
        }
    }

    /// Rewrites anaphoric pronouns inside `clause` using tracked antecedents and declarative
    /// [`GrammarRuleStore`] pronoun, conjunction, and dummy-copula rules (`M65`).
    pub fn resolve_pronouns_in_clause_with_grammar(
        &self,
        clause: &str,
        lang: &LanguageTag,
        grammar: &GrammarRuleStore,
    ) -> (String, Vec<(ConceptId, String, String)>) {
        let mut resolved = Vec::new();
        let mut out_tokens = Vec::new();
        let pieces: Vec<&str> = clause.split_whitespace().collect();

        for (idx, &piece) in pieces.iter().enumerate() {
            let lead_stripped = piece.trim_start_matches(['¿', '¡', '"', '\'', '(']);
            let lead = &piece[..piece.len() - lead_stripped.len()];
            let core = lead_stripped.trim_end_matches(['?', '!', '.', ',', ';', '"', '\'', ')']);
            let trail = &lead_stripped[core.len()..];
            let lower = normalize_token(core);
            let prev = idx
                .checked_sub(1)
                .and_then(|pi| pieces.get(pi))
                .map(|p| normalize_token(p));
            let next1 = pieces.get(idx + 1).map(|p| normalize_token(p));
            let next2 = pieces.get(idx + 2).map(|p| normalize_token(p));
            let is_dummy = grammar.is_dummy_copula(
                lang,
                prev.as_deref(),
                &lower,
                next1.as_deref(),
                next2.as_deref(),
                idx,
            );

            if !is_dummy {
                if let Some((class, is_plural)) = grammar.lookup_pronoun(lang, &lower) {
                    if is_plural && !self.last_plural_agents.is_empty() {
                        let conj = grammar.plural_conjunction(lang).unwrap_or("and");
                        let sep = format!(" {conj} ");
                        let labels: Vec<String> = self
                            .last_plural_agents
                            .iter()
                            .map(|(_, l)| l.clone())
                            .collect();
                        for (cid, l) in &self.last_plural_agents {
                            resolved.push((*cid, lower.clone(), l.clone()));
                        }
                        out_tokens.push(format!("{lead}{}{trail}", labels.join(&sep)));
                        continue;
                    }
                    if let Some((cid, label)) = self.referent_for_class(class) {
                        if !label.is_empty() && *label != lower {
                            resolved.push((*cid, lower, label.clone()));
                            out_tokens.push(format!("{lead}{label}{trail}"));
                            continue;
                        }
                    }
                }
            }
            out_tokens.push(piece.to_string());
        }

        (out_tokens.join(" "), resolved)
    }

    /// Rewrites anaphoric pronouns inside `clause` using tracked antecedents and the default
    /// declarative [`GrammarRuleStore`].
    pub fn resolve_pronouns_in_clause(
        &self,
        clause: &str,
        lang: &LanguageTag,
    ) -> (String, Vec<(ConceptId, String, String)>) {
        self.resolve_pronouns_in_clause_with_grammar(clause, lang, default_grammar_rule_store())
    }
}

// All 4/4 (100%) legacy hardcoded EN/PT surface tables retired into `GrammarRuleStore` (`M42` + `M65`).

fn strip_leading_det<'a>(
    tokens: &'a [String],
    lang: &LanguageTag,
    grammar: &GrammarRuleStore,
) -> &'a [String] {
    grammar.strip_leading_determiner(lang, tokens)
}

fn is_question_or_stop(
    tokens: &[String],
    raw: &str,
    lang: &LanguageTag,
    grammar: &GrammarRuleStore,
) -> bool {
    if raw.trim_end().ends_with('?') {
        return true;
    }
    grammar.is_question_cue(lang, tokens)
}

fn resolve_or_induce_term(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    phrase_tokens: &[String],
    default_pos_cat: (PartOfSpeech, SemanticCategory),
    context_hint: &[f32],
    epoch: u64,
    grammar: &GrammarRuleStore,
) -> Result<Option<(ConceptId, String)>, MemoryError> {
    let trimmed = strip_leading_det(phrase_tokens, lang, grammar);
    let Some(head_tok) = trimmed.last() else {
        return Ok(None);
    };
    if head_tok.chars().count() < 2 || grammar.is_pronoun_or_interrogative(lang, head_tok.as_str())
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
    let lemma = if lang.as_str() == "en" {
        singularize_en_lemma(head_tok)
    } else {
        head_tok.clone()
    };
    if lemma != *head_tok {
        let l_hinted = memory.resolve_lexeme_with_hint(lang, &lemma, Some(default_pos_cat.0));
        if let Some(&(cid, _)) = l_hinted.first() {
            let canon = memory.canonical_id(cid);
            memory.bind_lexeme_hebbian(head_tok, lang.clone(), canon, 0.90);
            return Ok(Some((canon, lemma)));
        }
        let l_plain = memory.resolve_lexeme(lang, &lemma);
        if let Some(&(cid, _)) = l_plain.first() {
            let canon = memory.canonical_id(cid);
            memory.bind_lexeme_hebbian(head_tok, lang.clone(), canon, 0.90);
            return Ok(Some((canon, lemma)));
        }
    }
    let hinted = memory.resolve_lexeme_with_hint(lang, head_tok, Some(default_pos_cat.0));
    if let Some(&(cid, _)) = hinted.first() {
        let canon = memory.canonical_id(cid);
        if lemma != *head_tok {
            memory.bind_lexeme_hebbian(&lemma, lang.clone(), canon, 0.95);
            if memory.concept(canon).is_some_and(|c| {
                c.provisional
                    || c.definition.as_deref().is_some_and(|d| {
                        d.starts_with("Provisional ") || d.starts_with("Induced ")
                    })
            }) {
                memory.set_canonical_label(canon, lang.clone(), &lemma);
            }
            return Ok(Some((canon, lemma)));
        }
        return Ok(Some((canon, head_tok.clone())));
    }
    let plain = memory.resolve_lexeme(lang, head_tok);
    if let Some(&(cid, _)) = plain.first() {
        let canon = memory.canonical_id(cid);
        if lemma != *head_tok {
            memory.bind_lexeme_hebbian(&lemma, lang.clone(), canon, 0.95);
            if memory.concept(canon).is_some_and(|c| {
                c.provisional
                    || c.definition.as_deref().is_some_and(|d| {
                        d.starts_with("Provisional ") || d.starts_with("Induced ")
                    })
            }) {
                memory.set_canonical_label(canon, lang.clone(), &lemma);
            }
            return Ok(Some((canon, lemma)));
        }
        return Ok(Some((canon, head_tok.clone())));
    }
    for suf in grammar.morphology_suffixes_for(lang) {
        if let Some(stem) = head_tok.strip_suffix(suf) {
            if stem.chars().count() >= 3 {
                if let Some(&(cid, _)) = memory.resolve_lexeme(lang, stem).first() {
                    let canon = memory.canonical_id(cid);
                    memory.bind_lexeme_hebbian(head_tok, lang.clone(), canon, 0.88);
                    return Ok(Some((canon, stem.to_string())));
                }
            }
        }
    }
    if lang.as_str() != "en" {
        if let Some(&(cid, _)) = memory.resolve_lexeme(&LanguageTag::en(), head_tok).first() {
            return Ok(Some((memory.canonical_id(cid), head_tok.clone())));
        }
    }

    let surface = compound.clone().unwrap_or_else(|| lemma.clone());
    let cid = memory.induce_anchor_noun(&surface, lang.clone(), context_hint, epoch)?;
    if compound.is_none() && lemma != *head_tok {
        memory.bind_lexeme_hebbian(head_tok, lang.clone(), cid, 0.90);
    }
    Ok(Some((cid, surface.replace('_', " "))))
}

fn contains_negation_cue(tokens: &[String], lang: &LanguageTag, grammar: &GrammarRuleStore) -> bool {
    grammar.contains_negation_cue(lang, tokens)
}

fn resolve_existing_term_no_induce(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    phrase_tokens: &[String],
    grammar: &GrammarRuleStore,
) -> Option<(ConceptId, String)> {
    let trimmed = strip_leading_det(phrase_tokens, lang, grammar);
    let head_tok = trimmed.last()?;
    if head_tok.chars().count() < 2 || grammar.is_pronoun_or_interrogative(lang, head_tok.as_str())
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
    for suf in grammar.morphology_suffixes_for(lang) {
        if let Some(stem) = head_tok.strip_suffix(suf) {
            if stem.chars().count() >= 3 {
                if let Some(&(cid, _)) = memory.resolve_lexeme(lang, stem).first() {
                    return Some((memory.canonical_id(cid), stem.to_string()));
                }
            }
        }
    }
    if lang.as_str() == "en" {
        let lemma = singularize_en_lemma(head_tok);
        if lemma != *head_tok {
            if let Some(&(cid, _)) = memory.resolve_lexeme(lang, &lemma).first() {
                return Some((memory.canonical_id(cid), lemma));
            }
        }
    }
    if lang.as_str() != "en" {
        if let Some(&(cid, _)) = memory.resolve_lexeme(&LanguageTag::en(), head_tok).first() {
            return Some((memory.canonical_id(cid), head_tok.clone()));
        }
    }
    None
}

// Hardcoded `NEGATED_RELATION_PATTERNS` retired into `GrammarRuleStore::with_seeded_en_pt_defaults()` (`M42`).

/// Result of contradicting an existing typed relation from a natural-language correction.
#[derive(Debug, Clone)]
pub struct TypedRelationContradiction {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub summary: String,
}

/// Parses natural-language negations using declarative [`GrammarRuleStore`] rules and demotes/removes
/// any matching stored relation without inducing new anchor concepts.
pub fn try_contradict_typed_relation_with_grammar(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    epoch: u64,
    grammar: &GrammarRuleStore,
) -> Option<TypedRelationContradiction> {
    let tokens = tokenize_words(clause_text);
    if tokens.len() < 4 || tokens.len() > 14 || is_question_or_stop(&tokens, clause_text, lang, grammar) {
        return None;
    }

    let (rel_start, rel_end, rel_kind) = grammar.match_relation_pattern(lang, &tokens, true)?;
    let subj_slice = strip_leading_det(&tokens[..rel_start], lang, grammar);
    let obj_slice = strip_leading_det(&tokens[rel_end..], lang, grammar);
    if subj_slice.is_empty() || obj_slice.is_empty() || subj_slice.len() > 4 || obj_slice.len() > 4 {
        return None;
    }

    let (subj_id, subj_surface) = resolve_existing_term_no_induce(memory, lang, subj_slice, grammar)?;
    let (tgt_id, tgt_surface) = resolve_existing_term_no_induce(memory, lang, obj_slice, grammar)?;
    if subj_id == tgt_id {
        return None;
    }

    if !memory.contradict_relation(subj_id, Some(rel_kind), tgt_id, epoch) {
        return None;
    }

    let pat = grammar
        .best_relation_pattern_for(lang, rel_kind, false)
        .or_else(|| grammar.best_relation_pattern_for(lang, rel_kind, true))
        .unwrap_or_else(|| format!("{rel_kind:?}"));
    let summary = if let Some(tmpl) = grammar.status_phrase(lang, "contradiction_updated") {
        tmpl.replace("{subj}", &subj_surface)
            .replace("{rel}", &pat)
            .replace("{tgt}", &tgt_surface)
    } else {
        format!("{subj_surface} {pat} {tgt_surface}")
    };
    Some(TypedRelationContradiction {
        active_concepts: vec![(subj_id, 1.0), (tgt_id, 0.85)],
        summary,
    })
}

/// Parses natural-language negations using the default declarative [`GrammarRuleStore`].
pub fn try_contradict_typed_relation(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    epoch: u64,
) -> Option<TypedRelationContradiction> {
    try_contradict_typed_relation_with_grammar(
        memory,
        lang,
        clause_text,
        epoch,
        default_grammar_rule_store(),
    )
}

/// Result of inducing a structured typed relation from a single normalized clause.
#[derive(Debug, Clone)]
pub struct TypedRelationInduction {
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub actions: Vec<CognitiveAction>,
}

/// Attempts declarative [`GrammarRuleStore`] typed relation induction (`HasProperty`, `PartOf`,
/// `LocatedIn`, `Causes`, `UsedFor`, `DependsOn`, `Hypernym`, ...) from `clause_text`.
pub fn try_induce_typed_relations_with_grammar(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    context_hint: &[f32],
    epoch: u64,
    source: RelationSource,
    grammar: &GrammarRuleStore,
) -> Result<Option<TypedRelationInduction>, MemoryError> {
    let tokens = tokenize_words(clause_text);
    if tokens.len() < 3
        || tokens.len() > 14
        || is_question_or_stop(&tokens, clause_text, lang, grammar)
        || contains_negation_cue(&tokens, lang, grammar)
    {
        return Ok(None);
    }

    let Some((rel_start, rel_end, rel_kind)) = grammar.match_relation_pattern(lang, &tokens, false)
    else {
        return Ok(None);
    };
    let subj_slice = strip_leading_det(&tokens[..rel_start], lang, grammar);
    let obj_slice = strip_leading_det(&tokens[rel_end..], lang, grammar);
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
        grammar,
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
        grammar,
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

/// Attempts declarative typed relation induction using the default EN/PT [`GrammarRuleStore`].
pub fn try_induce_typed_relations_with_source(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    context_hint: &[f32],
    epoch: u64,
    source: RelationSource,
) -> Result<Option<TypedRelationInduction>, MemoryError> {
    try_induce_typed_relations_with_grammar(
        memory,
        lang,
        clause_text,
        context_hint,
        epoch,
        source,
        default_grammar_rule_store(),
    )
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
    use neuroaxis_core::SemanticRelationKind;
    use neuroaxis_memory::seed_english_lexicon;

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
        use neuroaxis_core::deterministic_unit_vec;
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
        use neuroaxis_core::{EpisodeActionRole, deterministic_unit_vec};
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

    #[test]
    fn discourse_coreference_resolves_it_to_induced_non_person_moving_agent() {
        use neuroaxis_core::{EpisodeActionRole, deterministic_unit_vec};
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let probe = mem.induce_anchor_noun("thermal_probe", en.clone(), &[], 1).unwrap();
        let core_bay = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("Induced Location concept for 'core_bay'".to_string()),
                deterministic_unit_vec(922, 32),
                None,
                1,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("core_bay", en.clone(), core_bay, 0.94);

        let mut dm = DiscourseMemory::default();
        let roles = EpisodeRoles {
            agent: Some(probe),
            agent_surface: Some("thermal_probe".to_string()),
            location: Some(core_bay),
            location_surface: Some("core_bay".to_string()),
            action_role: EpisodeActionRole::Move,
            ..EpisodeRoles::default()
        };
        dm.observe_active_with_roles(&mem, &[(probe, 1.0), (core_bay, 0.9)], Some(&roles), &en);
        let (rewritten, binds) = dm.resolve_pronouns_in_clause("It has a backup_fan", &en);
        assert!(
            rewritten.to_lowercase().starts_with("thermal_probe has"),
            "expected 'it' to resolve to moving non-person agent 'thermal_probe', got: {rewritten}"
        );
        assert_eq!(binds.first().map(|b| b.0), Some(probe));
    }
}
