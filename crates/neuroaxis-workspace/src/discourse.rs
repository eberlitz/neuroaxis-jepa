//! Milestone 18 Continuous Discourse Reader: contraction normalization, lightweight
//! technical/diff hygiene, clause segmentation, rolling working-memory coreference,
//! and table-driven EN/PT typed relation induction without an LLM or separate code brain.

use std::collections::{HashSet, VecDeque};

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

/// Maximum number of recent conversational turns retained in [`DiscourseMemory`] (`M97`).
pub const DIALOGUE_HISTORY_CAPACITY: usize = 6;

/// High-level communicative act tracked per dialogue turn (`M97`, consumed by `M98`/`M99`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub enum DialogueAct {
    Query,
    Assert,
    Teach,
    LexicalCorrect,
    FactualCorrect,
    FollowUp,
    Clarify,
    Acknowledge,
    #[default]
    Unknown,
}

/// One conversational turn inside the bounded `6`-turn ring buffer (`M97`).
#[derive(Debug, Clone)]
pub struct DialogueTurn {
    pub epoch: u64,
    pub speaker: Option<ConceptId>,
    pub is_system: bool,
    pub lang: LanguageTag,
    pub raw_text: String,
    pub parsed_act: DialogueAct,
    pub active_concepts: Vec<ConceptId>,
    pub primed_surfaces: Vec<(ConceptId, LanguageTag, String)>,
    pub last_system_claim: Option<(ConceptId, SemanticRelationKind, ConceptId)>,
}

/// Rolling working-memory coreference & multi-turn dialogue state (`M18` + `M97`).
#[derive(Debug, Clone, Default)]
pub struct DiscourseMemory {
    last_person: Option<(ConceptId, String)>,
    last_location: Option<(ConceptId, String)>,
    last_object: Option<(ConceptId, String)>,
    last_entity: Option<(ConceptId, String)>,
    last_entity_is_grounded_person: bool,
    last_plural_agents: Vec<(ConceptId, String)>,
    /// Bounded `6`-turn multi-turn conversational history (`M97`).
    turns: VecDeque<DialogueTurn>,
    /// Active 1st-person dialogue speaker (`eu`/`I`/`yo`/`ich`, `M97`).
    current_speaker: Option<(ConceptId, String)>,
    /// Active 2nd-person addressee (`SelfModel` agent: `você`/`you`/`tú`/`du`, `M97`).
    self_agent: Option<(ConceptId, String)>,
    /// Last structured relational claim emitted by the system (for `"não Y"` repairs).
    last_system_claim: Option<(ConceptId, SemanticRelationKind, ConceptId)>,
    /// Active conversational topic for 3rd-person follow-up resolution (`ele`/`isso`/`it`).
    last_topic: Option<(ConceptId, String)>,
    /// L2-normalized decaying active-topic embedding (`M102`).
    active_topic_vec: Vec<f32>,
    /// Bounded top-12 grounded content concepts with decaying weights (`M102`).
    active_topic_concepts: Vec<(ConceptId, f32)>,
    /// Spoken `(subject, relation, object)` triples excluded from subsequent follow-ups (`M138`).
    spoken_triples: HashSet<(ConceptId, SemanticRelationKind, ConceptId)>,
    /// Recent user-facing spoken surface sentences for cross-turn anaphora (`<prev>`, `M138`).
    last_spoken_sentences: VecDeque<String>,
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
        self.last_system_claim = None;
        self.last_topic = None;
        self.active_topic_vec.clear();
        self.active_topic_concepts.clear();
        self.spoken_triples.clear();
        self.last_spoken_sentences.clear();
    }

    /// Records a `(subject, relation, object)` triple already communicated in this conversation
    /// so `Elaborate` / `"Tell me more"` follow-ups strictly exclude it (`M138`).
    pub fn record_spoken_triple(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        object: ConceptId,
    ) {
        self.spoken_triples.insert((subject, relation, object));
    }

    /// Returns `true` when `(subject, relation, object)` was already spoken in this conversation.
    pub fn was_triple_spoken(
        &self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        object: ConceptId,
    ) -> bool {
        self.spoken_triples.contains(&(subject, relation, object))
    }

    /// Clears spoken-triple novelty tracking (e.g. on explicit `/reset`).
    pub fn clear_spoken_triples(&mut self) {
        self.spoken_triples.clear();
    }

    /// Tracks the last 2 spoken sentences for cross-turn `<ctx> prev: "..." </ctx>` (`M138`).
    pub fn record_spoken_sentence(&mut self, sentence: &str) {
        let s = sentence.trim();
        if s.is_empty() {
            return;
        }
        self.last_spoken_sentences.push_back(s.to_string());
        while self.last_spoken_sentences.len() > 2 {
            self.last_spoken_sentences.pop_front();
        }
    }

    pub fn last_spoken_sentences(&self) -> Vec<String> {
        self.last_spoken_sentences.iter().cloned().collect()
    }

    pub fn active_topic_vec(&self) -> &[f32] {
        &self.active_topic_vec
    }

    pub fn active_topic_concepts(&self) -> &[(ConceptId, f32)] {
        &self.active_topic_concepts
    }

    /// Updates the decaying active-topic embedding and bounded concept list from grounded
    /// content concepts and an optional contextual turn embedding (`M102`).
    pub fn update_active_topic(
        &mut self,
        memory: &AssociativeMemory,
        active: &[(ConceptId, f32)],
        ctx_emb: Option<&[f32]>,
        decay: f32,
    ) {
        let d = decay.clamp(0.1, 0.95);
        for (_, w) in &mut self.active_topic_concepts {
            *w *= d;
        }
        self.active_topic_concepts.retain(|(_, w)| *w >= 0.10);

        let dim = memory.dim();
        let speaker_id = self.current_speaker.as_ref().map(|(id, _)| *id);
        let self_id = self.self_agent.as_ref().map(|(id, _)| *id);

        let mut surviving: Vec<(ConceptId, f32)> = Vec::new();
        for &(raw_cid, w) in active {
            if w <= 0.05 {
                continue;
            }
            let canon = memory.canonical_id(raw_cid);
            if memory.is_quarantined(canon)
                || speaker_id == Some(canon)
                || self_id == Some(canon)
            {
                continue;
            }
            let Some(node) = memory.concept(canon) else {
                continue;
            };
            if node.provisional
                || matches!(
                    node.canonical_pos,
                    PartOfSpeech::Determiner
                        | PartOfSpeech::Pronoun
                        | PartOfSpeech::Conjunction
                        | PartOfSpeech::Preposition
                        | PartOfSpeech::SpatialPreposition
                )
            {
                continue;
            }
            if let Some(ex) = surviving.iter_mut().find(|(id, _)| *id == canon) {
                ex.1 = ex.1.max(w);
            } else {
                surviving.push((canon, w.clamp(0.0, 1.0)));
            }
        }
        surviving.sort_by(|a, b| b.1.total_cmp(&a.1));
        surviving.truncate(6);

        let norm_vec = |v: &[f32]| -> Option<Vec<f32>> {
            let nsq: f32 = v.iter().map(|x| x * x).sum();
            let n = nsq.sqrt();
            if n <= 1e-4 {
                return None;
            }
            Some(v.iter().map(|x| x / n).collect())
        };

        let mut concept_blend = if dim > 0 { vec![0.0f32; dim] } else { Vec::new() };
        let mut has_concept_vec = false;
        if dim > 0 {
            for &(cid, w) in &surviving {
                if let Some(emb) = memory.concept_embedding(cid) {
                    if emb.len() == dim {
                        if let Some(unit) = norm_vec(emb) {
                            for i in 0..dim {
                                concept_blend[i] += w * unit[i];
                            }
                            has_concept_vec = true;
                        }
                    }
                }
            }
        }
        let concept_unit = if has_concept_vec {
            norm_vec(&concept_blend)
        } else {
            None
        };
        let ctx_unit = ctx_emb
            .filter(|v| dim > 0 && v.len() == dim)
            .and_then(norm_vec);

        let turn_vec = match (concept_unit, ctx_unit) {
            (Some(cv), Some(xv)) => {
                let mut b = vec![0.0f32; dim];
                for i in 0..dim {
                    b[i] = 0.65 * cv[i] + 0.35 * xv[i];
                }
                norm_vec(&b)
            }
            (Some(cv), None) => Some(cv),
            (None, Some(xv)) => Some(xv),
            (None, None) => None,
        };

        if let Some(tv) = turn_vec {
            if self.active_topic_vec.len() == dim {
                let mut merged = vec![0.0f32; dim];
                for i in 0..dim {
                    merged[i] = d * self.active_topic_vec[i] + (1.0 - d) * tv[i];
                }
                if let Some(u) = norm_vec(&merged) {
                    self.active_topic_vec = u;
                }
            } else {
                self.active_topic_vec = tv;
            }
        }

        for (cid, w) in surviving {
            if let Some(ex) = self.active_topic_concepts.iter_mut().find(|(id, _)| *id == cid) {
                ex.1 = ex.1.max(w);
            } else {
                self.active_topic_concepts.push((cid, w));
            }
        }
        self.active_topic_concepts
            .sort_by(|a, b| b.1.total_cmp(&a.1));
        self.active_topic_concepts.truncate(12);
    }

    pub fn set_current_speaker(&mut self, id: ConceptId, label: String) {
        self.current_speaker = Some((id, label));
    }

    pub fn current_speaker(&self) -> Option<&(ConceptId, String)> {
        self.current_speaker.as_ref()
    }

    pub fn set_self_agent(&mut self, id: ConceptId, label: String) {
        self.self_agent = Some((id, label));
    }

    pub fn self_agent(&self) -> Option<&(ConceptId, String)> {
        self.self_agent.as_ref()
    }

    pub fn set_last_system_claim(
        &mut self,
        claim: Option<(ConceptId, SemanticRelationKind, ConceptId)>,
    ) {
        self.last_system_claim = claim;
    }

    pub fn last_system_claim(&self) -> Option<(ConceptId, SemanticRelationKind, ConceptId)> {
        self.last_system_claim
    }

    pub fn set_last_topic(&mut self, id: ConceptId, label: String) {
        self.last_topic = Some((id, label));
    }

    pub fn last_topic(&self) -> Option<&(ConceptId, String)> {
        self.last_topic.as_ref()
    }

    /// Appends a turn into the bounded `6`-turn ring buffer (`M97`).
    pub fn record_turn(&mut self, turn: DialogueTurn) {
        if let Some(claim) = turn.last_system_claim {
            self.last_system_claim = Some(claim);
        }
        if self.turns.len() >= DIALOGUE_HISTORY_CAPACITY {
            self.turns.pop_front();
        }
        self.turns.push_back(turn);
    }

    pub fn recent_turns(&self) -> &VecDeque<DialogueTurn> {
        &self.turns
    }

    pub fn last_user_turn(&self) -> Option<&DialogueTurn> {
        self.turns.iter().rev().find(|t| !t.is_system)
    }

    pub fn last_system_turn(&self) -> Option<&DialogueTurn> {
        self.turns.iter().rev().find(|t| t.is_system)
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
            PronounReferentClass::FirstPersonSpeaker => self.current_speaker.as_ref(),
            PronounReferentClass::SecondPersonSelf => self.self_agent.as_ref(),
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
                            // Keep 1st/2nd-person deictic surfaces intact in the sentence text so
                            // QA patterns ("what did you see?") and Verb-clash heuristics ("eu banco")
                            // continue to match while `coref_binds` activates speaker/self concepts.
                            if matches!(
                                class,
                                PronounReferentClass::FirstPersonSpeaker
                                    | PronounReferentClass::SecondPersonSelf
                            ) {
                                out_tokens.push(piece.to_string());
                            } else {
                                out_tokens.push(format!("{lead}{label}{trail}"));
                            }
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
/// any matching stored relation with explicit source-trust gating (`M132b`).
pub fn try_contradict_typed_relation_with_grammar_and_source(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    epoch: u64,
    source: RelationSource,
    grammar: &GrammarRuleStore,
) -> Option<TypedRelationContradiction> {
    let tokens = tokenize_words(clause_text);
    if tokens.len() < 4 || tokens.len() > 14 || is_question_or_stop(&tokens, clause_text, lang, grammar) {
        return None;
    }

    let (rel_start, rel_end, rel_kind) = grammar.match_relation_pattern(lang, &tokens, true)?;
    let mut raw_subj = &tokens[..rel_start];
    if raw_subj.len() >= 2
        && ((raw_subj[0].eq_ignore_ascii_case("na")
            && raw_subj[1].eq_ignore_ascii_case("verdade"))
            || (raw_subj[0].eq_ignore_ascii_case("en")
                && raw_subj[1].eq_ignore_ascii_case("realidad")))
    {
        raw_subj = &raw_subj[2..];
    } else if let Some(first) = raw_subj.first() {
        let f = first.to_lowercase();
        if matches!(
            f.as_str(),
            "actually" | "no" | "nope" | "wait" | "well" | "não" | "nao" | "eigentlich" | "nein" | "doch"
        ) && raw_subj.len() >= 2
        {
            raw_subj = &raw_subj[1..];
        }
    }
    let subj_slice = strip_leading_det(raw_subj, lang, grammar);
    let obj_slice = strip_leading_det(&tokens[rel_end..], lang, grammar);
    if subj_slice.is_empty() || obj_slice.is_empty() || subj_slice.len() > 4 || obj_slice.len() > 4 {
        return None;
    }

    let (subj_id, subj_surface) = resolve_existing_term_no_induce(memory, lang, subj_slice, grammar)?;
    let (tgt_id, tgt_surface) = resolve_existing_term_no_induce(memory, lang, obj_slice, grammar)?;
    if subj_id == tgt_id {
        return None;
    }

    if source == RelationSource::Corpus {
        let protected = memory
            .relations()
            .iter()
            .any(|r| {
                memory.canonical_id(r.subject) == subj_id
                    && r.relation == rel_kind
                    && memory.canonical_id(r.target) == tgt_id
                    && matches!(
                        r.source,
                        RelationSource::Dictionary | RelationSource::HumanDirect
                    )
            });
        if protected {
            return None;
        }
    }

    if !memory.contradict_relation_with_source(subj_id, Some(rel_kind), tgt_id, epoch, source) {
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

/// Parses natural-language negations using declarative [`GrammarRuleStore`] rules and demotes/removes
/// any matching stored relation without inducing new anchor concepts.
pub fn try_contradict_typed_relation_with_grammar(
    memory: &mut AssociativeMemory,
    lang: &LanguageTag,
    clause_text: &str,
    epoch: u64,
    grammar: &GrammarRuleStore,
) -> Option<TypedRelationContradiction> {
    try_contradict_typed_relation_with_grammar_and_source(
        memory,
        lang,
        clause_text,
        epoch,
        RelationSource::HumanDirect,
        grammar,
    )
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
        || tokens
            .first()
            .is_some_and(|t| grammar.looks_like_question_cue_typo(lang, t))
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

/// Result of a contrast-clause conversational repair (`"X, não Y"`, `"X is Z, not Y"`, `M97`).
#[derive(Debug, Clone)]
pub struct ContrastRepairResult {
    pub act: DialogueAct,
    pub active_concepts: Vec<(ConceptId, f32)>,
    pub summary: String,
    pub preferred_surface: Option<String>,
    pub rejected_surface: Option<String>,
    pub retracted_relation: Option<(ConceptId, SemanticRelationKind, ConceptId)>,
    pub learned_relation: Option<(ConceptId, SemanticRelationKind, ConceptId)>,
}

/// Parses and executes contrast-clause conversational corrections (`M97`, `R-242`, `M37` AGM):
/// - Lexical preference correction: `"cachorro, não cachorra"` / `"dog, not hound"` -> updates
///   canonical label + primes preferred form with zero spurious concept minting.
/// - Factual relation correction: `"gato é felino, não canídeo"` / `"cat is mammal, not reptile"`
///   -> retracts the rejected relation via AGM and learns/confirms the preferred relation.
pub fn try_handle_contrast_repair(
    memory: &mut AssociativeMemory,
    discourse: &DiscourseMemory,
    lang: &LanguageTag,
    text: &str,
    epoch: u64,
    grammar: &GrammarRuleStore,
) -> Option<ContrastRepairResult> {
    let trimmed = text.trim().trim_end_matches(['.', '!']);
    // Strip conversational correction openers so natural EN/PT/ES/DE phrasing matches cleanly (`M112`, `M138`).
    let trimmed_lc = trimmed.to_lowercase();
    let trimmed = if let Some(rest) = trimmed_lc
        .strip_prefix("actually,")
        .or_else(|| trimmed_lc.strip_prefix("actually "))
        .or_else(|| trimmed_lc.strip_prefix("na verdade,"))
        .or_else(|| trimmed_lc.strip_prefix("na verdade "))
        .or_else(|| trimmed_lc.strip_prefix("en realidad,"))
        .or_else(|| trimmed_lc.strip_prefix("en realidad "))
        .or_else(|| trimmed_lc.strip_prefix("eigentlich,"))
        .or_else(|| trimmed_lc.strip_prefix("eigentlich "))
    {
        let off = trimmed.len().saturating_sub(rest.len());
        trimmed.get(off..).map(str::trim).unwrap_or(trimmed)
    } else {
        trimmed
    };
    // Split on comma/semicolon followed by a negation cue (data-driven via GrammarRuleStore).
    let (left_raw, right_raw) = trimmed.split_once(',').or_else(|| trimmed.split_once(';'))?;
    let left_tokens = tokenize_words(left_raw);
    let right_tokens = tokenize_words(right_raw);
    if left_tokens.is_empty() || right_tokens.len() < 2 {
        return None;
    }
    let first_right = right_tokens.first()?;
    if !grammar.is_negation_cue(lang, first_right) {
        return None;
    }
    let rej_slice = strip_leading_det(&right_tokens[1..], lang, grammar);
    if rej_slice.is_empty() || rej_slice.len() > 3 {
        return None;
    }
    let rej_norm = rej_slice.join(" ");

    // Case B: Factual relational correction (`"<subj> <rel> <pref>, <neg> <rej>"`).
    if let Some((rel_start, rel_end, rel_kind)) =
        grammar.match_relation_pattern(lang, &left_tokens, false)
    {
        let subj_slice = strip_leading_det(&left_tokens[..rel_start], lang, grammar);
        let pref_slice = strip_leading_det(&left_tokens[rel_end..], lang, grammar);
        if !subj_slice.is_empty()
            && !pref_slice.is_empty()
            && subj_slice.len() <= 3
            && pref_slice.len() <= 3
        {
            if let (Some((subj_id, subj_surf)), Some((pref_id, pref_surf)), Some((rej_id, rej_surf))) = (
                resolve_existing_term_no_induce(memory, lang, subj_slice, grammar),
                resolve_existing_term_no_induce(memory, lang, pref_slice, grammar),
                resolve_existing_term_no_induce(memory, lang, rej_slice, grammar),
            ) {
                if subj_id != pref_id && pref_id != rej_id {
                    let retracted = if rel_kind == SemanticRelationKind::LocatedIn {
                        let rep = memory.supersede_relation_with_source(
                            subj_id,
                            rel_kind,
                            pref_id,
                            0.55,
                            epoch,
                            RelationSource::HumanDirect,
                        );
                        !rep.retracted_targets.is_empty()
                    } else {
                        let r = memory.retract_relation_target_with_source(
                            subj_id,
                            rel_kind,
                            rej_id,
                            epoch,
                            RelationSource::HumanDirect,
                        );
                        let _ = memory.learn_relation_with_source_status(
                            subj_id,
                            rel_kind,
                            pref_id,
                            0.55,
                            epoch,
                            RelationSource::HumanDirect,
                        );
                        r
                    };
                    let _ = memory.derive_transitive_hypotheses_for(subj_id, rel_kind, epoch);
                    memory.prime_lexeme(subj_id, lang.clone(), &subj_surf, 1.5);
                    memory.prime_lexeme(pref_id, lang.clone(), &pref_surf, 2.0);
                    let pat = grammar
                        .best_relation_pattern_for(lang, rel_kind, false)
                        .unwrap_or_else(|| "is".to_string());
                    let summary = if let Some(tmpl) = grammar.status_phrase(lang, "factual_correction")
                    {
                        tmpl.replace("{subj}", &subj_surf)
                            .replace("{rel}", &pat)
                            .replace("{preferred}", &pref_surf)
                            .replace("{rejected}", &rej_surf)
                    } else {
                        format!("{subj_surf} {pat} {pref_surf} (not {rej_surf}).")
                    };
                    return Some(ContrastRepairResult {
                        act: DialogueAct::FactualCorrect,
                        active_concepts: vec![(subj_id, 1.0), (pref_id, 0.95), (rej_id, 0.4)],
                        summary,
                        preferred_surface: Some(pref_surf),
                        rejected_surface: Some(rej_surf),
                        retracted_relation: retracted.then_some((subj_id, rel_kind, rej_id)),
                        learned_relation: Some((subj_id, rel_kind, pref_id)),
                    });
                }
            }
        }
    }

    // Case A: Lexical preference correction (`"<pref>, <neg> <rej>"`).
    let pref_slice = strip_leading_det(&left_tokens, lang, grammar);
    if pref_slice.is_empty() || pref_slice.len() > 3 {
        return None;
    }
    let pref_norm = pref_slice.join(" ");
    let rej_hit = resolve_existing_term_no_induce(memory, lang, rej_slice, grammar);
    let pref_hit = resolve_existing_term_no_induce(memory, lang, pref_slice, grammar);

    if let Some((rej_id, rej_surf)) = rej_hit {
        let same_concept = pref_hit.as_ref().is_some_and(|(pid, _)| *pid == rej_id);
        let matches_last_system_claim = discourse
            .last_system_claim()
            .is_some_and(|(_, _, tgt)| memory.canonical_id(tgt) == rej_id);
        if same_concept || pref_hit.is_none() {
            // Update lexical preference (synonym correction or new preferred form for the same concept).
            memory.bind_lexeme_hebbian(&pref_norm, lang.clone(), rej_id, 0.98);
            memory.set_canonical_label(rej_id, lang.clone(), &pref_norm);
            memory.prime_lexeme(rej_id, lang.clone(), &pref_norm, 2.5);
            let summary = if let Some(tmpl) = grammar.status_phrase(lang, "lexical_correction") {
                tmpl.replace("{preferred}", &pref_norm)
                    .replace("{rejected}", &rej_surf)
            } else {
                format!("{pref_norm} (not {rej_surf}).")
            };
            return Some(ContrastRepairResult {
                act: DialogueAct::LexicalCorrect,
                active_concepts: vec![(rej_id, 1.0)],
                summary,
                preferred_surface: Some(pref_norm),
                rejected_surface: Some(rej_surf),
                retracted_relation: None,
                learned_relation: None,
            });
        } else if matches_last_system_claim {
            if let (Some((subj_id, rel_kind, _)), Some((pref_id, pref_surf))) =
                (discourse.last_system_claim(), pref_hit)
            {
                let retracted = if rel_kind == SemanticRelationKind::LocatedIn {
                    let rep = memory.supersede_relation_with_source(
                        subj_id,
                        rel_kind,
                        pref_id,
                        0.55,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    !rep.retracted_targets.is_empty()
                } else {
                    let r = memory.retract_relation_target_with_source(
                        subj_id,
                        rel_kind,
                        rej_id,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    let _ = memory.learn_relation_with_source_status(
                        subj_id,
                        rel_kind,
                        pref_id,
                        0.55,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    r
                };
                let _ = memory.derive_transitive_hypotheses_for(subj_id, rel_kind, epoch);
                memory.prime_lexeme(pref_id, lang.clone(), &pref_surf, 2.0);
                let summary = format!("{pref_surf} (not {rej_surf}).");
                return Some(ContrastRepairResult {
                    act: DialogueAct::FactualCorrect,
                    active_concepts: vec![(subj_id, 1.0), (pref_id, 0.95)],
                    summary,
                    preferred_surface: Some(pref_surf),
                    rejected_surface: Some(rej_surf),
                    retracted_relation: retracted.then_some((subj_id, rel_kind, rej_id)),
                    learned_relation: Some((subj_id, rel_kind, pref_id)),
                });
            }
        }
    } else if let Some((pref_id, pref_surf)) = pref_hit {
        // Rejected surface wasn't indexed yet, still prime preferred surface with zero minting.
        memory.prime_lexeme(pref_id, lang.clone(), &pref_surf, 2.0);
        return Some(ContrastRepairResult {
            act: DialogueAct::LexicalCorrect,
            active_concepts: vec![(pref_id, 1.0)],
            summary: format!("{pref_surf} (not {rej_norm})."),
            preferred_surface: Some(pref_surf),
            rejected_surface: Some(rej_norm),
            retracted_relation: None,
            learned_relation: None,
        });
    }

    None
}

/// Applies a contrast correction extracted from Neural Wernicke span roles (`M98`, adapted from PR #6).
///
/// When `act == FactualCorrect` and `rejected_raw` is omitted (indirect correction), falls back
/// to the target label of `discourse.last_system_claim()` so AGM retraction still runs cleanly.
#[allow(clippy::too_many_arguments)]
pub fn try_handle_contrast_repair_from_spans(
    memory: &mut AssociativeMemory,
    discourse: &DiscourseMemory,
    lang: &LanguageTag,
    act: DialogueAct,
    preferred_raw: &str,
    rejected_raw: Option<&str>,
    epoch: u64,
    grammar: &GrammarRuleStore,
) -> Option<ContrastRepairResult> {
    let is_factual = match act {
        DialogueAct::LexicalCorrect => false,
        DialogueAct::FactualCorrect => true,
        _ => return None,
    };
    let pref_tokens = tokenize_words(preferred_raw);
    let pref_slice = strip_leading_det(&pref_tokens, lang, grammar);
    if pref_slice.is_empty() || pref_slice.len() > 3 {
        return None;
    }
    let pref_norm = pref_slice.join(" ");

    let fallback_rej = if is_factual && rejected_raw.is_none() {
        discourse
            .last_system_claim()
            .and_then(|(_, _, tgt)| {
                let lbl = memory.label_for(memory.canonical_id(tgt), lang);
                (!lbl.is_empty()).then(|| lbl.to_string())
            })
    } else {
        None
    };
    let rej_str = rejected_raw.or(fallback_rej.as_deref())?;
    let rej_tokens = tokenize_words(rej_str);
    let rej_slice = strip_leading_det(&rej_tokens, lang, grammar);
    if rej_slice.is_empty() || rej_slice.len() > 3 {
        return None;
    }
    let rej_norm = rej_slice.join(" ");
    if pref_norm == rej_norm {
        return None;
    }

    let pref_hit = resolve_existing_term_no_induce(memory, lang, pref_slice, grammar);
    let rej_hit = resolve_existing_term_no_induce(memory, lang, rej_slice, grammar);

    if is_factual {
        if let (Some((subj_id, rel_kind, claim_tgt)), Some((pref_id, pref_surf))) =
            (discourse.last_system_claim(), pref_hit)
        {
            let rej_id = rej_hit
                .as_ref()
                .map(|(id, _)| *id)
                .unwrap_or_else(|| memory.canonical_id(claim_tgt));
            if subj_id != pref_id && pref_id != rej_id {
                let retracted = if rel_kind == SemanticRelationKind::LocatedIn {
                    let rep = memory.supersede_relation_with_source(
                        subj_id,
                        rel_kind,
                        pref_id,
                        0.55,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    !rep.retracted_targets.is_empty()
                } else {
                    let r = memory.retract_relation_target_with_source(
                        subj_id,
                        rel_kind,
                        rej_id,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    let _ = memory.learn_relation_with_source_status(
                        subj_id,
                        rel_kind,
                        pref_id,
                        0.55,
                        epoch,
                        RelationSource::HumanDirect,
                    );
                    r
                };
                let _ = memory.derive_transitive_hypotheses_for(subj_id, rel_kind, epoch);
                memory.prime_lexeme(pref_id, lang.clone(), &pref_surf, 2.0);
                let rej_surf = rej_hit.map(|(_, s)| s).unwrap_or(rej_norm);
                let subj_surf = memory
                    .preferred_label(subj_id, lang)
                    .unwrap_or("")
                    .to_string();
                let pat = grammar
                    .best_relation_pattern_for(lang, rel_kind, false)
                    .unwrap_or_else(|| "is".to_string());
                let summary = if let Some(tmpl) = grammar.status_phrase(lang, "factual_correction")
                {
                    tmpl.replace("{subj}", &subj_surf)
                        .replace("{rel}", &pat)
                        .replace("{preferred}", &pref_surf)
                        .replace("{rejected}", &rej_surf)
                } else {
                    format!("{pref_surf} (not {rej_surf}).")
                };
                return Some(ContrastRepairResult {
                    act: DialogueAct::FactualCorrect,
                    active_concepts: vec![(subj_id, 1.0), (pref_id, 0.95)],
                    summary,
                    preferred_surface: Some(pref_surf),
                    rejected_surface: Some(rej_surf),
                    retracted_relation: retracted.then_some((subj_id, rel_kind, rej_id)),
                    learned_relation: Some((subj_id, rel_kind, pref_id)),
                });
            }
        }
        return None;
    }

    if let Some((rej_id, rej_surf)) = rej_hit {
        memory.bind_lexeme_hebbian(&pref_norm, lang.clone(), rej_id, 0.98);
        memory.set_canonical_label(rej_id, lang.clone(), &pref_norm);
        memory.prime_lexeme(rej_id, lang.clone(), &pref_norm, 2.5);
        let summary = if let Some(tmpl) = grammar.status_phrase(lang, "lexical_correction") {
            tmpl.replace("{preferred}", &pref_norm)
                .replace("{rejected}", &rej_surf)
        } else {
            format!("{pref_norm} (not {rej_surf}).")
        };
        return Some(ContrastRepairResult {
            act: DialogueAct::LexicalCorrect,
            active_concepts: vec![(rej_id, 1.0)],
            summary,
            preferred_surface: Some(pref_norm),
            rejected_surface: Some(rej_surf),
            retracted_relation: None,
            learned_relation: None,
        });
    } else if let Some((pref_id, pref_surf)) = pref_hit {
        memory.prime_lexeme(pref_id, lang.clone(), &pref_surf, 2.0);
        return Some(ContrastRepairResult {
            act: DialogueAct::LexicalCorrect,
            active_concepts: vec![(pref_id, 1.0)],
            summary: format!("{pref_surf} (not {rej_norm})."),
            preferred_surface: Some(pref_surf),
            rejected_surface: Some(rej_norm),
            retracted_relation: None,
            learned_relation: None,
        });
    }
    None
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

#[cfg(test)]
mod m97_discourse_tests {
    use super::*;
    use neuroaxis_core::{deterministic_unit_vec, stable_hash};

    #[test]
    fn m97_ring_buffer_caps_at_six_and_deixis_binds_speaker_and_self() {
        let mut dm = DiscourseMemory::default();
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let speaker = ConceptId(901);
        let self_id = ConceptId(902);
        dm.set_current_speaker(speaker, "user_speaker".to_string());
        dm.set_self_agent(self_id, "neuroaxis_self".to_string());

        for i in 0..9 {
            dm.record_turn(DialogueTurn {
                epoch: i,
                speaker: Some(speaker),
                is_system: i % 2 == 1,
                lang: en.clone(),
                raw_text: format!("turn {i}"),
                parsed_act: DialogueAct::Assert,
                active_concepts: Vec::new(),
                primed_surfaces: Vec::new(),
                last_system_claim: None,
            });
        }
        assert_eq!(dm.recent_turns().len(), DIALOGUE_HISTORY_CAPACITY);
        assert_eq!(dm.recent_turns().front().map(|t| t.epoch), Some(3));
        assert_eq!(dm.recent_turns().back().map(|t| t.epoch), Some(8));

        let grammar = default_grammar_rule_store();
        let (_out_pt, binds_pt) =
            dm.resolve_pronouns_in_clause_with_grammar("eu e você", &pt, grammar);
        assert!(binds_pt.iter().any(|(c, tok, _)| *c == speaker && tok == "eu"));
        assert!(
            binds_pt
                .iter()
                .any(|(c, tok, _)| *c == self_id && tok == "você")
        );
    }

    #[test]
    fn m97_contrast_repair_handles_lexical_and_factual_corrections() {
        let mut mem = AssociativeMemory::new(16);
        let dm = DiscourseMemory::default();
        let grammar = default_grammar_rule_store();
        let pt = LanguageTag::pt();

        let add = |m: &mut AssociativeMemory, w: &str| {
            let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), 16);
            let id = m
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    emb,
                    None,
                    0,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(w, pt.clone(), id, 1.0);
            m.set_canonical_label(id, pt.clone(), w);
            id
        };
        let dog = add(&mut mem, "cachorra");
        mem.bind_lexeme_hebbian("cachorro", pt.clone(), dog, 0.9);
        let lex = try_handle_contrast_repair(&mut mem, &dm, &pt, "cachorro, não cachorra", 1, grammar)
            .expect("lexical repair");
        assert_eq!(lex.act, DialogueAct::LexicalCorrect);
        assert_eq!(mem.canonical_label(dog, &pt), Some("cachorro"));
        assert_eq!(mem.label_for(dog, &pt), "cachorro");

        let cat = add(&mut mem, "gato");
        let canid = add(&mut mem, "canídeo");
        let feline = add(&mut mem, "felino");
        mem.learn_relation_with_source_status(
            cat,
            SemanticRelationKind::Hypernym,
            canid,
            0.85,
            0,
            RelationSource::HumanDirect,
        );
        let fact = try_handle_contrast_repair(
            &mut mem,
            &dm,
            &pt,
            "gato é felino, não canídeo",
            2,
            grammar,
        )
        .expect("factual repair");
        assert_eq!(fact.act, DialogueAct::FactualCorrect);
        let rels = mem.relations_for(cat);
        assert!(rels.iter().any(|(_, t, _)| *t == feline));
        assert!(!rels.iter().any(|(_, t, _)| *t == canid));
    }

    #[test]
    fn m102_discourse_active_topic_decays_and_resets() {
        let dim = 16;
        let mut mem = AssociativeMemory::new(dim);
        let mut va = vec![0.0f32; dim];
        va[0] = 1.0;
        let mut vb = vec![0.0f32; dim];
        vb[1] = 1.0;
        let ca = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("topic a".into()),
                va.clone(),
                None,
                0,
            )
            .expect("ca");
        let cb = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("topic b".into()),
                vb.clone(),
                None,
                0,
            )
            .expect("cb");

        let mut dm = DiscourseMemory::default();
        dm.update_active_topic(&mem, &[(ca, 1.0)], None, 0.55);
        assert_eq!(dm.active_topic_vec().len(), dim);
        assert!(dm.active_topic_vec()[0] > 0.99);
        assert_eq!(dm.active_topic_concepts().first().map(|(c, _)| *c), Some(ca));

        // Shift topic to `cb`: decays `ca` weight and pulls embedding toward `vb`.
        dm.update_active_topic(&mem, &[(cb, 1.0)], None, 0.55);
        assert!(dm.active_topic_vec()[1] > 0.50);
        let ca_w = dm
            .active_topic_concepts()
            .iter()
            .find(|(c, _)| *c == ca)
            .map(|(_, w)| *w)
            .unwrap_or(0.0);
        assert!(ca_w < 0.60 && ca_w > 0.40);

        dm.clear();
        assert!(dm.active_topic_vec().is_empty());
        assert!(dm.active_topic_concepts().is_empty());
    }
}
