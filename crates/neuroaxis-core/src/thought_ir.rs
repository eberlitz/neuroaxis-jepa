//! Explicit, ToM-unfolded `ThoughtIR` contract (`M125-1`).
//!
//! `ThoughtIR` separates non-verbal conceptual thought (parallel/hierarchical over `ConceptId`s)
//! from 1D linguistic realization (`ThoughtIrRealizer`). Every nameless or listener-unknown
//! concept is recursively unfolded into grounded surface leaves so that:
//! 1. Developers can inspect the exact thought tree (`to_sexpr()` / `to_json()`),
//! 2. Zero raw internal IDs (`C123`, `[vision:C123]`, `#L1`) leak into language realization, and
//! 3. Theory-of-Mind (`M62`) keeps utterances compressed for informed listeners and unfolded
//!    for uninformed listeners.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::affect::AffectSnapshot;
use crate::{ConceptId, LanguageTag};

/// Current `ThoughtIR` wire/schema version (legacy v1).
pub const THOUGHT_IR_SCHEMA_VERSION: u16 = 1;

/// Current `SpeakIntent` wire/schema version (`M138`).
pub const SPEAK_INTENT_SCHEMA_VERSION: u16 = 2;

/// Default recursion guard when unfolding concepts for a listener.
pub const DEFAULT_UNFOLD_MAX_DEPTH: usize = 8;

fn default_schema_version() -> u16 {
    THOUGHT_IR_SCHEMA_VERSION
}

fn default_lang() -> LanguageTag {
    LanguageTag::en()
}

fn default_true() -> bool {
    true
}

fn default_confidence() -> f32 {
    1.0
}

fn default_tone() -> String {
    "neutral".to_string()
}

/// High-level communicative speech act carried by a [`ThoughtIR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ThoughtSpeechAct {
    #[default]
    Assert,
    Answer,
    ExplainCause,
    Compare,
    VerifyPolarity,
    ReconcileBelief,
    RecallEpisode,
    DescribePlan,
    AskClarification,
    AcknowledgeTeach,
    SocialGreeting,
    ExpressAffect,
    Abstain,
    EmitCodeEdit,
}

impl ThoughtSpeechAct {
    /// Canonical lowercase S-expression tag for this speech act.
    pub fn as_sexpr_tag(&self) -> &'static str {
        match self {
            Self::Assert => "assert",
            Self::Answer => "answer",
            Self::ExplainCause => "explain-cause",
            Self::Compare => "compare",
            Self::VerifyPolarity => "verify-polarity",
            Self::ReconcileBelief => "reconcile-belief",
            Self::RecallEpisode => "recall-episode",
            Self::DescribePlan => "describe-plan",
            Self::AskClarification => "ask-clarification",
            Self::AcknowledgeTeach => "acknowledge-teach",
            Self::SocialGreeting => "social-greeting",
            Self::ExpressAffect => "express-affect",
            Self::Abstain => "abstain",
            Self::EmitCodeEdit => "emit-code-edit",
        }
    }
}

/// Public affect/certainty tone hint derived strictly from [`AffectSnapshot`] telemetry
/// (Invariant 4: never exposes private affect internals or learning meta-parameters).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AffectToneHint {
    #[serde(default)]
    pub valence: f32,
    #[serde(default)]
    pub arousal: f32,
    #[serde(default = "default_confidence")]
    pub certainty: f32,
    #[serde(default = "default_tone")]
    pub tone: String,
}

impl Default for AffectToneHint {
    fn default() -> Self {
        Self {
            valence: 0.0,
            arousal: 0.0,
            certainty: 1.0,
            tone: default_tone(),
        }
    }
}

impl AffectToneHint {
    /// Builds a tone hint strictly from public [`AffectSnapshot`] telemetry.
    pub fn from_public_affect(
        affect: &AffectSnapshot,
        certainty: f32,
        tone: impl Into<String>,
    ) -> Self {
        Self {
            valence: affect.valence.clamp(-1.0, 1.0),
            arousal: affect.pain.max(affect.joy).max(affect.boredom).clamp(0.0, 1.0),
            certainty: certainty.clamp(0.0, 1.0),
            tone: tone.into(),
        }
    }
}

/// Honest, deterministic mood label derived strictly from public [`AffectSnapshot`] telemetry
/// (`M138`, Invariant 4: zero access to private affect internals or learning meta-parameters).
pub fn honest_affect_mood_label(affect: &AffectSnapshot) -> &'static str {
    if affect.pain >= 0.35
        || affect.overload_pain >= 0.30
        || affect.hazard_pain >= 0.35
        || affect.valence <= -0.25
    {
        "strained"
    } else if affect.fatigue >= 0.55 {
        "fatigued"
    } else if affect.learning_progress >= 0.25
        || (affect.boredom >= 0.35 && affect.valence >= -0.1)
    {
        "curious"
    } else if affect.joy >= 0.45 && affect.valence >= 0.35 {
        "positive"
    } else if affect.valence >= 0.15 {
        "warm"
    } else {
        "calm"
    }
}

/// Canonical, language-agnostic relation predicate tag used in `SpeakIntent` v2 S-expressions
/// (`M138` — never emits raw parenthesized UI strings such as `"é um(a)"` or `"faz parte de"`).
pub const fn canonical_relation_tag(kind: crate::SemanticRelationKind) -> &'static str {
    use crate::SemanticRelationKind as K;
    match kind {
        K::Hypernym => "is-a",
        K::Hyponym => "includes",
        K::Meronym | K::PartOf => "part-of",
        K::Holonym => "contains",
        K::Similar => "similar-to",
        K::Associated => "associated-with",
        K::HasProperty => "has",
        K::LocatedIn => "located-in",
        K::Causes => "causes",
        K::UsedFor => "used-for",
        K::ActionTarget => "acts-on",
        K::DependsOn => "depends-on",
        K::Antonym => "opposite-of",
        K::Precedes => "precedes",
    }
}

/// Normalizes any UI/localized relation label back to a canonical predicate tag (`M138`).
pub fn canonicalize_predicate_label(label: &str) -> String {
    let lc = label.trim().to_lowercase();
    match lc.as_str() {
        "is a" | "is-a" | "é um(a)" | "é um" | "é uma" | "e um(a)" | "es un" | "es una"
        | "ist ein" | "ist eine" => "is-a".to_string(),
        "is part of" | "part of" | "part-of" | "faz parte de" | "parte de" | "teil von" => {
            "part-of".to_string()
        }
        "is located in" | "located in" | "located-in" | "fica em" | "está em" | "está en"
        | "liegt in" | "wohnt in" => "located-in".to_string(),
        "is used for" | "used for" | "used-for" | "serve para" | "sirve para" | "dient zu" => {
            "used-for".to_string()
        }
        "is similar to" | "similar to" | "similar-to" | "é semelhante a" | "similar a"
        | "ähnlich" => "similar-to".to_string(),
        "is associated with" | "associated with" | "associated-with" | "é associado a" => {
            "associated-with".to_string()
        }
        "is opposite of" | "opposite of" | "opposite-of" | "é o oposto de" => {
            "opposite-of".to_string()
        }
        "depends on" | "depends-on" | "depende de" => "depends-on".to_string(),
        "acts on" | "acts-on" | "age sobre" => "acts-on".to_string(),
        "contains" | "contém" | "contiene" | "enthält" => "contains".to_string(),
        "includes" | "inclui" | "incluye" => "includes".to_string(),
        "causes" | "causa" | "verursacht" => "causes".to_string(),
        "has" | "tem" | "tiene" | "hat" => "has".to_string(),
        other => other.to_string(),
    }
}

/// Returns `true` when `span` belongs in `:strict-verbatim` (`M138`):
/// proper names, numeric literals, code identifiers/symbols, or synthetic nonces ONLY —
/// never ordinary common nouns/verbs (so Broca can add articles & natural morphology).
pub fn is_strict_verbatim_candidate(span: &str) -> bool {
    let s = span.trim();
    if s.is_empty() || is_raw_unnamed_id_surface(s) {
        return false;
    }
    // Numbers / versions / codes
    if s.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    // Code identifiers (snake_case, ::, ., ->, camelCase, quotes)
    if s.contains('_')
        || s.contains("::")
        || s.contains("->")
        || s.contains('(')
        || s.contains('/')
        || s.chars().skip(1).any(|c| c.is_ascii_uppercase())
    {
        return true;
    }
    // Proper names (capitalized single or multi-word tokens)
    if s.chars().next().is_some_and(|c| c.is_uppercase()) && s.chars().count() >= 2 {
        return true;
    }
    // Rare consonant-cluster / Jabberwocky nonce heuristic (e.g. "glorpvex", "zynthor", "blorx").
    let lc = s.to_lowercase();
    if !lc.contains(' ') && lc.chars().count() >= 5 {
        let has_nonce_cluster = [
            "xq", "qz", "zx", "zz", "vx", "kv", "zv", "gv", "pv", "bx", "jx", "wx", "thz", "lorp",
            "zorn", "dril", "flurb", "snorf", "blorf", "wug", "glorp", "zynt", "vext", "quor",
            "krel", "plox", "zorb", "frib", "brimz", "trax", "vorn", "sklo",
        ]
        .iter()
        .any(|pat| lc.contains(pat));
        if has_nonce_cluster {
            return true;
        }
    }
    false
}

/// Rhetorical link tying a [`SpeakIntent`] to `<prev_spoken>` (`R-360` RST, `M138`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DiscourseLink {
    #[default]
    Start,
    Continue,
    Elaborate,
    Contrast,
    Cause,
    Restate,
    Conclude,
}

impl DiscourseLink {
    pub fn as_sexpr_tag(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Continue => "continue",
            Self::Elaborate => "elaborate",
            Self::Contrast => "contrast",
            Self::Cause => "cause",
            Self::Restate => "restate",
            Self::Conclude => "conclude",
        }
    }
}

/// Target surface register for a [`SpeakIntent`] (`M138`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SpeechRegister {
    #[default]
    Conversational,
    Concise,
    Technical,
}

impl SpeechRegister {
    pub fn as_sexpr_tag(self) -> &'static str {
        match self {
            Self::Conversational => "conversational",
            Self::Concise => "concise",
            Self::Technical => "technical",
        }
    }
}

/// Read-only prefix context passed to Broca (`<ctx>...</ctx>`, `M138`, zero memory writes).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakContext {
    #[serde(default)]
    pub user_cue: Option<String>,
    #[serde(default)]
    pub prev_spoken: Vec<String>,
}

impl SpeakContext {
    pub fn is_empty(&self) -> bool {
        self.user_cue.as_deref().is_none_or(|s| s.trim().is_empty())
            && self.prev_spoken.iter().all(|s| s.trim().is_empty())
    }

    /// Formats the compact sanitized `<ctx>` string (`user: "..." | prev: "..."`).
    pub fn to_ctx_prefix(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(u) = self.user_cue.as_deref().map(sanitize_ctx_fragment).filter(|s| !s.is_empty()) {
            let truncated: String = u.chars().take(72).collect();
            parts.push(format!("user: \"{}\"", truncated.replace('"', "'")));
        }
        let prev_clean: Vec<String> = self
            .prev_spoken
            .iter()
            .rev()
            .map(|s| sanitize_ctx_fragment(s))
            .filter(|s| !s.is_empty())
            .take(1)
            .collect();
        if !prev_clean.is_empty() {
            let joined: String = prev_clean[0].chars().take(96).collect();
            parts.push(format!("prev: \"{}\"", joined.replace('"', "'")));
        }
        (!parts.is_empty()).then(|| parts.join(" | "))
    }
}

fn sanitize_ctx_fragment(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Unified communicative speech act for [`SpeakIntent`] v2 (`M138`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SpeakAct {
    Greet,
    ShareAffect,
    #[default]
    Answer,
    Elaborate,
    VerifyPolarity,
    CompareShared,
    CompareDifference,
    ExplainCause,
    StateConditional,
    AcknowledgeTeach,
    AcknowledgeCorrection,
    AcknowledgeStatement,
    Empathize,
    RecallEpisode,
    DescribePlan,
    AskClarification,
    Abstain,
    EmitCodeEdit,
}

impl SpeakAct {
    pub fn as_sexpr_tag(self) -> &'static str {
        match self {
            Self::Greet => "greet",
            Self::ShareAffect => "share-affect",
            Self::Answer => "answer",
            Self::Elaborate => "elaborate",
            Self::VerifyPolarity => "verify-polarity",
            Self::CompareShared => "compare-shared",
            Self::CompareDifference => "compare-difference",
            Self::ExplainCause => "explain-cause",
            Self::StateConditional => "state-conditional",
            Self::AcknowledgeTeach => "acknowledge-teach",
            Self::AcknowledgeCorrection => "acknowledge-correction",
            Self::AcknowledgeStatement => "acknowledge-statement",
            Self::Empathize => "empathize",
            Self::RecallEpisode => "recall-episode",
            Self::DescribePlan => "describe-plan",
            Self::AskClarification => "ask-clarification",
            Self::Abstain => "abstain",
            Self::EmitCodeEdit => "emit-code-edit",
        }
    }

    pub fn to_legacy_speech_act(self) -> ThoughtSpeechAct {
        match self {
            Self::Greet => ThoughtSpeechAct::SocialGreeting,
            Self::ShareAffect => ThoughtSpeechAct::ExpressAffect,
            Self::Answer | Self::AcknowledgeStatement | Self::Empathize => ThoughtSpeechAct::Answer,
            Self::Elaborate => ThoughtSpeechAct::Assert,
            Self::VerifyPolarity => ThoughtSpeechAct::VerifyPolarity,
            Self::CompareShared | Self::CompareDifference => ThoughtSpeechAct::Compare,
            Self::ExplainCause | Self::StateConditional => ThoughtSpeechAct::ExplainCause,
            Self::AcknowledgeTeach => ThoughtSpeechAct::AcknowledgeTeach,
            Self::AcknowledgeCorrection => ThoughtSpeechAct::ReconcileBelief,
            Self::RecallEpisode => ThoughtSpeechAct::RecallEpisode,
            Self::DescribePlan => ThoughtSpeechAct::DescribePlan,
            Self::AskClarification => ThoughtSpeechAct::AskClarification,
            Self::Abstain => ThoughtSpeechAct::Abstain,
            Self::EmitCodeEdit => ThoughtSpeechAct::EmitCodeEdit,
        }
    }

    pub fn from_legacy_speech_act(act: ThoughtSpeechAct, nodes: &[ThoughtNode]) -> Self {
        match act {
            ThoughtSpeechAct::SocialGreeting => Self::Greet,
            ThoughtSpeechAct::ExpressAffect => Self::ShareAffect,
            ThoughtSpeechAct::Assert => Self::Elaborate,
            ThoughtSpeechAct::Answer => Self::Answer,
            ThoughtSpeechAct::ExplainCause => {
                if nodes.iter().any(|n| matches!(n, ThoughtNode::Conditional { .. })) {
                    Self::StateConditional
                } else {
                    Self::ExplainCause
                }
            }
            ThoughtSpeechAct::Compare => {
                if nodes.iter().any(|n| matches!(n, ThoughtNode::Contrast { .. })) {
                    Self::CompareDifference
                } else {
                    Self::CompareShared
                }
            }
            ThoughtSpeechAct::VerifyPolarity => Self::VerifyPolarity,
            ThoughtSpeechAct::ReconcileBelief => Self::AcknowledgeCorrection,
            ThoughtSpeechAct::RecallEpisode => Self::RecallEpisode,
            ThoughtSpeechAct::DescribePlan => Self::DescribePlan,
            ThoughtSpeechAct::AskClarification => Self::AskClarification,
            ThoughtSpeechAct::AcknowledgeTeach => Self::AcknowledgeTeach,
            ThoughtSpeechAct::Abstain => Self::Abstain,
            ThoughtSpeechAct::EmitCodeEdit => Self::EmitCodeEdit,
        }
    }
}

/// Structured contrast belief-correction record captured by the cognitive engine (`M138`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContrastCorrectionRecord {
    pub subject: String,
    pub retracted_object: String,
    pub asserted_object: String,
    pub relation: crate::SemanticRelationKind,
}

/// One focused, single-sentence communicative move sent from the Brain to Broca (`M138`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakIntent {
    #[serde(default = "default_speak_schema_version")]
    pub schema_version: u16,
    #[serde(default)]
    pub act: SpeakAct,
    #[serde(default)]
    pub link: DiscourseLink,
    #[serde(default = "default_lang")]
    pub target_lang: LanguageTag,
    #[serde(default)]
    pub register: SpeechRegister,
    #[serde(default)]
    pub listener_id: Option<ConceptId>,
    #[serde(default)]
    pub nodes: Vec<ThoughtNode>,
    /// Proper names, numbers, code identifiers, and nonces ONLY — never ordinary nouns.
    #[serde(default)]
    pub strict_verbatim: Vec<String>,
    #[serde(default)]
    pub affect_tone_hint: AffectToneHint,
    #[serde(default)]
    pub expected_polarity: Option<bool>,
    #[serde(default)]
    pub gap_kind: Option<String>,
    #[serde(default)]
    pub topic: Option<String>,
    #[serde(default)]
    pub epoch: u64,
    #[serde(default)]
    pub context: SpeakContext,
}

fn default_speak_schema_version() -> u16 {
    SPEAK_INTENT_SCHEMA_VERSION
}

impl Default for SpeakIntent {
    fn default() -> Self {
        Self {
            schema_version: SPEAK_INTENT_SCHEMA_VERSION,
            act: SpeakAct::Answer,
            link: DiscourseLink::Start,
            target_lang: LanguageTag::en(),
            register: SpeechRegister::Conversational,
            listener_id: None,
            nodes: Vec::new(),
            strict_verbatim: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            gap_kind: None,
            topic: None,
            epoch: 0,
            context: SpeakContext::default(),
        }
    }
}

impl SpeakIntent {
    /// Serializes this `SpeakIntent` to the canonical v2 S-expression wire format (`M138`).
    /// For `EmitCodeEdit`, preserves the exact `M134` `(thought :v 1 :act emit-code-edit ...)`
    /// format so existing code weights and LoRAs stay 100% compatible.
    pub fn to_sexpr(&self) -> String {
        if self.act == SpeakAct::EmitCodeEdit {
            return self.to_thought_ir().to_sexpr();
        }
        let mut out = String::new();
        let _ = write!(
            out,
            "(speak :v {} :act {} :link {} :lang ",
            self.schema_version,
            self.act.as_sexpr_tag(),
            self.link.as_sexpr_tag(),
        );
        write_quoted_sexpr(&mut out, self.target_lang.as_str());
        out.push_str(" :reg ");
        write_quoted_sexpr(&mut out, self.register.as_sexpr_tag());
        out.push_str(" :tone ");
        write_quoted_sexpr(&mut out, &self.affect_tone_hint.tone);
        if let Some(pol) = self.expected_polarity {
            let _ = write!(out, " :pol {}", if pol { "true" } else { "false" });
        }
        let clean_strict: Vec<&str> = self
            .strict_verbatim
            .iter()
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s))
            .collect();
        if !clean_strict.is_empty() {
            out.push_str(" :strict-verbatim (");
            for (i, sp) in clean_strict.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                write_quoted_sexpr(&mut out, sp);
            }
            out.push(')');
        }
        for node in &self.nodes {
            out.push(' ');
            write_speak_node_sexpr(
                node,
                &mut out,
                self.gap_kind.as_deref(),
                self.topic.as_deref(),
            );
        }
        out.push(')');
        out
    }

    /// Collects all grounded surface spans across `strict_verbatim`, `topic`, and AST nodes.
    pub fn collect_grounding_spans(&self) -> Vec<String> {
        let mut out = Vec::new();
        for sp in &self.strict_verbatim {
            let t = sp.trim();
            if !t.is_empty() && !is_raw_unnamed_id_surface(t) {
                push_unique_ci(&mut out, t);
            }
        }
        if let Some(topic) = self.topic.as_deref().map(str::trim) {
            if !topic.is_empty() && !is_raw_unnamed_id_surface(topic) {
                push_unique_ci(&mut out, topic);
            }
        }
        for node in &self.nodes {
            node.collect_grounding_spans(&mut out);
        }
        out
    }

    /// Returns `true` if any surface, span, topic, or S-expression leaks an unnamed internal ID.
    pub fn has_raw_unnamed_id_leak(&self) -> bool {
        if self.nodes.iter().any(ThoughtNode::has_raw_unnamed_id_leak) {
            return true;
        }
        if self
            .strict_verbatim
            .iter()
            .any(|s| is_raw_unnamed_id_surface(s) || contains_raw_unnamed_id_token(s))
        {
            return true;
        }
        contains_raw_unnamed_id_token(&self.to_sexpr())
    }

    /// Effective expected polarity for downstream faithfulness verification.
    pub fn effective_polarity(&self) -> Option<bool> {
        if self.expected_polarity.is_some() {
            return self.expected_polarity;
        }
        if self.act == SpeakAct::VerifyPolarity {
            for node in &self.nodes {
                if let ThoughtNode::Proposition { polarity, .. } = node {
                    return Some(*polarity);
                }
            }
        }
        None
    }

    /// Converts this `SpeakIntent` into a legacy [`ThoughtIR`] view for interoperability.
    pub fn to_thought_ir(&self) -> ThoughtIR {
        ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: self.act.to_legacy_speech_act(),
            target_lang: self.target_lang.clone(),
            listener_id: self.listener_id,
            nodes: self.nodes.clone(),
            verbatim_spans: self.strict_verbatim.clone(),
            affect_tone_hint: self.affect_tone_hint.clone(),
            expected_polarity: self.expected_polarity,
            epoch: self.epoch,
        }
    }

    /// Converts a [`ThoughtIR`] into a `SpeakIntent`, keeping only proper names, numbers,
    /// code identifiers, and nonces in `strict_verbatim` and canonicalizing predicate tags.
    pub fn from_thought_ir(ir: &ThoughtIR) -> Self {
        let act = SpeakAct::from_legacy_speech_act(ir.speech_act, &ir.nodes);
        let strict_verbatim: Vec<String> = if act == SpeakAct::EmitCodeEdit {
            ir.verbatim_spans.clone()
        } else {
            ir.verbatim_spans
                .iter()
                .filter(|s| is_strict_verbatim_candidate(s))
                .cloned()
                .collect()
        };
        let register = if act == SpeakAct::EmitCodeEdit {
            SpeechRegister::Technical
        } else {
            SpeechRegister::Conversational
        };
        let nodes = if act == SpeakAct::EmitCodeEdit {
            ir.nodes.clone()
        } else {
            ir.nodes.iter().map(canonicalize_node_predicates).collect()
        };
        let gap_kind = match act {
            SpeakAct::ShareAffect => Some("affect-state".to_string()),
            SpeakAct::AskClarification => Some("unknown-entity".to_string()),
            SpeakAct::Abstain => Some("missing-fact".to_string()),
            _ => None,
        };
        Self {
            schema_version: SPEAK_INTENT_SCHEMA_VERSION,
            act,
            link: DiscourseLink::Start,
            target_lang: ir.target_lang.clone(),
            register,
            listener_id: ir.listener_id,
            nodes,
            strict_verbatim,
            affect_tone_hint: ir.affect_tone_hint.clone(),
            expected_polarity: ir.expected_polarity,
            gap_kind,
            topic: None,
            epoch: ir.epoch,
            context: SpeakContext::default(),
        }
    }
}

fn canonicalize_node_predicates(node: &ThoughtNode) -> ThoughtNode {
    match node {
        ThoughtNode::Proposition {
            predicate,
            predicate_label,
            subject,
            object,
            polarity,
            confidence,
        } => ThoughtNode::Proposition {
            predicate: *predicate,
            predicate_label: canonicalize_predicate_label(predicate_label),
            subject: Box::new(canonicalize_node_predicates(subject)),
            object: Box::new(canonicalize_node_predicates(object)),
            polarity: *polarity,
            confidence: *confidence,
        },
        ThoughtNode::Sequence(items) => {
            ThoughtNode::Sequence(items.iter().map(canonicalize_node_predicates).collect())
        }
        ThoughtNode::Causal { cause, effect } => ThoughtNode::Causal {
            cause: Box::new(canonicalize_node_predicates(cause)),
            effect: Box::new(canonicalize_node_predicates(effect)),
        },
        ThoughtNode::Contrast { left, right } => ThoughtNode::Contrast {
            left: Box::new(canonicalize_node_predicates(left)),
            right: Box::new(canonicalize_node_predicates(right)),
        },
        ThoughtNode::Conditional { cond, then_branch } => ThoughtNode::Conditional {
            cond: Box::new(canonicalize_node_predicates(cond)),
            then_branch: Box::new(canonicalize_node_predicates(then_branch)),
        },
        ThoughtNode::Unfold {
            id,
            level,
            args,
            children,
        } => ThoughtNode::Unfold {
            id: *id,
            level: *level,
            args: args.iter().map(canonicalize_node_predicates).collect(),
            children: children.iter().map(canonicalize_node_predicates).collect(),
        },
        other => other.clone(),
    }
}

fn write_speak_node_sexpr(
    node: &ThoughtNode,
    out: &mut String,
    gap_kind: Option<&str>,
    topic: Option<&str>,
) {
    match node {
        ThoughtNode::EpistemicState {
            known,
            uncertainty,
            gap,
        } => {
            let _ = write!(
                out,
                "(epistemic :known {} :uncertainty {:.2}",
                if *known { "true" } else { "false" },
                uncertainty.clamp(0.0, 1.0)
            );
            if let Some(k) = gap_kind.map(str::trim).filter(|s| !s.is_empty()) {
                out.push_str(" :kind ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(k));
            }
            if let Some(t) = topic.map(str::trim).filter(|s| !s.is_empty()) {
                out.push_str(" :topic ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(t));
            }
            if let Some(g) = gap.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                out.push_str(" :gap ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(g));
            }
            out.push(')');
        }
        ThoughtNode::Proposition {
            predicate_label,
            subject,
            object,
            polarity,
            confidence,
            ..
        } => {
            out.push_str("(prop :pred ");
            write_quoted_sexpr(out, &canonicalize_predicate_label(predicate_label));
            out.push_str(" :subj ");
            write_speak_node_sexpr(subject, out, None, None);
            out.push_str(" :obj ");
            write_speak_node_sexpr(object, out, None, None);
            let _ = write!(
                out,
                " :pol {} :conf {:.2})",
                if *polarity { "true" } else { "false" },
                confidence.clamp(0.0, 1.0)
            );
        }
        ThoughtNode::Contrast { left, right } => {
            out.push_str("(contrast :left ");
            write_speak_node_sexpr(left, out, None, None);
            out.push_str(" :right ");
            write_speak_node_sexpr(right, out, None, None);
            out.push(')');
        }
        ThoughtNode::Causal { cause, effect } => {
            out.push_str("(causal :cause ");
            write_speak_node_sexpr(cause, out, None, None);
            out.push_str(" :effect ");
            write_speak_node_sexpr(effect, out, None, None);
            out.push(')');
        }
        ThoughtNode::Conditional { cond, then_branch } => {
            out.push_str("(if :cond ");
            write_speak_node_sexpr(cond, out, None, None);
            out.push_str(" :then ");
            write_speak_node_sexpr(then_branch, out, None, None);
            out.push(')');
        }
        ThoughtNode::Sequence(items) => {
            out.push_str("(seq");
            for item in items {
                out.push(' ');
                write_speak_node_sexpr(item, out, None, None);
            }
            out.push(')');
        }
        other => other.write_sexpr(out),
    }
}

/// One sequential executive step in a turn (`M138`: private thought vs. intentional speech).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ThoughtStepAction {
    /// Silent, internal deliberation hop (never sent to Broca).
    ThinkMore {
        #[serde(default)]
        focus_concepts: Vec<ConceptId>,
        #[serde(default)]
        sketch_accepted: bool,
    },
    /// Focused communicative move sent sequentially to Broca.
    Speak(SpeakIntent),
    /// End of turn.
    Yield,
}

/// Ordered sequential `Think` + `Speak` + `Yield` plan for one user turn (`M138`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnSpeechPlan {
    #[serde(default)]
    pub steps: Vec<ThoughtStepAction>,
}

impl TurnSpeechPlan {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn speak_intents(&self) -> impl Iterator<Item = &SpeakIntent> {
        self.steps.iter().filter_map(|s| match s {
            ThoughtStepAction::Speak(intent) => Some(intent),
            _ => None,
        })
    }

    pub fn speak_intents_mut(&mut self) -> impl Iterator<Item = &mut SpeakIntent> {
        self.steps.iter_mut().filter_map(|s| match s {
            ThoughtStepAction::Speak(intent) => Some(intent),
            _ => None,
        })
    }

    pub fn speak_count(&self) -> usize {
        self.speak_intents().count()
    }

    pub fn has_raw_unnamed_id_leak(&self) -> bool {
        self.speak_intents().any(SpeakIntent::has_raw_unnamed_id_leak)
    }

    /// Combines all spoken intents into a single legacy [`ThoughtIR`] view when a caller
    /// only expects one flattened IR (prefer [`Self::speak_intents`] for streaming).
    pub fn primary_thought_ir(&self) -> ThoughtIR {
        let mut iter = self.speak_intents();
        let Some(first) = iter.next() else {
            return ThoughtIR::default();
        };
        if self.speak_count() == 1 {
            return first.to_thought_ir();
        }
        let mut ir = first.to_thought_ir();
        for intent in iter {
            ir.nodes.extend(intent.nodes.iter().cloned());
            for sp in &intent.strict_verbatim {
                push_unique_ci(&mut ir.verbatim_spans, sp);
            }
        }
        ir
    }
}

/// Unfolds a [`SpeakIntent`] recursively for its target listener (`M62` ToM, zero raw `#id` leaks).
pub fn unfold_speak_intent_for_listener(
    intent: &SpeakIntent,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> SpeakIntent {
    let nodes = intent
        .nodes
        .iter()
        .map(|n| unfold_node_inner(n, &intent.target_lang, intent.listener_id, resolver, 0, max_depth))
        .collect();
    let strict_verbatim = intent
        .strict_verbatim
        .iter()
        .filter(|s| {
            !s.trim().is_empty()
                && !is_raw_unnamed_id_surface(s)
                && !contains_raw_unnamed_id_token(s)
        })
        .cloned()
        .collect();
    SpeakIntent {
        nodes,
        strict_verbatim,
        ..intent.clone()
    }
}

/// Unfolds every [`SpeakIntent`] inside a [`TurnSpeechPlan`].
pub fn unfold_turn_speech_plan(
    plan: &TurnSpeechPlan,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> TurnSpeechPlan {
    let steps = plan
        .steps
        .iter()
        .map(|s| match s {
            ThoughtStepAction::Speak(intent) => {
                ThoughtStepAction::Speak(unfold_speak_intent_for_listener(intent, resolver, max_depth))
            }
            other => other.clone(),
        })
        .collect();
    TurnSpeechPlan { steps }
}

/// Recursive conceptual node inside a [`ThoughtIR`] tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ThoughtNode {
    /// A concept that is grounded and known to the target listener under `surface`.
    NamedConcept {
        id: ConceptId,
        surface: String,
    },
    /// A concept expanded recursively into its arguments and child definition nodes.
    Unfold {
        id: ConceptId,
        #[serde(default)]
        level: u8,
        #[serde(default)]
        args: Vec<ThoughtNode>,
        #[serde(default)]
        children: Vec<ThoughtNode>,
    },
    /// A relational proposition `(predicate, subject, object, polarity, confidence)`.
    Proposition {
        predicate: ConceptId,
        #[serde(default)]
        predicate_label: String,
        subject: Box<ThoughtNode>,
        object: Box<ThoughtNode>,
        #[serde(default = "default_true")]
        polarity: bool,
        #[serde(default = "default_confidence")]
        confidence: f32,
    },
    /// Ordered sequence of nodes (e.g., multi-step plan or multi-clause statement).
    Sequence(Vec<ThoughtNode>),
    /// Causal link between two nodes.
    Causal {
        cause: Box<ThoughtNode>,
        effect: Box<ThoughtNode>,
    },
    /// Contrastive relation between two nodes.
    Contrast {
        left: Box<ThoughtNode>,
        right: Box<ThoughtNode>,
    },
    /// Conditional relation `(if cond then_branch)`.
    Conditional {
        cond: Box<ThoughtNode>,
        then_branch: Box<ThoughtNode>,
    },
    /// Explicit epistemic status (known/unknown, uncertainty, optional gap description).
    EpistemicState {
        #[serde(default)]
        known: bool,
        #[serde(default)]
        uncertainty: f32,
        #[serde(default)]
        gap: Option<String>,
    },
    /// Localized code-edit intent (`M134` Process 6 handoff from the Code Brain to Broca).
    CodeEdit {
        #[serde(default)]
        lang: String,
        #[serde(default)]
        file_path: String,
        #[serde(default)]
        symbol: String,
        #[serde(default)]
        op: String,
        #[serde(default)]
        contract: String,
        #[serde(default)]
        local_context: String,
        #[serde(default)]
        verbatim_identifiers: Vec<String>,
    },
}

impl ThoughtNode {
    /// Total number of AST nodes in this subtree.
    pub fn node_count(&self) -> usize {
        match self {
            Self::NamedConcept { .. } | Self::EpistemicState { .. } | Self::CodeEdit { .. } => 1,
            Self::Unfold { args, children, .. } => {
                1 + args.iter().map(Self::node_count).sum::<usize>()
                    + children.iter().map(Self::node_count).sum::<usize>()
            }
            Self::Proposition {
                subject, object, ..
            } => 1 + subject.node_count() + object.node_count(),
            Self::Sequence(items) => 1 + items.iter().map(Self::node_count).sum::<usize>(),
            Self::Causal { cause, effect } => 1 + cause.node_count() + effect.node_count(),
            Self::Contrast { left, right } => 1 + left.node_count() + right.node_count(),
            Self::Conditional { cond, then_branch } => {
                1 + cond.node_count() + then_branch.node_count()
            }
        }
    }

    /// Formats this node as a deterministic compact S-expression with zero raw internal IDs.
    pub fn to_sexpr(&self) -> String {
        let mut out = String::new();
        self.write_sexpr(&mut out);
        out
    }

    fn write_sexpr(&self, out: &mut String) {
        match self {
            Self::NamedConcept { surface, .. } => {
                let clean = sanitize_surface_for_sexpr(surface);
                write_quoted_sexpr(out, &clean);
            }
            Self::Unfold {
                level,
                args,
                children,
                ..
            } => {
                let _ = write!(out, "(unfold :level {level}");
                if !args.is_empty() {
                    out.push_str(" :args (");
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push(' ');
                        }
                        arg.write_sexpr(out);
                    }
                    out.push(')');
                }
                for child in children {
                    out.push(' ');
                    child.write_sexpr(out);
                }
                out.push(')');
            }
            Self::Proposition {
                predicate_label,
                subject,
                object,
                polarity,
                confidence,
                ..
            } => {
                out.push_str("(prop :pred ");
                let pred = sanitize_surface_for_sexpr(predicate_label);
                write_quoted_sexpr(out, &pred);
                out.push_str(" :subj ");
                subject.write_sexpr(out);
                out.push_str(" :obj ");
                object.write_sexpr(out);
                let _ = write!(
                    out,
                    " :pol {} :conf {:.2})",
                    if *polarity { "true" } else { "false" },
                    confidence.clamp(0.0, 1.0)
                );
            }
            Self::Sequence(items) => {
                out.push_str("(seq");
                for item in items {
                    out.push(' ');
                    item.write_sexpr(out);
                }
                out.push(')');
            }
            Self::Causal { cause, effect } => {
                out.push_str("(causal :cause ");
                cause.write_sexpr(out);
                out.push_str(" :effect ");
                effect.write_sexpr(out);
                out.push(')');
            }
            Self::Contrast { left, right } => {
                out.push_str("(contrast :left ");
                left.write_sexpr(out);
                out.push_str(" :right ");
                right.write_sexpr(out);
                out.push(')');
            }
            Self::Conditional { cond, then_branch } => {
                out.push_str("(if :cond ");
                cond.write_sexpr(out);
                out.push_str(" :then ");
                then_branch.write_sexpr(out);
                out.push(')');
            }
            Self::EpistemicState {
                known,
                uncertainty,
                gap,
            } => {
                let _ = write!(
                    out,
                    "(epistemic :known {} :uncertainty {:.2}",
                    if *known { "true" } else { "false" },
                    uncertainty.clamp(0.0, 1.0)
                );
                if let Some(g) = gap.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    out.push_str(" :gap ");
                    write_quoted_sexpr(out, &sanitize_surface_for_sexpr(g));
                }
                out.push(')');
            }
            Self::CodeEdit {
                lang,
                file_path,
                symbol,
                op,
                contract,
                local_context,
                verbatim_identifiers,
            } => {
                out.push_str("(code-edit :lang ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(lang));
                out.push_str(" :file ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(file_path));
                out.push_str(" :sym ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(symbol));
                out.push_str(" :op ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(op));
                out.push_str(" :contract ");
                write_quoted_sexpr(out, &sanitize_surface_for_sexpr(contract));
                let ctx = local_context.trim();
                if !ctx.is_empty() {
                    out.push_str(" :ctx ");
                    write_quoted_sexpr(out, &sanitize_surface_for_sexpr(ctx));
                }
                let clean_ids: Vec<&str> = verbatim_identifiers
                    .iter()
                    .map(String::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !is_raw_unnamed_id_surface(s))
                    .collect();
                if !clean_ids.is_empty() {
                    out.push_str(" :ids (");
                    for (i, id_str) in clean_ids.iter().enumerate() {
                        if i > 0 {
                            out.push(' ');
                        }
                        write_quoted_sexpr(out, id_str);
                    }
                    out.push(')');
                }
                out.push(')');
            }
        }
    }

    pub fn collect_grounding_spans(&self, out: &mut Vec<String>) {
        match self {
            Self::NamedConcept { surface, .. } => {
                let trimmed = surface.trim();
                if !trimmed.is_empty() && !is_raw_unnamed_id_surface(trimmed) {
                    push_unique_ci(out, trimmed);
                }
            }
            Self::Unfold { args, children, .. } => {
                for a in args {
                    a.collect_grounding_spans(out);
                }
                for c in children {
                    c.collect_grounding_spans(out);
                }
            }
            Self::Proposition {
                predicate_label,
                subject,
                object,
                ..
            } => {
                let pred = predicate_label.trim();
                if !pred.is_empty() && !is_raw_unnamed_id_surface(pred) {
                    push_unique_ci(out, pred);
                }
                subject.collect_grounding_spans(out);
                object.collect_grounding_spans(out);
            }
            Self::Sequence(items) => {
                for item in items {
                    item.collect_grounding_spans(out);
                }
            }
            Self::Causal { cause, effect } => {
                cause.collect_grounding_spans(out);
                effect.collect_grounding_spans(out);
            }
            Self::Contrast { left, right } => {
                left.collect_grounding_spans(out);
                right.collect_grounding_spans(out);
            }
            Self::Conditional { cond, then_branch } => {
                cond.collect_grounding_spans(out);
                then_branch.collect_grounding_spans(out);
            }
            Self::EpistemicState { gap, .. } => {
                if let Some(g) = gap.as_deref().map(str::trim) {
                    if !g.is_empty() && !is_raw_unnamed_id_surface(g) {
                        push_unique_ci(out, g);
                    }
                }
            }
            Self::CodeEdit {
                symbol,
                verbatim_identifiers,
                ..
            } => {
                let sym = symbol.trim();
                if !sym.is_empty() && !is_raw_unnamed_id_surface(sym) {
                    push_unique_ci(out, sym);
                }
                for id_str in verbatim_identifiers {
                    let s = id_str.trim();
                    if !s.is_empty() && !is_raw_unnamed_id_surface(s) {
                        push_unique_ci(out, s);
                    }
                }
            }
        }
    }

    pub fn has_raw_unnamed_id_leak(&self) -> bool {
        match self {
            Self::NamedConcept { surface, .. } => is_raw_unnamed_id_surface(surface),
            Self::Unfold { args, children, .. } => {
                args.iter().any(Self::has_raw_unnamed_id_leak)
                    || children.iter().any(Self::has_raw_unnamed_id_leak)
            }
            Self::Proposition {
                predicate_label,
                subject,
                object,
                ..
            } => {
                is_raw_unnamed_id_surface(predicate_label)
                    || subject.has_raw_unnamed_id_leak()
                    || object.has_raw_unnamed_id_leak()
            }
            Self::Sequence(items) => items.iter().any(Self::has_raw_unnamed_id_leak),
            Self::Causal { cause, effect } => {
                cause.has_raw_unnamed_id_leak() || effect.has_raw_unnamed_id_leak()
            }
            Self::Contrast { left, right } => {
                left.has_raw_unnamed_id_leak() || right.has_raw_unnamed_id_leak()
            }
            Self::Conditional { cond, then_branch } => {
                cond.has_raw_unnamed_id_leak() || then_branch.has_raw_unnamed_id_leak()
            }
            Self::EpistemicState { gap, .. } => gap
                .as_deref()
                .is_some_and(|g| !g.trim().is_empty() && contains_raw_unnamed_id_token(g)),
            Self::CodeEdit {
                lang,
                file_path,
                symbol,
                op,
                contract,
                local_context,
                verbatim_identifiers,
            } => {
                let field_leaks = |s: &str| {
                    !s.trim().is_empty()
                        && (is_raw_unnamed_id_surface(s) || contains_raw_unnamed_id_token(s))
                };
                field_leaks(lang)
                    || field_leaks(file_path)
                    || field_leaks(symbol)
                    || field_leaks(op)
                    || field_leaks(contract)
                    || field_leaks(local_context)
                    || verbatim_identifiers.iter().any(|s| field_leaks(s))
            }
        }
    }
}

/// Top-level versioned `ThoughtIR` contract emitted by the cognitive core for inspection
/// and downstream linguistic realization (`M125-1`, `M125-2`, `M126`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThoughtIR {
    #[serde(default = "default_schema_version")]
    pub schema_version: u16,
    #[serde(default)]
    pub speech_act: ThoughtSpeechAct,
    #[serde(default = "default_lang")]
    pub target_lang: LanguageTag,
    #[serde(default)]
    pub listener_id: Option<ConceptId>,
    #[serde(default)]
    pub nodes: Vec<ThoughtNode>,
    #[serde(default)]
    pub verbatim_spans: Vec<String>,
    #[serde(default)]
    pub affect_tone_hint: AffectToneHint,
    #[serde(default)]
    pub expected_polarity: Option<bool>,
    #[serde(default)]
    pub epoch: u64,
}

impl Default for ThoughtIR {
    fn default() -> Self {
        Self {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::Assert,
            target_lang: LanguageTag::en(),
            listener_id: None,
            nodes: Vec::new(),
            verbatim_spans: Vec::new(),
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch: 0,
        }
    }
}

impl ThoughtIR {
    /// Total AST node count across all top-level nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.iter().map(ThoughtNode::node_count).sum()
    }

    /// Formats this `ThoughtIR` as a deterministic, human-readable compact S-expression
    /// containing zero raw internal concept IDs.
    pub fn to_sexpr(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "(thought :v {} :act {} :lang ",
            self.schema_version,
            self.speech_act.as_sexpr_tag()
        );
        write_quoted_sexpr(&mut out, self.target_lang.as_str());
        if let Some(pol) = self.expected_polarity {
            let _ = write!(out, " :polarity {}", if pol { "true" } else { "false" });
        }
        out.push_str(" :tone ");
        write_quoted_sexpr(&mut out, &self.affect_tone_hint.tone);
        let clean_spans: Vec<&str> = self
            .verbatim_spans
            .iter()
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s))
            .collect();
        if !clean_spans.is_empty() {
            out.push_str(" :verbatim (");
            for (i, sp) in clean_spans.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                write_quoted_sexpr(&mut out, sp);
            }
            out.push(')');
        }
        for node in &self.nodes {
            out.push(' ');
            node.write_sexpr(&mut out);
        }
        out.push(')');
        out
    }

    /// Serializes this `ThoughtIR` as compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serializes this `ThoughtIR` as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserializes a `ThoughtIR` from JSON.
    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }

    /// Returns `true` if any surface string, predicate label, verbatim span, or formatted
    /// S-expression leaks a raw unnamed internal ID (`C123`, `[vision:C123]`, `#L1`, `#42`).
    pub fn has_raw_unnamed_id_leak(&self) -> bool {
        if self.nodes.iter().any(ThoughtNode::has_raw_unnamed_id_leak) {
            return true;
        }
        if self
            .verbatim_spans
            .iter()
            .any(|s| is_raw_unnamed_id_surface(s) || contains_raw_unnamed_id_token(s))
        {
            return true;
        }
        contains_raw_unnamed_id_token(&self.to_sexpr())
    }

    /// Collects all unique grounded surface spans referenced anywhere in this `ThoughtIR`.
    pub fn collect_grounding_spans(&self) -> Vec<String> {
        let mut out = Vec::new();
        for sp in &self.verbatim_spans {
            let trimmed = sp.trim();
            if !trimmed.is_empty() && !is_raw_unnamed_id_surface(trimmed) {
                push_unique_ci(&mut out, trimmed);
            }
        }
        for node in &self.nodes {
            node.collect_grounding_spans(&mut out);
        }
        out
    }

    /// Effective expected polarity for downstream faithfulness verification.
    pub fn effective_polarity(&self) -> Option<bool> {
        if self.expected_polarity.is_some() {
            return self.expected_polarity;
        }
        if self.speech_act == ThoughtSpeechAct::VerifyPolarity {
            for node in &self.nodes {
                if let ThoughtNode::Proposition { polarity, .. } = node {
                    return Some(*polarity);
                }
            }
        }
        None
    }
}

/// Compositional definition returned by a [`ConceptUnfoldResolver`] for recursive unfolding.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConceptUnfoldDefinition {
    #[serde(default)]
    pub abstraction_level: u8,
    #[serde(default)]
    pub args: Vec<ConceptId>,
    #[serde(default)]
    pub component_steps: Vec<ConceptId>,
    #[serde(default)]
    pub definitional_relations: Vec<(ConceptId, String, ConceptId)>,
    #[serde(default)]
    pub fallback_descriptor: Option<String>,
}

/// Read-only resolver supplying listener-specific lexical surfaces and compositional
/// concept definitions for [`unfold_for_listener`].
pub trait ConceptUnfoldResolver {
    /// Returns a clean surface string if `listener` is known to understand `concept` in `lang`
    /// (and `concept` is not nameless). Return `None` to trigger recursive unfolding.
    fn listener_known_surface(
        &self,
        concept: ConceptId,
        lang: &LanguageTag,
        listener: Option<ConceptId>,
    ) -> Option<String>;

    /// Returns the compositional definition (steps and/or definitional relations) used to
    /// unfold `concept` when it is nameless or unknown to `listener`.
    fn concept_definition(
        &self,
        concept: ConceptId,
        lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition>;

    /// Optional unified `ConceptProgram` lookup (`M128-1`) enabling direct recursive unfolding
    /// of control-flow (`If`, `RepeatUntil`, `Fallback`), higher-order (`Map`, `Filter`, `Fold`),
    /// and arbitrary-depth relational (`And`, `RelMatch`, `Cmp`) abstractions.
    fn concept_program(&self, _concept: ConceptId) -> Option<&crate::ConceptProgram> {
        None
    }
}

/// Recursively unfolds a [`crate::ConceptProgram`] for `listener` in `lang` (`M128-1`).
pub fn unfold_concept_program_for_listener(
    program: &crate::ConceptProgram,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> ThoughtNode {
    if let Some(surface) = resolver.listener_known_surface(program.concept_id, lang, listener) {
        let clean = surface.trim();
        if !clean.is_empty() && !is_raw_unnamed_id_surface(clean) {
            return ThoughtNode::NamedConcept {
                id: program.concept_id,
                surface: clean.to_string(),
            };
        }
    }
    let mut visiting = HashSet::new();
    visiting.insert(program.concept_id);
    let body_node = unfold_concept_expr_inner(
        &program.body,
        lang,
        listener,
        resolver,
        1,
        max_depth,
        &mut visiting,
    );
    ThoughtNode::Unfold {
        id: program.concept_id,
        level: program.abstraction_level.max(1),
        args: Vec::new(),
        children: vec![body_node],
    }
}

/// Recursively unfolds a [`crate::ConceptExpr`] AST into grounded [`ThoughtNode`]s (`M128-1`).
pub fn unfold_concept_expr_for_listener(
    expr: &crate::ConceptExpr,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> ThoughtNode {
    let mut visiting = HashSet::new();
    unfold_concept_expr_inner(expr, lang, listener, resolver, 0, max_depth, &mut visiting)
}

fn unfold_concept_expr_inner(
    expr: &crate::ConceptExpr,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    depth: usize,
    max_depth: usize,
    visiting: &mut HashSet<ConceptId>,
) -> ThoughtNode {
    use crate::{ConceptExpr, ConceptValue};

    if depth >= max_depth {
        return ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.75,
            gap: Some("unfolding depth limit".to_string()),
        };
    }

    let safe_label = |raw: &str, fallback: &str| -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || is_raw_unnamed_id_surface(trimmed)
            || contains_raw_unnamed_id_token(trimmed)
        {
            fallback.to_string()
        } else {
            trimmed.to_string()
        }
    };

    match expr {
        ConceptExpr::Var(idx) => ThoughtNode::EpistemicState {
            known: true,
            uncertainty: 0.0,
            gap: Some(format!("input {}", idx.saturating_add(1))),
        },
        ConceptExpr::Const(val) => match val {
            ConceptValue::Concept(cid) => {
                unfold_concept_inner(*cid, lang, listener, resolver, depth + 1, max_depth, visiting)
            }
            ConceptValue::List(items) => ThoughtNode::Sequence(
                items
                    .iter()
                    .take(8)
                    .map(|it| match it {
                        ConceptValue::Concept(cid) => unfold_concept_inner(
                            *cid,
                            lang,
                            listener,
                            resolver,
                            depth + 1,
                            max_depth,
                            visiting,
                        ),
                        other => ThoughtNode::EpistemicState {
                            known: true,
                            uncertainty: 0.0,
                            gap: Some(safe_label(&other.display_compact(), "value")),
                        },
                    })
                    .collect(),
            ),
            other => ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.0,
                gap: Some(safe_label(&other.display_compact(), "value")),
            },
        },
        ConceptExpr::Call { concept, args } => {
            let head = unfold_concept_inner(
                *concept,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            );
            if args.is_empty() {
                head
            } else {
                let unfolded_args: Vec<ThoughtNode> = args
                    .iter()
                    .map(|a| {
                        unfold_concept_expr_inner(
                            a,
                            lang,
                            listener,
                            resolver,
                            depth + 1,
                            max_depth,
                            visiting,
                        )
                    })
                    .collect();
                match head {
                    ThoughtNode::Unfold {
                        id,
                        level,
                        children,
                        ..
                    } => ThoughtNode::Unfold {
                        id,
                        level,
                        args: unfolded_args,
                        children,
                    },
                    other => ThoughtNode::Unfold {
                        id: *concept,
                        level: 1,
                        args: unfolded_args,
                        children: vec![other],
                    },
                }
            }
        }
        ConceptExpr::Lambda { params, body } => ThoughtNode::Unfold {
            id: ConceptId(0),
            level: 0,
            args: vec![ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.0,
                gap: Some(format!("fn arity {params}")),
            }],
            children: vec![unfold_concept_expr_inner(
                body,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )],
        },
        ConceptExpr::Map { list, func } => ThoughtNode::Proposition {
            predicate: ConceptId(0),
            predicate_label: "map".to_string(),
            subject: Box::new(unfold_concept_expr_inner(
                list,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            object: Box::new(unfold_concept_expr_inner(
                func,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            polarity: true,
            confidence: 1.0,
        },
        ConceptExpr::Filter { list, pred } => ThoughtNode::Proposition {
            predicate: ConceptId(0),
            predicate_label: "filter".to_string(),
            subject: Box::new(unfold_concept_expr_inner(
                list,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            object: Box::new(unfold_concept_expr_inner(
                pred,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            polarity: true,
            confidence: 1.0,
        },
        ConceptExpr::Fold { list, init, func } => ThoughtNode::Sequence(vec![
            ThoughtNode::Proposition {
                predicate: ConceptId(0),
                predicate_label: "fold".to_string(),
                subject: Box::new(unfold_concept_expr_inner(
                    list,
                    lang,
                    listener,
                    resolver,
                    depth + 1,
                    max_depth,
                    visiting,
                )),
                object: Box::new(unfold_concept_expr_inner(
                    func,
                    lang,
                    listener,
                    resolver,
                    depth + 1,
                    max_depth,
                    visiting,
                )),
                polarity: true,
                confidence: 1.0,
            },
            unfold_concept_expr_inner(init, lang, listener, resolver, depth + 1, max_depth, visiting),
        ]),
        ConceptExpr::Compose { first, second } => ThoughtNode::Sequence(vec![
            unfold_concept_expr_inner(
                first,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            ),
            unfold_concept_expr_inner(
                second,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            ),
        ]),
        ConceptExpr::Seq(items) => ThoughtNode::Sequence(
            items
                .iter()
                .map(|i| {
                    unfold_concept_expr_inner(
                        i,
                        lang,
                        listener,
                        resolver,
                        depth + 1,
                        max_depth,
                        visiting,
                    )
                })
                .collect(),
        ),
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            let cond_n = unfold_concept_expr_inner(
                cond,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            );
            let then_n = unfold_concept_expr_inner(
                then_br,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            );
            let else_n = unfold_concept_expr_inner(
                else_br,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            );
            ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::Conditional {
                    cond: Box::new(cond_n),
                    then_branch: Box::new(then_n),
                }),
                right: Box::new(else_n),
            }
        }
        ConceptExpr::RepeatUntil {
            cond,
            body,
            max_iters,
        } => ThoughtNode::Conditional {
            cond: Box::new(unfold_concept_expr_inner(
                cond,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            then_branch: Box::new(ThoughtNode::Proposition {
                predicate: ConceptId(0),
                predicate_label: format!("repeat up to {max_iters}"),
                subject: Box::new(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.0,
                    gap: Some("until condition".to_string()),
                }),
                object: Box::new(unfold_concept_expr_inner(
                    body,
                    lang,
                    listener,
                    resolver,
                    depth + 1,
                    max_depth,
                    visiting,
                )),
                polarity: true,
                confidence: 1.0,
            }),
        },
        ConceptExpr::Fallback(branches) => {
            let mut items: Vec<ThoughtNode> = branches
                .iter()
                .map(|b| {
                    unfold_concept_expr_inner(
                        b,
                        lang,
                        listener,
                        resolver,
                        depth + 1,
                        max_depth,
                        visiting,
                    )
                })
                .collect();
            if items.len() == 2 {
                let right = items.pop().unwrap_or(ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.7,
                    gap: Some("fallback".to_string()),
                });
                let left = items.pop().unwrap_or(ThoughtNode::EpistemicState {
                    known: false,
                    uncertainty: 0.7,
                    gap: Some("primary".to_string()),
                });
                ThoughtNode::Contrast {
                    left: Box::new(left),
                    right: Box::new(right),
                }
            } else {
                ThoughtNode::Sequence(items)
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            let pred_lbl = resolver
                .listener_known_surface(*predicate, lang, listener)
                .map(|s| safe_label(&s, "relates to"))
                .unwrap_or_else(|| "relates to".to_string());
            let subj = args
                .first()
                .map(|a| {
                    unfold_concept_expr_inner(
                        a,
                        lang,
                        listener,
                        resolver,
                        depth + 1,
                        max_depth,
                        visiting,
                    )
                })
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.0,
                    gap: Some("entity".to_string()),
                });
            let obj = args
                .get(1)
                .map(|a| {
                    unfold_concept_expr_inner(
                        a,
                        lang,
                        listener,
                        resolver,
                        depth + 1,
                        max_depth,
                        visiting,
                    )
                })
                .unwrap_or(ThoughtNode::EpistemicState {
                    known: true,
                    uncertainty: 0.0,
                    gap: Some("entity".to_string()),
                });
            ThoughtNode::Proposition {
                predicate: *predicate,
                predicate_label: pred_lbl,
                subject: Box::new(subj),
                object: Box::new(obj),
                polarity: true,
                confidence: 0.95,
            }
        }
        ConceptExpr::And(items) => ThoughtNode::Sequence(
            items
                .iter()
                .map(|i| {
                    unfold_concept_expr_inner(
                        i,
                        lang,
                        listener,
                        resolver,
                        depth + 1,
                        max_depth,
                        visiting,
                    )
                })
                .collect(),
        ),
        ConceptExpr::Not(inner) => ThoughtNode::Proposition {
            predicate: ConceptId(0),
            predicate_label: "not".to_string(),
            subject: Box::new(ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.0,
                gap: Some("condition".to_string()),
            }),
            object: Box::new(unfold_concept_expr_inner(
                inner,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            polarity: false,
            confidence: 1.0,
        },
        ConceptExpr::Cmp { op, left, right } => ThoughtNode::Proposition {
            predicate: ConceptId(0),
            predicate_label: op.as_str().to_string(),
            subject: Box::new(unfold_concept_expr_inner(
                left,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            object: Box::new(unfold_concept_expr_inner(
                right,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            )),
            polarity: true,
            confidence: 1.0,
        },
    }
}

/// Recursively unfolds a single `ConceptId` for `listener` in `lang`, bounded by `max_depth`
/// and guarded against definition cycles. Never leaks raw internal concept IDs.
pub fn unfold_concept_for_listener(
    concept: ConceptId,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> ThoughtNode {
    let mut visiting = HashSet::new();
    unfold_concept_inner(concept, lang, listener, resolver, 0, max_depth, &mut visiting)
}

fn unfold_concept_inner(
    concept: ConceptId,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    depth: usize,
    max_depth: usize,
    visiting: &mut HashSet<ConceptId>,
) -> ThoughtNode {
    if let Some(surface) = resolver.listener_known_surface(concept, lang, listener) {
        let clean = surface.trim();
        if !clean.is_empty() && !is_raw_unnamed_id_surface(clean) {
            return ThoughtNode::NamedConcept {
                id: concept,
                surface: clean.to_string(),
            };
        }
    }

    if depth >= max_depth || !visiting.insert(concept) {
        let fallback_gap = resolver
            .concept_definition(concept, lang)
            .and_then(|d| d.fallback_descriptor)
            .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s))
            .unwrap_or_else(|| "unnamed concept".to_string());
        return ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.75,
            gap: Some(fallback_gap),
        };
    }

    let result = if let Some(program) = resolver.concept_program(concept) {
        let body_node = unfold_concept_expr_inner(
            &program.body,
            lang,
            listener,
            resolver,
            depth + 1,
            max_depth,
            visiting,
        );
        ThoughtNode::Unfold {
            id: concept,
            level: program.abstraction_level.max(1),
            args: Vec::new(),
            children: vec![body_node],
        }
    } else if let Some(def) = resolver.concept_definition(concept, lang) {
        let args: Vec<ThoughtNode> = def
            .args
            .into_iter()
            .map(|a| {
                unfold_concept_inner(a, lang, listener, resolver, depth + 1, max_depth, visiting)
            })
            .collect();
        let mut children = Vec::new();
        for step_id in def.component_steps {
            children.push(unfold_concept_inner(
                step_id,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            ));
        }
        for (pred_id, pred_label, target_id) in def.definitional_relations {
            let clean_pred = if is_raw_unnamed_id_surface(&pred_label) {
                "relates to".to_string()
            } else {
                pred_label.trim().to_string()
            };
            let subj = ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.0,
                gap: def
                    .fallback_descriptor
                    .as_deref()
                    .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s))
                    .map(str::to_string),
            };
            let obj = unfold_concept_inner(
                target_id,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
                visiting,
            );
            children.push(ThoughtNode::Proposition {
                predicate: pred_id,
                predicate_label: clean_pred,
                subject: Box::new(subj),
                object: Box::new(obj),
                polarity: true,
                confidence: 0.9,
            });
        }
        if !children.is_empty() || !args.is_empty() {
            ThoughtNode::Unfold {
                id: concept,
                level: def.abstraction_level.max(1),
                args,
                children,
            }
        } else {
            let desc = def
                .fallback_descriptor
                .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s))
                .unwrap_or_else(|| "unnamed concept".to_string());
            ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.7,
                gap: Some(desc),
            }
        }
    } else {
        ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.8,
            gap: Some("unnamed concept".to_string()),
        }
    };

    visiting.remove(&concept);
    result
}

/// Recursively unfolds every node in `ir` for `ir.listener_id` and `ir.target_lang`.
/// Strips any raw internal ID entries from `verbatim_spans`.
pub fn unfold_for_listener(
    ir: &ThoughtIR,
    resolver: &dyn ConceptUnfoldResolver,
    max_depth: usize,
) -> ThoughtIR {
    let nodes = ir
        .nodes
        .iter()
        .map(|n| unfold_node_inner(n, &ir.target_lang, ir.listener_id, resolver, 0, max_depth))
        .collect();
    let verbatim_spans = ir
        .verbatim_spans
        .iter()
        .filter(|s| !s.trim().is_empty() && !is_raw_unnamed_id_surface(s) && !contains_raw_unnamed_id_token(s))
        .cloned()
        .collect();
    ThoughtIR {
        schema_version: ir.schema_version,
        speech_act: ir.speech_act,
        target_lang: ir.target_lang.clone(),
        listener_id: ir.listener_id,
        nodes,
        verbatim_spans,
        affect_tone_hint: ir.affect_tone_hint.clone(),
        expected_polarity: ir.expected_polarity,
        epoch: ir.epoch,
    }
}

fn unfold_node_inner(
    node: &ThoughtNode,
    lang: &LanguageTag,
    listener: Option<ConceptId>,
    resolver: &dyn ConceptUnfoldResolver,
    depth: usize,
    max_depth: usize,
) -> ThoughtNode {
    match node {
        ThoughtNode::NamedConcept { id, surface } => {
            if !is_raw_unnamed_id_surface(surface)
                && (id.0 == 0 || resolver.listener_known_surface(*id, lang, listener).is_some())
            {
                ThoughtNode::NamedConcept {
                    id: *id,
                    surface: surface.trim().to_string(),
                }
            } else {
                let mut visiting = HashSet::new();
                unfold_concept_inner(*id, lang, listener, resolver, depth, max_depth, &mut visiting)
            }
        }
        ThoughtNode::Unfold {
            id,
            level,
            args,
            children,
        } => {
            let unfolded_args: Vec<ThoughtNode> = args
                .iter()
                .map(|a| unfold_node_inner(a, lang, listener, resolver, depth + 1, max_depth))
                .collect();
            if let Some(surface) = resolver.listener_known_surface(*id, lang, listener) {
                let clean = surface.trim();
                if !clean.is_empty() && !is_raw_unnamed_id_surface(clean) {
                    if unfolded_args.is_empty() {
                        return ThoughtNode::NamedConcept {
                            id: *id,
                            surface: clean.to_string(),
                        };
                    }
                    return ThoughtNode::Unfold {
                        id: *id,
                        level: 0,
                        args: unfolded_args,
                        children: vec![ThoughtNode::NamedConcept {
                            id: *id,
                            surface: clean.to_string(),
                        }],
                    };
                }
            }
            ThoughtNode::Unfold {
                id: *id,
                level: *level,
                args: unfolded_args,
                children: children
                    .iter()
                    .map(|c| unfold_node_inner(c, lang, listener, resolver, depth + 1, max_depth))
                    .collect(),
            }
        }
        ThoughtNode::Proposition {
            predicate,
            predicate_label,
            subject,
            object,
            polarity,
            confidence,
        } => {
            let clean_pred = if is_raw_unnamed_id_surface(predicate_label) {
                resolver
                    .listener_known_surface(*predicate, lang, listener)
                    .filter(|s| !is_raw_unnamed_id_surface(s))
                    .unwrap_or_else(|| "relates to".to_string())
            } else {
                predicate_label.trim().to_string()
            };
            ThoughtNode::Proposition {
                predicate: *predicate,
                predicate_label: clean_pred,
                subject: Box::new(unfold_node_inner(
                    subject,
                    lang,
                    listener,
                    resolver,
                    depth + 1,
                    max_depth,
                )),
                object: Box::new(unfold_node_inner(
                    object,
                    lang,
                    listener,
                    resolver,
                    depth + 1,
                    max_depth,
                )),
                polarity: *polarity,
                confidence: *confidence,
            }
        }
        ThoughtNode::Sequence(items) => ThoughtNode::Sequence(
            items
                .iter()
                .map(|i| unfold_node_inner(i, lang, listener, resolver, depth + 1, max_depth))
                .collect(),
        ),
        ThoughtNode::Causal { cause, effect } => ThoughtNode::Causal {
            cause: Box::new(unfold_node_inner(
                cause,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
            effect: Box::new(unfold_node_inner(
                effect,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
        },
        ThoughtNode::Contrast { left, right } => ThoughtNode::Contrast {
            left: Box::new(unfold_node_inner(
                left,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
            right: Box::new(unfold_node_inner(
                right,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
        },
        ThoughtNode::Conditional { cond, then_branch } => ThoughtNode::Conditional {
            cond: Box::new(unfold_node_inner(
                cond,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
            then_branch: Box::new(unfold_node_inner(
                then_branch,
                lang,
                listener,
                resolver,
                depth + 1,
                max_depth,
            )),
        },
        ThoughtNode::EpistemicState {
            known,
            uncertainty,
            gap,
        } => {
            let clean_gap = gap
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| {
                    if is_raw_unnamed_id_surface(s) {
                        "unnamed concept".to_string()
                    } else {
                        s.to_string()
                    }
                });
            ThoughtNode::EpistemicState {
                known: *known,
                uncertainty: *uncertainty,
                gap: clean_gap,
            }
        }
        ThoughtNode::CodeEdit {
            lang,
            file_path,
            symbol,
            op,
            contract,
            local_context,
            verbatim_identifiers,
        } => {
            let scrub = |s: &str| {
                let t = s.trim();
                if is_raw_unnamed_id_surface(t) || contains_raw_unnamed_id_token(t) {
                    "unnamed symbol".to_string()
                } else {
                    t.to_string()
                }
            };
            ThoughtNode::CodeEdit {
                lang: lang.trim().to_string(),
                file_path: file_path.trim().to_string(),
                symbol: scrub(symbol),
                op: op.trim().to_string(),
                contract: scrub(contract),
                local_context: scrub(local_context),
                verbatim_identifiers: verbatim_identifiers
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| {
                        !s.is_empty()
                            && !is_raw_unnamed_id_surface(s)
                            && !contains_raw_unnamed_id_token(s)
                    })
                    .map(str::to_string)
                    .collect(),
            }
        }
    }
}

/// Detects empty strings or raw internal concept/abstraction IDs such as `C123`, `#L1`, `#42`,
/// or `[vision:C123]`.
pub fn is_raw_unnamed_id_surface(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    if let Some(rest) = t.strip_prefix('C') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    if let Some(rest) = t.strip_prefix("#L").or_else(|| t.strip_prefix("#l")) {
        if !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'_' || b.is_ascii_lowercase())
        {
            return true;
        }
    }
    if let Some(rest) = t.strip_prefix('#') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    if t.starts_with('[') && t.ends_with(']') {
        if let Some((_, rhs)) = t[1..t.len() - 1].rsplit_once(':') {
            if is_raw_unnamed_id_surface(rhs) {
                return true;
            }
        }
    }
    false
}

fn contains_raw_unnamed_id_token(s: &str) -> bool {
    s.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '"' | ',' | ';' | ':'))
        .filter(|tok| !tok.is_empty())
        .any(|tok| {
            if let Some(rest) = tok.strip_prefix('C') {
                return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
            }
            if let Some(rest) = tok.strip_prefix("#L").or_else(|| tok.strip_prefix("#l")) {
                return !rest.is_empty()
                    && rest.bytes().next().is_some_and(|b| b.is_ascii_digit());
            }
            if let Some(rest) = tok.strip_prefix('#') {
                return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
            }
            if tok.starts_with('[') && tok.ends_with(']') {
                return is_raw_unnamed_id_surface(tok);
            }
            false
        })
}

fn sanitize_surface_for_sexpr(s: &str) -> String {
    let trimmed = s.trim();
    if is_raw_unnamed_id_surface(trimmed) {
        "unnamed concept".to_string()
    } else {
        trimmed.to_string()
    }
}

fn write_quoted_sexpr(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_unique_ci(out: &mut Vec<String>, candidate: &str) {
    if !out.iter().any(|e| e.eq_ignore_ascii_case(candidate)) {
        out.push(candidate.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockResolver {
        known: HashMap<(Option<ConceptId>, ConceptId), String>,
        defs: HashMap<ConceptId, ConceptUnfoldDefinition>,
    }

    impl ConceptUnfoldResolver for MockResolver {
        fn listener_known_surface(
            &self,
            concept: ConceptId,
            _lang: &LanguageTag,
            listener: Option<ConceptId>,
        ) -> Option<String> {
            self.known
                .get(&(listener, concept))
                .or_else(|| self.known.get(&(None, concept)))
                .cloned()
        }

        fn concept_definition(
            &self,
            concept: ConceptId,
            _lang: &LanguageTag,
        ) -> Option<ConceptUnfoldDefinition> {
            self.defs.get(&concept).cloned()
        }
    }

    #[test]
    fn m125_1_thought_ir_json_and_cbor_roundtrip_and_serde_defaults() {
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::ExplainCause,
            target_lang: LanguageTag::en(),
            listener_id: Some(ConceptId(99)),
            nodes: vec![
                ThoughtNode::Causal {
                    cause: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(1),
                        surface: "rain".to_string(),
                    }),
                    effect: Box::new(ThoughtNode::Proposition {
                        predicate: ConceptId(2),
                        predicate_label: "makes".to_string(),
                        subject: Box::new(ThoughtNode::NamedConcept {
                            id: ConceptId(3),
                            surface: "ground".to_string(),
                        }),
                        object: Box::new(ThoughtNode::NamedConcept {
                            id: ConceptId(4),
                            surface: "wet".to_string(),
                        }),
                        polarity: true,
                        confidence: 0.92,
                    }),
                },
                ThoughtNode::Contrast {
                    left: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(5),
                        surface: "sun".to_string(),
                    }),
                    right: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(6),
                        surface: "cloud".to_string(),
                    }),
                },
                ThoughtNode::Conditional {
                    cond: Box::new(ThoughtNode::EpistemicState {
                        known: true,
                        uncertainty: 0.1,
                        gap: None,
                    }),
                    then_branch: Box::new(ThoughtNode::Sequence(vec![ThoughtNode::NamedConcept {
                        id: ConceptId(7),
                        surface: "umbrella".to_string(),
                    }])),
                },
            ],
            verbatim_spans: vec!["rain".to_string(), "ground".to_string()],
            affect_tone_hint: AffectToneHint {
                valence: 0.25,
                arousal: 0.35,
                certainty: 0.9,
                tone: "analytical".to_string(),
            },
            expected_polarity: Some(true),
            epoch: 42,
        };

        assert!(!ir.has_raw_unnamed_id_leak());
        let sexpr = ir.to_sexpr();
        assert!(sexpr.contains("(thought :v 1 :act explain-cause :lang \"en\""));
        assert!(sexpr.contains("(causal :cause \"rain\""));
        assert!(!sexpr.contains("C1"));

        let json = ir.to_json().unwrap();
        let from_json = ThoughtIR::from_json(&json).unwrap();
        assert_eq!(ir, from_json);

        let mut cbor = Vec::new();
        ciborium::into_writer(&ir, &mut cbor).unwrap();
        let from_cbor: ThoughtIR = ciborium::from_reader(&cbor[..]).unwrap();
        assert_eq!(ir, from_cbor);

        // Minimal JSON with omitted optional fields must deserialize with defaults.
        let minimal: ThoughtIR = serde_json::from_str("{}").unwrap();
        assert_eq!(minimal.schema_version, THOUGHT_IR_SCHEMA_VERSION);
        assert_eq!(minimal.speech_act, ThoughtSpeechAct::Assert);
        assert_eq!(minimal.target_lang, LanguageTag::en());
        assert!(minimal.nodes.is_empty());
    }

    #[test]
    fn m125_1_unfold_for_listener_cycle_and_depth_guard_zero_raw_id_leaks() {
        let mut defs = HashMap::new();
        // Cycle: 10 -> 11 -> 10
        defs.insert(
            ConceptId(10),
            ConceptUnfoldDefinition {
                abstraction_level: 2,
                component_steps: vec![ConceptId(11)],
                fallback_descriptor: Some("cycle step".to_string()),
                ..Default::default()
            },
        );
        defs.insert(
            ConceptId(11),
            ConceptUnfoldDefinition {
                abstraction_level: 1,
                component_steps: vec![ConceptId(10)],
                fallback_descriptor: Some("nested step".to_string()),
                ..Default::default()
            },
        );
        // Deep chain > max_depth
        for id in 20..32u32 {
            defs.insert(
                ConceptId(id),
                ConceptUnfoldDefinition {
                    abstraction_level: 1,
                    component_steps: vec![ConceptId(id + 1)],
                    fallback_descriptor: Some("deep action".to_string()),
                    ..Default::default()
                },
            );
        }
        let resolver = MockResolver {
            known: HashMap::new(),
            defs,
        };

        let cyc_node =
            unfold_concept_for_listener(ConceptId(10), &LanguageTag::en(), None, &resolver, 8);
        let deep_node =
            unfold_concept_for_listener(ConceptId(20), &LanguageTag::en(), None, &resolver, 4);
        let ir = ThoughtIR {
            nodes: vec![cyc_node, deep_node],
            verbatim_spans: vec!["C123".to_string(), "#L2_a".to_string(), "grasp".to_string()],
            ..Default::default()
        };
        let unfolded = unfold_for_listener(&ir, &resolver, DEFAULT_UNFOLD_MAX_DEPTH);
        assert!(!unfolded.has_raw_unnamed_id_leak());
        assert_eq!(unfolded.verbatim_spans, vec!["grasp".to_string()]);
        assert!(!unfolded.to_sexpr().contains("C10"));
        assert!(!unfolded.to_sexpr().contains("C20"));
        assert!(!unfolded.to_sexpr().contains("#L2"));
    }

    #[test]
    fn m125_1_raw_id_detector_catches_unnamed_formats() {
        assert!(is_raw_unnamed_id_surface(""));
        assert!(is_raw_unnamed_id_surface("C42"));
        assert!(is_raw_unnamed_id_surface("#L1_a"));
        assert!(is_raw_unnamed_id_surface("#99"));
        assert!(is_raw_unnamed_id_surface("[vision:C7]"));
        assert!(!is_raw_unnamed_id_surface("cat"));
        assert!(!is_raw_unnamed_id_surface("stack block"));
        assert!(!is_raw_unnamed_id_surface("Carbon"));
    }

    #[test]
    fn m128_1_unfolds_nested_l3_concept_program_with_zero_leaks_and_tom_compression() {
        use crate::{AbstractionStatus, ConceptExpr, ConceptProgram, ConceptType, ConceptValue};
        use crate::scientist::SkillUtilityStats;

        struct ProgResolver {
            known: HashMap<ConceptId, String>,
            progs: HashMap<ConceptId, ConceptProgram>,
        }
        impl ConceptUnfoldResolver for ProgResolver {
            fn listener_known_surface(
                &self,
                concept: ConceptId,
                _lang: &LanguageTag,
                _listener: Option<ConceptId>,
            ) -> Option<String> {
                self.known.get(&concept).cloned()
            }
            fn concept_definition(
                &self,
                _concept: ConceptId,
                _lang: &LanguageTag,
            ) -> Option<ConceptUnfoldDefinition> {
                None
            }
            fn concept_program(&self, concept: ConceptId) -> Option<&ConceptProgram> {
                self.progs.get(&concept)
            }
        }

        let op_fetch = ConceptId(1);
        let op_clean = ConceptId(2);
        let op_check = ConceptId(3);
        let op_recover = ConceptId(4);
        let l1 = ConceptId(10);
        let l2 = ConceptId(20);
        let l3 = ConceptId(30);

        let mut known = HashMap::new();
        known.insert(op_fetch, "fetch".to_string());
        known.insert(op_clean, "clean".to_string());
        known.insert(op_check, "valid".to_string());
        known.insert(op_recover, "retry".to_string());

        let mut progs = HashMap::new();
        let mk = |cid, lvl, body| ConceptProgram {
            concept_id: cid,
            name_hint: String::new(),
            arity: 1,
            param_types: vec![ConceptType::Any],
            return_type: ConceptType::Any,
            preconditions: Vec::new(),
            body,
            abstraction_level: lvl,
            status: AbstractionStatus::Verified,
            mdl_gain: 1.0,
            support: 2,
            stats: SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        };
        progs.insert(
            l1,
            mk(
                l1,
                1,
                ConceptExpr::Seq(vec![
                    ConceptExpr::Call {
                        concept: op_fetch,
                        args: vec![],
                    },
                    ConceptExpr::Call {
                        concept: op_clean,
                        args: vec![],
                    },
                ]),
            ),
        );
        progs.insert(
            l2,
            mk(
                l2,
                2,
                ConceptExpr::If {
                    cond: Box::new(ConceptExpr::RelMatch {
                        predicate: op_check,
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    then_br: Box::new(ConceptExpr::Call {
                        concept: l1,
                        args: vec![],
                    }),
                    else_br: Box::new(ConceptExpr::Call {
                        concept: op_recover,
                        args: vec![],
                    }),
                },
            ),
        );
        let l3_prog = mk(
            l3,
            3,
            ConceptExpr::Fallback(vec![
                ConceptExpr::Map {
                    list: Box::new(ConceptExpr::Var(0)),
                    func: Box::new(ConceptExpr::Const(ConceptValue::Concept(l2))),
                },
                ConceptExpr::RepeatUntil {
                    cond: Box::new(ConceptExpr::RelMatch {
                        predicate: op_check,
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    body: Box::new(ConceptExpr::Call {
                        concept: op_recover,
                        args: vec![],
                    }),
                    max_iters: 3,
                },
            ]),
        );
        progs.insert(l3, l3_prog.clone());

        let lang = LanguageTag::en();
        let uninf_resolver = ProgResolver {
            known: known.clone(),
            progs: progs.clone(),
        };
        let uninf_node = unfold_concept_program_for_listener(&l3_prog, &lang, None, &uninf_resolver, 10);
        assert!(!uninf_node.has_raw_unnamed_id_leak());
        let uninf_count = uninf_node.node_count();
        assert!(uninf_count >= 10, "expected deep unfolding, got {uninf_count}");

        known.insert(l3, "safe batch pipeline".to_string());
        let inf_resolver = ProgResolver { known, progs };
        let inf_node = unfold_concept_program_for_listener(&l3_prog, &lang, None, &inf_resolver, 10);
        assert!(!inf_node.has_raw_unnamed_id_leak());
        let inf_count = inf_node.node_count();
        assert_eq!(inf_count, 1);
        let compression = 1.0 - (inf_count as f32 / uninf_count as f32);
        assert!(compression >= 0.5, "expected >= 50% ToM compression, got {compression}");
    }

    #[test]
    fn m134_0_code_edit_ir_json_cbor_roundtrip_and_zero_raw_id_leaks() {
        let ir = ThoughtIR {
            schema_version: THOUGHT_IR_SCHEMA_VERSION,
            speech_act: ThoughtSpeechAct::EmitCodeEdit,
            target_lang: LanguageTag::new("rust"),
            listener_id: None,
            nodes: vec![ThoughtNode::CodeEdit {
                lang: "rust".to_string(),
                file_path: "src/calc.rs".to_string(),
                symbol: "clamp_ratio".to_string(),
                op: "replace_boundary".to_string(),
                contract: "if denom == 0 { return 0; }".to_string(),
                local_context: "pub fn clamp_ratio(num: i32, denom: i32) -> i32".to_string(),
                verbatim_identifiers: vec![
                    "clamp_ratio".to_string(),
                    "num".to_string(),
                    "denom".to_string(),
                ],
            }],
            verbatim_spans: vec!["clamp_ratio".to_string(), "denom".to_string()],
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            epoch: 42,
        };

        assert_eq!(ir.node_count(), 1);
        assert_eq!(ir.speech_act.as_sexpr_tag(), "emit-code-edit");
        assert!(!ir.has_raw_unnamed_id_leak());

        let sexpr = ir.to_sexpr();
        assert!(sexpr.contains(":act emit-code-edit"), "sexpr={sexpr}");
        assert!(
            sexpr.contains("(code-edit :lang \"rust\" :file \"src/calc.rs\" :sym \"clamp_ratio\""),
            "sexpr={sexpr}"
        );
        assert!(sexpr.contains(":ids (\"clamp_ratio\" \"num\" \"denom\")"), "sexpr={sexpr}");

        let spans = ir.collect_grounding_spans();
        assert!(spans.contains(&"clamp_ratio".to_string()));
        assert!(spans.contains(&"num".to_string()));
        assert!(spans.contains(&"denom".to_string()));

        // JSON roundtrip
        let json = ir.to_json().expect("json encode");
        let from_json = ThoughtIR::from_json(&json).expect("json decode");
        assert_eq!(from_json, ir);

        // CBOR roundtrip
        let mut cbor_bytes = Vec::new();
        ciborium::into_writer(&ir, &mut cbor_bytes).expect("cbor encode");
        let from_cbor: ThoughtIR =
            ciborium::from_reader(cbor_bytes.as_slice()).expect("cbor decode");
        assert_eq!(from_cbor, ir);

        // Backwards-compatible serde defaults for omitted fields
        let minimal_json = r#"{"CodeEdit":{"symbol":"foo_bar"}}"#;
        let minimal_node: ThoughtNode =
            serde_json::from_str(minimal_json).expect("minimal CodeEdit decode");
        assert_eq!(minimal_node.node_count(), 1);
        assert!(!minimal_node.has_raw_unnamed_id_leak());

        // Raw unnamed ID leak detection
        let mut leaked_c123 = ir.clone();
        leaked_c123.nodes = vec![ThoughtNode::CodeEdit {
            lang: "rust".to_string(),
            file_path: "src/lib.rs".to_string(),
            symbol: "C123".to_string(),
            op: "edit".to_string(),
            contract: "fix".to_string(),
            local_context: String::new(),
            verbatim_identifiers: vec![],
        }];
        assert!(leaked_c123.has_raw_unnamed_id_leak());

        let mut leaked_hash = ir.clone();
        leaked_hash.nodes = vec![ThoughtNode::CodeEdit {
            lang: "rust".to_string(),
            file_path: "src/lib.rs".to_string(),
            symbol: "helper".to_string(),
            op: "edit".to_string(),
            contract: "replace #42 with guard".to_string(),
            local_context: String::new(),
            verbatim_identifiers: vec![],
        }];
        assert!(leaked_hash.has_raw_unnamed_id_leak());

        // Unfolding scrubs leaked raw IDs cleanly
        let resolver = MockResolver {
            known: HashMap::new(),
            defs: HashMap::new(),
        };
        let unfolded = unfold_for_listener(&leaked_c123, &resolver, 4);
        assert!(!unfolded.has_raw_unnamed_id_leak());
    }

    #[test]
    fn m138_speak_intent_v2_sexpr_strict_verbatim_and_code_compat() {
        let intent = SpeakIntent {
            schema_version: SPEAK_INTENT_SCHEMA_VERSION,
            act: SpeakAct::CompareDifference,
            link: DiscourseLink::Contrast,
            target_lang: LanguageTag::en(),
            register: SpeechRegister::Conversational,
            listener_id: None,
            nodes: vec![ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(1),
                    predicate_label: "é um(a)".to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(2),
                        surface: "cat".to_string(),
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(3),
                        surface: "feline".to_string(),
                    }),
                    polarity: true,
                    confidence: 0.9,
                }),
                right: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(1),
                    predicate_label: "is a".to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(4),
                        surface: "dog".to_string(),
                    }),
                    object: Box::new(ThoughtNode::NamedConcept {
                        id: ConceptId(5),
                        surface: "canine".to_string(),
                    }),
                    polarity: true,
                    confidence: 0.9,
                }),
            }],
            strict_verbatim: vec!["Eduardo".to_string()],
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: None,
            gap_kind: None,
            topic: None,
            epoch: 7,
            context: SpeakContext {
                user_cue: Some("Compare a cat and a dog.".to_string()),
                prev_spoken: vec!["Cats and dogs are both mammals.".to_string()],
            },
        };
        let sexpr = intent.to_sexpr();
        assert!(sexpr.starts_with("(speak :v 2 :act compare-difference :link contrast"));
        assert!(sexpr.contains(":pred \"is-a\""));
        assert!(!sexpr.contains("é um(a)"));
        assert!(sexpr.contains(":strict-verbatim (\"Eduardo\")"));
        assert!(!intent.has_raw_unnamed_id_leak());
        let ctx = intent.context.to_ctx_prefix().expect("ctx prefix");
        assert!(ctx.contains("user: \"Compare a cat and a dog.\""));
        assert!(ctx.contains("prev: \"Cats and dogs are both mammals.\""));

        // Strict-verbatim rejects ordinary nouns, keeps proper names/numbers/code/nonces.
        assert!(!is_strict_verbatim_candidate("water"));
        assert!(!is_strict_verbatim_candidate("liquid"));
        assert!(is_strict_verbatim_candidate("Eduardo"));
        assert!(is_strict_verbatim_candidate("glorpvex"));
        assert!(is_strict_verbatim_candidate("foo_bar"));
        assert!(is_strict_verbatim_candidate("42"));

        // Honest affect mood label uses public snapshot only.
        let mut snap = AffectSnapshot::default();
        assert_eq!(honest_affect_mood_label(&snap), "calm");
        snap.pain = 0.6;
        assert_eq!(honest_affect_mood_label(&snap), "strained");
        snap.pain = 0.0;
        snap.fatigue = 0.7;
        assert_eq!(honest_affect_mood_label(&snap), "fatigued");
        snap.fatigue = 0.0;
        snap.joy = 0.8;
        snap.valence = 0.6;
        assert_eq!(honest_affect_mood_label(&snap), "positive");

        // EmitCodeEdit preserves M134 (thought :v 1 :act emit-code-edit ...) format.
        let code_intent = SpeakIntent {
            act: SpeakAct::EmitCodeEdit,
            register: SpeechRegister::Technical,
            nodes: vec![ThoughtNode::CodeEdit {
                lang: "rust".to_string(),
                file_path: "src/lib.rs".to_string(),
                symbol: "add".to_string(),
                op: "edit".to_string(),
                contract: "sum".to_string(),
                local_context: String::new(),
                verbatim_identifiers: vec!["add".to_string()],
            }],
            ..SpeakIntent::default()
        };
        assert!(code_intent.to_sexpr().starts_with("(thought :v 1 :act emit-code-edit"));

        // TurnSpeechPlan keeps ThinkMore private and exposes only Speak intents.
        let plan = TurnSpeechPlan {
            steps: vec![
                ThoughtStepAction::ThinkMore {
                    focus_concepts: vec![ConceptId(2)],
                    sketch_accepted: false,
                },
                ThoughtStepAction::Speak(intent),
                ThoughtStepAction::Yield,
            ],
        };
        assert_eq!(plan.speak_count(), 1);
        assert!(!plan.has_raw_unnamed_id_leak());
    }
}
