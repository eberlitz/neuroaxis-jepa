//! System-2 Explicit Declarative Grammar Rule Store (`M42`, `R-070..R-071`).
//!
//! Models Ullman's Declarative/Procedural model (`R-070`) and DeKeyser's Skill Acquisition
//! Theory (`R-071`): explicit morphosyntactic rules (case markers, preposition case government,
//! word-order templates, relation/negation schemas, contractions, and question cues) are learned
//! declaratively in System 2, rehearsed across spaced epochs (`R-051`), guarded by epistemic
//! entrenchment (`R-049`), and only eligible for extensive-sleep backprop distillation into
//! Plane-1 encoders and neural decoders once entrenched.
//!
//! Strictly zero hardcoded German rules: German *Dativ*/*Akkusativ*/*Nominativ* rules are
//! learned purely at runtime through explicit System-2 teaching or paired-example induction.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use neuroaxis_core::{LanguageTag, SemanticRelationKind, stable_hash, tokenize_words};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;

/// Declarative abstract nominal cue bundle: `(suffixes, stems, concrete_exceptions)` (`M137`).
pub type AbstractNominalCues = (Vec<String>, Vec<String>, Vec<String>);

/// Grammatical case tag for morphosyntactic rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GrammaticalCase {
    Nominative,
    Accusative,
    Dative,
    Genitive,
    Oblique,
    Unspecified,
}

impl GrammaticalCase {
    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nom" | "nominative" | "nominativ" => Some(Self::Nominative),
            "acc" | "akk" | "accusative" | "akkusativ" => Some(Self::Accusative),
            "dat" | "dative" | "dativ" => Some(Self::Dative),
            "gen" | "genitive" | "genitiv" => Some(Self::Genitive),
            "obl" | "oblique" => Some(Self::Oblique),
            "unspecified" | "any" => Some(Self::Unspecified),
            _ => None,
        }
    }
}

/// Thematic / semantic clause role assigned by System-2 grammar rules and distilled into Plane 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThematicRole {
    Agent,
    Patient,
    Recipient,
    Location,
    Instrument,
    Modifier,
    Topic,
}

impl ThematicRole {
    /// Fixed ordering of the 5 core distilled thematic roles for neural classification.
    pub const CORE_ROLES: [Self; 5] = [
        Self::Agent,
        Self::Patient,
        Self::Recipient,
        Self::Location,
        Self::Instrument,
    ];

    pub fn core_index(self) -> Option<usize> {
        match self {
            Self::Agent => Some(0),
            Self::Patient => Some(1),
            Self::Recipient => Some(2),
            Self::Location => Some(3),
            Self::Instrument => Some(4),
            Self::Modifier | Self::Topic => None,
        }
    }

    pub fn from_core_index(idx: usize) -> Self {
        Self::CORE_ROLES
            .get(idx)
            .copied()
            .unwrap_or(Self::Agent)
    }

    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "agent" | "subject" | "subj" | "nominative" => Some(Self::Agent),
            "patient" | "object" | "obj" | "direct_object" | "accusative" => Some(Self::Patient),
            "recipient" | "beneficiary" | "indirect_object" | "dative" => Some(Self::Recipient),
            "location" | "loc" | "place" | "goal" => Some(Self::Location),
            "instrument" | "inst" | "tool" | "means" => Some(Self::Instrument),
            "modifier" | "mod" => Some(Self::Modifier),
            "topic" => Some(Self::Topic),
            _ => None,
        }
    }
}

/// Antecedent category class for declarative anaphoric [`GrammarRuleKind::PronounRule`] (`M65`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PronounReferentClass {
    /// Prefers `last_person`, falling back to `last_entity` (e.g. EN `he`/`she`).
    Person,
    /// Prefers non-person `last_entity` or `last_object`/`last_location` (e.g. EN `it`, PT `isso`).
    EntityOrObject,
    /// Prefers `last_entity`, then `last_person`, then `last_object` (e.g. PT `ele`/`ela`).
    PersonOrEntity,
    /// Resolves to `last_plural_agents` when populated, else `last_entity` (e.g. EN `they`, PT `eles`).
    PluralAgents,
    /// First-person deictic pronoun bound to the active dialogue speaker (`I`, `eu`, `yo`, `ich`, `M97`).
    FirstPersonSpeaker,
    /// Second-person deictic pronoun bound to `SelfModel` (`you`, `você`, `tú`, `du`, `M97`).
    SecondPersonSelf,
}

impl PronounReferentClass {
    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "person" | "animate" | "living" => Some(Self::Person),
            "object" | "thing" | "entity_or_object" | "neuter" => Some(Self::EntityOrObject),
            "entity" | "person_or_entity" | "any" => Some(Self::PersonOrEntity),
            "plural" | "plural_agents" | "group" => Some(Self::PluralAgents),
            "speaker" | "first_person" | "first_person_speaker" => Some(Self::FirstPersonSpeaker),
            "self" | "second_person" | "second_person_self" => Some(Self::SecondPersonSelf),
            _ => None,
        }
    }
}

/// Kind of explicit System-2 declarative grammar rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrammarRuleKind {
    CaseMarkerRole {
        marker: String,
        case_tag: GrammaticalCase,
        role: ThematicRole,
        requires_following_noun: bool,
    },
    PrepositionCaseRule {
        preposition: String,
        governs_case: GrammaticalCase,
        role: ThematicRole,
    },
    WordOrderTemplate {
        role_sequence: Vec<ThematicRole>,
        verb_position: Option<usize>,
    },
    RelationPatternRule {
        pattern_tokens: Vec<String>,
        relation: SemanticRelationKind,
        negated: bool,
    },
    ContractionRule {
        surface: String,
        expansion: String,
    },
    QuestionSchemaRule {
        cue_tokens: Vec<String>,
        intent: String,
    },
    /// Declarative clause-splitting connective (e.g. `", because "`, `", porque "`; `M65`).
    ClauseConnectiveRule {
        connective: String,
    },
    /// Declarative anaphoric pronoun resolution rule (`M65`).
    PronounRule {
        surface: String,
        referent_class: PronounReferentClass,
        plural: bool,
    },
    /// Declarative coordinating conjunction used when joining plural antecedents (`M65`).
    ConjunctionRule {
        surface: String,
    },
    /// Declarative dummy/expletive copula guard preventing non-anaphoric pronoun rewrites (`M65`).
    DummyCopulaRule {
        pronoun: String,
        copula: String,
        determiner: Option<String>,
        inverted_question: bool,
    },
    /// Declarative leading determiner / article stripped before nominal head lookup (`M65`).
    DeterminerRule {
        surface: String,
    },
    /// Declarative negation cue blocking positive relation induction (`M65`).
    NegationCueRule {
        surface: String,
    },
    /// Statistically discovered productive morphological suffix synced from `LanguageSelfLearner` (`M65`).
    MorphologySuffixRule {
        suffix: String,
    },
    /// Noun-adjective linear order for compositional noun phrases (`true` e.g. Portuguese/Spanish,
    /// `false` e.g. English/German).
    NounModifierOrderRule {
        post_nominal: bool,
    },
    /// Parameterized surface status/diagnostic template keyed by `key` (e.g. `"recalling"`,
    /// `"contradiction_updated"`).
    StatusPhraseRule {
        key: String,
        template: String,
    },
    /// Declarative pragmatic phrase cue (`"social_greeting"`, `"wellbeing_query"`,
    /// `"followup_elaborate"`) retiring hardcoded 4-language greeting/followup tables (`M124-7`).
    PragmaticCueRule {
        phrase: String,
        intent: String,
    },
    /// Cross-lingual derivational suffix bridge seeded via `GrammarRuleStore` (`M140-4`),
    /// retiring hardcoded Indo-European arrays from `neuroaxis-memory`.
    CrossLingualSuffixBridgeRule {
        src_suffix: String,
        dst_suffix: String,
    },
    /// Declarative / learned abstract nominal cues (suffixes, optional bootstrap stems, and
    /// concrete exceptions) retiring hardcoded EN/PT arrays from `frame_learner.rs` (`M137`).
    AbstractNominalCueRule {
        suffixes: Vec<String>,
        stems: Vec<String>,
        concrete_exceptions: Vec<String>,
    },
}

/// Gate controlling when an explicit System-2 rule or belief revision is entrenched enough
/// for extensive-sleep backprop distillation (`R-049`, `R-051`, `R-071`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSleepGateConfig {
    pub min_rehearsals: u32,
    pub min_stability: f32,
    pub min_entrenchment: f32,
    pub min_spacing_gap: u64,
}

impl Default for DeepSleepGateConfig {
    fn default() -> Self {
        Self {
            min_rehearsals: 3,
            min_stability: 2.0,
            min_entrenchment: 0.65,
            min_spacing_gap: 2,
        }
    }
}

/// One explicit declarative rule held in System-2 memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeGrammarRule {
    pub id: String,
    pub lang: LanguageTag,
    pub kind: GrammarRuleKind,
    pub confidence: f32,
    pub created_epoch: u64,
    pub last_exercised_epoch: u64,
    pub spaced_rehearsals: u32,
    pub stability: f32,
    pub entrenchment: f32,
    pub correct_applications: u32,
    pub contradictions: u32,
    pub distilled_epoch: Option<u64>,
    pub retracted: bool,
}

impl DeclarativeGrammarRule {
    pub fn new(id: String, lang: LanguageTag, kind: GrammarRuleKind, epoch: u64) -> Self {
        Self {
            id,
            lang,
            kind,
            confidence: 0.72,
            created_epoch: epoch,
            last_exercised_epoch: epoch,
            spaced_rehearsals: 1,
            stability: 1.0,
            entrenchment: 0.42,
            correct_applications: 1,
            contradictions: 0,
            distilled_epoch: None,
            retracted: false,
        }
    }

    /// Records a rule application/rehearsal, growing spaced-repetition stability (`R-051`)
    /// only when spaced across epochs (`gap >= min_spacing_gap`).
    pub fn exercise(&mut self, epoch: u64, success: bool, min_spacing_gap: u64) {
        if self.retracted {
            return;
        }
        let gap = epoch.saturating_sub(self.last_exercised_epoch);
        if success {
            self.correct_applications = self.correct_applications.saturating_add(1);
            if gap >= min_spacing_gap {
                self.spaced_rehearsals = self.spaced_rehearsals.saturating_add(1);
                let boost = 0.65 + 0.15 * (gap.min(10) as f32).ln_1p();
                self.stability = (self.stability + boost).min(30.0);
                self.last_exercised_epoch = epoch;
            }
            self.confidence = (self.confidence + 0.04).min(0.99);
        } else {
            self.contradictions = self.contradictions.saturating_add(1);
            self.confidence = (self.confidence - 0.12).max(0.05);
            self.stability = (self.stability * 0.85).max(0.5);
        }
        let total = (self.correct_applications + self.contradictions).max(1) as f32;
        let precision = self.correct_applications as f32 / total;
        let stab_term = (self.stability / 4.0).clamp(0.0, 1.0);
        let reh_term = (self.spaced_rehearsals as f32 / 4.0).clamp(0.0, 1.0);
        self.entrenchment = (0.40 * precision + 0.35 * stab_term + 0.25 * reh_term).clamp(0.0, 1.0);
    }

    /// Returns `true` iff this rule passes the entrenchment & spaced-repetition gate for
    /// extensive-sleep backprop distillation (`R-049`, `R-051`, `R-071`).
    pub fn is_ready_for_deep_sleep(&self, cfg: &DeepSleepGateConfig) -> bool {
        !self.retracted
            && self.spaced_rehearsals >= cfg.min_rehearsals
            && self.stability >= cfg.min_stability
            && self.entrenchment >= cfg.min_entrenchment
    }
}

/// One resolved noun/constituent role binding produced by System-2 [`GrammarRuleStore`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarParseBinding {
    pub surface: String,
    pub token_index: usize,
    pub case_tag: GrammaticalCase,
    pub role: ThematicRole,
    pub rule_id: String,
}

/// Result of System-2 deliberate morphosyntactic parsing on a clause.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarParseResult {
    pub lang: LanguageTag,
    pub bindings: Vec<GrammarParseBinding>,
    pub agent: Option<String>,
    pub patient: Option<String>,
    pub recipient: Option<String>,
    pub location: Option<String>,
    pub instrument: Option<String>,
    pub applied_rule_ids: Vec<String>,
}

/// Queued AGM belief revision / unlearning task waiting to propagate through deep sleep (`M36`+`M42`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefRevisionTask {
    pub id: String,
    pub subject_text: String,
    pub retracted_target_vec: Vec<f32>,
    pub revised_target_vec: Vec<f32>,
    pub retracted_intent_idx: usize,
    pub revised_intent_idx: usize,
    pub spaced_rehearsals: u32,
    pub stability: f32,
    pub entrenchment: f32,
    pub last_exercised_epoch: u64,
    pub distilled: bool,
}

impl BeliefRevisionTask {
    pub fn exercise(&mut self, epoch: u64, min_spacing_gap: u64) {
        if epoch.saturating_sub(self.last_exercised_epoch) >= min_spacing_gap
            || self.spaced_rehearsals == 0
        {
            self.spaced_rehearsals = self.spaced_rehearsals.saturating_add(1);
            self.stability = (self.stability + 0.80).min(30.0);
            self.last_exercised_epoch = epoch;
            self.entrenchment =
                (0.45 + 0.30 * (self.stability / 3.0).min(1.0) + 0.25 * (self.spaced_rehearsals as f32 / 3.0).min(1.0))
                    .clamp(0.0, 1.0);
        }
    }

    pub fn is_ready_for_deep_sleep(&self, cfg: &DeepSleepGateConfig) -> bool {
        !self.distilled
            && self.spaced_rehearsals >= cfg.min_rehearsals
            && self.stability >= cfg.min_stability
            && self.entrenchment >= cfg.min_entrenchment
    }
}

/// Explicit System-2 Declarative Grammar Rule Store (`M42`, `M65`).
///
/// Contains ZERO hardcoded L3 (German/Spanish/etc.) rules; EN/PT defaults are loaded strictly as
/// declarative data via [`GrammarRuleStore::with_seeded_en_pt_defaults`], retiring `4/4` (`100%`)
/// of the former hardcoded surface tables in `discourse.rs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GrammarRuleStore {
    rules: Vec<DeclarativeGrammarRule>,
    belief_revisions: Vec<BeliefRevisionTask>,
    retired_surface_tables: usize,
    total_surface_tables: usize,
}

impl GrammarRuleStore {
    /// Creates a completely empty rule store (0 rules — used to verify zero hardcoded EN/PT/L3 rules).
    pub fn new_empty() -> Self {
        Self {
            rules: Vec::new(),
            belief_revisions: Vec::new(),
            retired_surface_tables: 4,
            total_surface_tables: 4,
        }
    }

    /// Creates a store seeded with declarative EN/PT contractions, positive & negated relation
    /// patterns, clause connectives, pronouns, conjunctions, dummy copulas, determiners, negation
    /// cues, and question schemas (retiring 4/4 = 100% of former hardcoded surface tables in
    /// `discourse.rs`). Contains ZERO German/Spanish/L3 rules.
    pub fn with_seeded_en_pt_defaults() -> Self {
        let mut store = Self::new_empty();
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let en_contractions = [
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
        for (surf, exp) in en_contractions {
            store.add_seeded_rule(
                en.clone(),
                GrammarRuleKind::ContractionRule {
                    surface: surf.to_string(),
                    expansion: exp.to_string(),
                },
            );
        }

        let pt_contractions = [
            ("pra", "para"),
            ("tá", "está"),
            ("ta", "está"),
            ("vc", "você"),
            ("d'água", "de água"),
        ];
        for (surf, exp) in pt_contractions {
            store.add_seeded_rule(
                pt.clone(),
                GrammarRuleKind::ContractionRule {
                    surface: surf.to_string(),
                    expansion: exp.to_string(),
                },
            );
        }

        let pos_patterns: &[(&LanguageTag, &[&str], SemanticRelationKind)] = &[
            (
                &en,
                &[
                    "is located in",
                    "is in",
                    "lives in",
                    "is on",
                    "rests on",
                    "is under",
                    "is behind",
                    "is inside",
                    "is left of",
                    "is right of",
                    "is near",
                ],
                SemanticRelationKind::LocatedIn,
            ),
            (
                &pt,
                &[
                    "fica em",
                    "está em",
                    "esta em",
                    "está sobre",
                    "esta sobre",
                    "está atrás de",
                    "esta atras de",
                    "está dentro de",
                    "esta dentro de",
                ],
                SemanticRelationKind::LocatedIn,
            ),
            (&en, &["is part of", "belongs to"], SemanticRelationKind::PartOf),
            (&pt, &["faz parte de"], SemanticRelationKind::PartOf),
            (&en, &["is used for", "serves for"], SemanticRelationKind::UsedFor),
            (&pt, &["serve para", "é usado para", "e usado para"], SemanticRelationKind::UsedFor),
            (&en, &["depends on", "requires", "needs"], SemanticRelationKind::DependsOn),
            (&pt, &["depende de", "precisa de"], SemanticRelationKind::DependsOn),
            (&en, &["causes", "triggers", "leads to", "produces"], SemanticRelationKind::Causes),
            (&pt, &["causa", "provoca", "gera"], SemanticRelationKind::Causes),
            (&en, &["has", "contains", "features"], SemanticRelationKind::HasProperty),
            (&pt, &["tem", "possui"], SemanticRelationKind::HasProperty),
            (
                &en,
                &[
                    "is afraid of",
                    "are afraid of",
                    "is scared of",
                    "are scared of",
                    "fears",
                    "fear",
                    "pushes",
                    "push",
                    "blocks",
                    "block",
                    "supports",
                    "support",
                    "hits",
                    "hit",
                ],
                SemanticRelationKind::ActionTarget,
            ),
            (
                &pt,
                &[
                    "tem medo de",
                    "têm medo de",
                    "teme",
                    "temem",
                    "empurra",
                    "bloqueia",
                    "suporta",
                ],
                SemanticRelationKind::ActionTarget,
            ),
            (&en, &["are a", "are an"], SemanticRelationKind::Hypernym),
        ];
        for &(lang, pats, rel) in pos_patterns {
            for &pat in pats {
                store.add_seeded_rule(
                    lang.clone(),
                    GrammarRuleKind::RelationPatternRule {
                        pattern_tokens: pat.split_whitespace().map(String::from).collect(),
                        relation: rel,
                        negated: false,
                    },
                );
            }
        }

        let neg_patterns: &[(&LanguageTag, &[&str], SemanticRelationKind)] = &[
            (
                &en,
                &[
                    "is not located in",
                    "are not located in",
                    "is not in",
                    "are not in",
                    "is not on",
                    "is not behind",
                    "is not under",
                    "is not inside",
                ],
                SemanticRelationKind::LocatedIn,
            ),
            (&pt, &["não está em", "nao esta em", "não fica em", "nao fica em"], SemanticRelationKind::LocatedIn),
            (&en, &["is not part of", "are not part of", "does not belong to", "do not belong to"], SemanticRelationKind::PartOf),
            (&pt, &["não faz parte de", "nao faz parte de", "não pertence a", "nao pertence a"], SemanticRelationKind::PartOf),
            (&en, &["is not used for", "are not used for"], SemanticRelationKind::UsedFor),
            (&pt, &["não serve para", "nao serve para", "não é usado para", "nao e usado para"], SemanticRelationKind::UsedFor),
            (&en, &["does not depend on", "do not depend on", "does not require", "do not require"], SemanticRelationKind::DependsOn),
            (&pt, &["não depende de", "nao depende de", "não precisa de", "nao precisa de"], SemanticRelationKind::DependsOn),
            (&en, &["does not cause", "do not cause", "does not trigger"], SemanticRelationKind::Causes),
            (&pt, &["não causa", "nao causa", "não provoca", "nao provoca"], SemanticRelationKind::Causes),
            (&en, &["does not have a", "does not have an", "does not have", "do not have a", "do not have an", "do not have", "has no", "have no"], SemanticRelationKind::HasProperty),
            (&pt, &["não tem um", "não tem uma", "não tem", "nao tem um", "nao tem uma", "nao tem", "não possui", "nao possui"], SemanticRelationKind::HasProperty),
            (&en, &["is not a", "is not an", "is not", "are not a", "are not an", "are not"], SemanticRelationKind::Hypernym),
            (&pt, &["não é um", "não é uma", "não é", "nao e um", "nao e uma", "nao e"], SemanticRelationKind::Hypernym),
        ];
        for &(lang, pats, rel) in neg_patterns {
            for &pat in pats {
                store.add_seeded_rule(
                    lang.clone(),
                    GrammarRuleKind::RelationPatternRule {
                        pattern_tokens: pat.split_whitespace().map(String::from).collect(),
                        relation: rel,
                        negated: true,
                    },
                );
            }
        }

        for &(lang, cues, intent) in &[
            (&en, &["what", "is"][..], "define"),
            (&en, &["where", "is"][..], "locate"),
            (&pt, &["o", "que", "é"][..], "define"),
            (&pt, &["onde", "fica"][..], "locate"),
            (&en, &["what"][..], "query"),
            (&en, &["why"][..], "why"),
            (&en, &["where"][..], "locate"),
            (&en, &["who"][..], "query"),
            (&en, &["when"][..], "query"),
            (&en, &["how"][..], "query"),
            (&en, &["which"][..], "query"),
            (&pt, &["quais"][..], "query"),
            (&pt, &["qual"][..], "query"),
            (&pt, &["onde"][..], "locate"),
            (&pt, &["porque"][..], "why"),
            (&pt, &["por"][..], "why"),
        ] {
            store.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::QuestionSchemaRule {
                    cue_tokens: cues.iter().map(|s| s.to_string()).collect(),
                    intent: intent.to_string(),
                },
            );
        }

        // Table 4 (final 25% retired in M65): clause connectives, pronouns, conjunctions,
        // dummy copulas, leading determiners, and negation cues.
        for conn in [
            ", because ",
            ", so ",
            ", but ",
            ", which ",
            ", while ",
            ", therefore ",
            ", and then ",
        ] {
            store.add_seeded_rule(
                en.clone(),
                GrammarRuleKind::ClauseConnectiveRule {
                    connective: conn.to_string(),
                },
            );
        }
        for conn in [", porque ", ", mas ", ", pois ", ", portanto "] {
            store.add_seeded_rule(
                pt.clone(),
                GrammarRuleKind::ClauseConnectiveRule {
                    connective: conn.to_string(),
                },
            );
        }

        for &(lang, surf, class, plural) in &[
            (&en, "he", PronounReferentClass::Person, false),
            (&en, "him", PronounReferentClass::Person, false),
            (&en, "she", PronounReferentClass::Person, false),
            (&en, "her", PronounReferentClass::Person, false),
            (&en, "it", PronounReferentClass::EntityOrObject, false),
            (&en, "its", PronounReferentClass::EntityOrObject, false),
            (&en, "they", PronounReferentClass::PluralAgents, true),
            (&en, "them", PronounReferentClass::PluralAgents, true),
            (&pt, "ele", PronounReferentClass::PersonOrEntity, false),
            (&pt, "ela", PronounReferentClass::PersonOrEntity, false),
            (&pt, "isso", PronounReferentClass::EntityOrObject, false),
            (&pt, "isto", PronounReferentClass::EntityOrObject, false),
            (&pt, "eles", PronounReferentClass::PluralAgents, true),
            (&pt, "elas", PronounReferentClass::PluralAgents, true),
        ] {
            store.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::PronounRule {
                    surface: surf.to_string(),
                    referent_class: class,
                    plural,
                },
            );
        }

        store.add_seeded_rule(
            en.clone(),
            GrammarRuleKind::ConjunctionRule {
                surface: "and".to_string(),
            },
        );
        store.add_seeded_rule(
            pt.clone(),
            GrammarRuleKind::ConjunctionRule {
                surface: "e".to_string(),
            },
        );

        for &(lang, pron, cop, det, inv) in &[
            (&en, "it", "is", None, true),
            (&en, "it", "is", Some("a"), false),
            (&en, "it", "is", Some("an"), false),
            (&en, "it", "was", Some("a"), false),
            (&en, "it", "was", Some("an"), false),
            (&pt, "isso", "é", Some("um"), false),
            (&pt, "isso", "é", Some("uma"), false),
            (&pt, "isso", "e", Some("um"), false),
            (&pt, "isso", "e", Some("uma"), false),
            (&pt, "isso", "era", Some("um"), false),
            (&pt, "isso", "era", Some("uma"), false),
            (&pt, "isto", "é", Some("um"), false),
            (&pt, "isto", "é", Some("uma"), false),
            (&pt, "isto", "e", Some("um"), false),
            (&pt, "isto", "e", Some("uma"), false),
            (&pt, "isto", "era", Some("um"), false),
            (&pt, "isto", "era", Some("uma"), false),
        ] {
            store.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::DummyCopulaRule {
                    pronoun: pron.to_string(),
                    copula: cop.to_string(),
                    determiner: det.map(String::from),
                    inverted_question: inv,
                },
            );
        }

        for det in ["the", "a", "an"] {
            store.add_seeded_rule(
                en.clone(),
                GrammarRuleKind::DeterminerRule {
                    surface: det.to_string(),
                },
            );
        }
        for det in ["o", "a", "os", "as", "um", "uma"] {
            store.add_seeded_rule(
                pt.clone(),
                GrammarRuleKind::DeterminerRule {
                    surface: det.to_string(),
                },
            );
        }

        for neg in ["not", "never", "no"] {
            store.add_seeded_rule(
                en.clone(),
                GrammarRuleKind::NegationCueRule {
                    surface: neg.to_string(),
                },
            );
        }
        for neg in ["não", "nao", "nunca", "nem"] {
            store.add_seeded_rule(
                pt.clone(),
                GrammarRuleKind::NegationCueRule {
                    surface: neg.to_string(),
                },
            );
        }

        let en_tag = LanguageTag::en();
        let pt_tag = LanguageTag::pt();
        store.add_seeded_rule(
            en_tag.clone(),
            GrammarRuleKind::NounModifierOrderRule {
                post_nominal: false,
            },
        );
        store.add_seeded_rule(
            pt_tag.clone(),
            GrammarRuleKind::NounModifierOrderRule {
                post_nominal: true,
            },
        );
        // M97: Data-driven 1st/2nd-person EN/PT deixis rules (ES/DE live in
        // `seed_multilingual_dialogue_rules()` so `with_seeded_en_pt_defaults()` remains strictly EN+PT).
        for &(lang, surf, class, plural) in &[
            (&en_tag, "i", PronounReferentClass::FirstPersonSpeaker, false),
            (&en_tag, "me", PronounReferentClass::FirstPersonSpeaker, false),
            (&en_tag, "my", PronounReferentClass::FirstPersonSpeaker, false),
            (&en_tag, "mine", PronounReferentClass::FirstPersonSpeaker, false),
            (&en_tag, "myself", PronounReferentClass::FirstPersonSpeaker, false),
            (&en_tag, "you", PronounReferentClass::SecondPersonSelf, false),
            (&en_tag, "your", PronounReferentClass::SecondPersonSelf, false),
            (&en_tag, "yours", PronounReferentClass::SecondPersonSelf, false),
            (&en_tag, "yourself", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "eu", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "me", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "mim", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "comigo", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "meu", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "minha", PronounReferentClass::FirstPersonSpeaker, false),
            (&pt_tag, "você", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "voce", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "tu", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "te", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "ti", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "contigo", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "teu", PronounReferentClass::SecondPersonSelf, false),
            (&pt_tag, "sua", PronounReferentClass::SecondPersonSelf, false),
        ] {
            store.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::PronounRule {
                    surface: surf.to_string(),
                    referent_class: class,
                    plural,
                },
            );
        }
        store.add_seeded_rule(
            pt_tag.clone(),
            GrammarRuleKind::QuestionSchemaRule {
                cue_tokens: vec!["o".to_string(), "que".to_string()],
                intent: "query".to_string(),
            },
        );
        for &(lang, pat, kind, neg) in &[
            (&pt_tag, "é um", SemanticRelationKind::Hypernym, false),
            (&pt_tag, "é uma", SemanticRelationKind::Hypernym, false),
            (&pt_tag, "é", SemanticRelationKind::Hypernym, false),
            (&en_tag, "is a", SemanticRelationKind::Hypernym, false),
            (&en_tag, "is an", SemanticRelationKind::Hypernym, false),
            (&en_tag, "is", SemanticRelationKind::Hypernym, false),
        ] {
            store.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::RelationPatternRule {
                    pattern_tokens: pat.split_whitespace().map(String::from).collect(),
                    relation: kind,
                    negated: neg,
                },
            );
        }
        for (lang_tag, key, template) in [
            (&en_tag, "recalling", "; recalling {words}"),
            (&pt_tag, "recalling", "; lembrando {words}"),
            (
                &en_tag,
                "contradiction_updated",
                "updated memory: removed '{subj} {rel} {tgt}'.",
            ),
            (
                &pt_tag,
                "contradiction_updated",
                "memória atualizada: removida relação '{subj} {rel} {tgt}'.",
            ),
            (
                &en_tag,
                "clarify_unknown",
                "I don't know '{surf}' yet. What is it?",
            ),
            (
                &pt_tag,
                "clarify_unknown",
                "ainda não conheço '{surf}'. o que é?",
            ),
            (
                &en_tag,
                "lexical_correction",
                "ok: '{preferred}', not '{rejected}'.",
            ),
            (
                &pt_tag,
                "lexical_correction",
                "certo: '{preferred}', não '{rejected}'.",
            ),
            (
                &en_tag,
                "factual_correction",
                "updated: {subj} {rel} {preferred}, not {rejected}.",
            ),
            (
                &pt_tag,
                "factual_correction",
                "atualizado: {subj} {rel} {preferred}, não {rejected}.",
            ),
            (
                &en_tag,
                "reconcile_belief",
                "You thought {subj} was {believed}, but actually it is {truth}.",
            ),
            (
                &pt_tag,
                "reconcile_belief",
                "Você pensava que {subj} era {believed}, mas na verdade é {truth}.",
            ),
        ] {
            store.add_seeded_rule(
                lang_tag.clone(),
                GrammarRuleKind::StatusPhraseRule {
                    key: key.to_string(),
                    template: template.to_string(),
                },
            );
        }
        for (lang_tag, intent, phrases) in [
            (
                &en_tag,
                "social_greeting",
                &[
                    "hello",
                    "hi",
                    "hey",
                    "good morning",
                    "good afternoon",
                    "good evening",
                    "thank you",
                    "thanks",
                    "goodbye",
                    "bye",
                ][..],
            ),
            (
                &en_tag,
                "wellbeing_query",
                &[
                    "how are you",
                    "how are you feeling",
                    "how are you doing",
                    "how do you feel",
                ][..],
            ),
            (
                &en_tag,
                "followup_elaborate",
                &["tell me more", "say more", "elaborate", "go on"][..],
            ),
            (
                &pt_tag,
                "social_greeting",
                &[
                    "olá",
                    "ola",
                    "oi",
                    "bom dia",
                    "boa tarde",
                    "boa noite",
                    "obrigado",
                    "obrigada",
                    "tchau",
                ][..],
            ),
            (
                &pt_tag,
                "wellbeing_query",
                &[
                    "tudo bem",
                    "como você está",
                    "como voce esta",
                    "como você se sente",
                    "como voce se sente",
                ][..],
            ),
            (
                &pt_tag,
                "followup_elaborate",
                &["fale mais", "conte mais", "diga mais", "me fale mais"][..],
            ),
        ] {
            for &phrase in phrases {
                store.add_seeded_rule(
                    lang_tag.clone(),
                    GrammarRuleKind::PragmaticCueRule {
                        phrase: phrase.to_string(),
                        intent: intent.to_string(),
                    },
                );
            }
        }

        // Declarative bootstrap abstract nominal cues (replacing hardcoded arrays in frame_learner.rs, `M137`).
        store.add_seeded_rule(
            LanguageTag::en(),
            GrammarRuleKind::AbstractNominalCueRule {
                suffixes: [
                    "tion", "sion", "ment", "ness", "ity", "ism", "ance", "ence", "dom", "ship",
                    "hood", "logy", "cracy", "graphy", "ics", "acy",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                stems: [
                    "truth", "freedom", "liberty", "love", "fear", "peace", "war", "time", "hope",
                    "faith", "mind", "thought", "power", "life", "death", "justice", "knowledge",
                    "energy", "music", "science", "art", "value", "reason", "nature", "history",
                    "theory", "policy", "politics", "culture", "society", "economy", "memory",
                    "logic", "ethics", "health", "wealth", "strength", "wisdom", "courage",
                    "honesty", "beauty", "danger", "safety", "silence", "chaos", "order", "dream",
                    "idea", "concept", "law", "fact", "proof", "risk", "emotion", "feeling",
                    "democracy", "philosophy", "destiny", "fate", "honor", "duty", "guilt",
                    "pride", "pain", "joy", "anger", "sadness", "happiness", "luck", "purpose",
                    "meaning", "rule", "method", "system", "process", "problem", "solution",
                    "language", "space", "matter", "motion", "change", "growth", "reality",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                concrete_exceptions: ["city"].into_iter().map(str::to_string).collect(),
            },
        );
        store.add_seeded_rule(
            LanguageTag::pt(),
            GrammarRuleKind::AbstractNominalCueRule {
                suffixes: [
                    "ção", "cao", "são", "sao", "dade", "ismo", "ência", "encia", "ância",
                    "ancia", "mento", "logia", "cracia", "grafia", "fia", "ica", "ia",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                stems: [
                    "verdade", "liberdade", "amor", "medo", "paz", "guerra", "tempo", "esperança",
                    "esperanca", "fé", "fe", "mente", "pensamento", "poder", "vida", "morte",
                    "justiça", "justica", "conhecimento", "energia", "música", "musica", "ciência",
                    "ciencia", "arte", "valor", "razão", "razao", "natureza", "história",
                    "historia", "teoria", "política", "politica", "cultura", "sociedade",
                    "economia", "memória", "memoria", "lógica", "logica", "ética", "etica",
                    "saúde", "saude", "força", "forca", "trabalho", "sabedoria", "coragem",
                    "beleza", "perigo", "silêncio", "silencio", "caos", "ordem", "sonho", "ideia",
                    "conceito", "lei", "fato", "prova", "risco", "emoção", "emocao", "sentimento",
                    "democracia", "filosofia", "destino", "honra", "dever", "culpa", "orgulho",
                    "dor", "alegria", "raiva", "tristeza", "felicidade", "sorte", "propósito",
                    "proposito", "significado", "regra", "método", "metodo", "sistema", "processo",
                    "problema", "solução", "solucao", "linguagem", "espaço", "espaco", "matéria",
                    "materia", "movimento", "mudança", "mudanca", "crescimento", "realidade",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                concrete_exceptions: [
                    "familia", "família", "padaria", "livraria", "farmacia", "farmácia", "cozinha",
                    "igreja", "escola", "pizzaria", "sorveteria", "cafeteria", "papelaria",
                    "barbearia",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
            },
        );

        store.seed_conversational_pragmatic_cues(false);
        store.seed_cross_lingual_suffix_bridges(false);
        store
    }

    /// Merges any newly added EN/PT seeded default rules (e.g. `M97` deixis & status phrases,
    /// `M124-7` pragmatic cues & `reconcile_belief`) into an older loaded [`GrammarRuleStore`]
    /// without duplicating existing IDs, touching retracted/user-taught rules, or seeding L3 (`ES`/`DE`).
    pub fn merge_missing_seeded_defaults(&mut self) -> usize {
        let seeded = Self::with_seeded_en_pt_defaults();
        let mut added = 0usize;
        for rule in seeded.rules {
            if !self.rules.iter().any(|existing| existing.id == rule.id) {
                self.rules.push(rule);
                added += 1;
            }
        }
        added
    }

    /// Merges missing rules from [`Self::seed_multilingual_dialogue_rules`] ONLY for languages
    /// already present in `self.rules` (`M124-7`), so empty or EN/PT-only stores never gain L3 rules.
    pub fn merge_missing_multilingual_dialogue_rules(&mut self) -> usize {
        let present_langs: HashSet<String> = self
            .rules
            .iter()
            .map(|r| r.lang.as_str().to_string())
            .collect();
        if present_langs.is_empty() {
            return 0;
        }
        let mut temp = Self::new_empty();
        temp.seed_multilingual_dialogue_rules();
        let mut added = 0usize;
        for rule in temp.rules {
            let allow_lang = present_langs.contains(rule.lang.as_str())
                || matches!(rule.kind, GrammarRuleKind::PragmaticCueRule { .. });
            if allow_lang && !self.rules.iter().any(|existing| existing.id == rule.id) {
                self.rules.push(rule);
                added += 1;
            }
        }
        added
    }

    /// Opt-in multilingual ES/DE dialogue rule pack (`M97`), kept separate from
    /// [`Self::with_seeded_en_pt_defaults`] so unseeded L3 languages remain empty by default.
    pub fn seed_multilingual_dialogue_rules(&mut self) {
        let es_tag = LanguageTag::new("es");
        let de_tag = LanguageTag::new("de");
        for &(lang, surf, class, plural) in &[
            (&es_tag, "yo", PronounReferentClass::FirstPersonSpeaker, false),
            (&es_tag, "mi", PronounReferentClass::FirstPersonSpeaker, false),
            (&es_tag, "conmigo", PronounReferentClass::FirstPersonSpeaker, false),
            (&es_tag, "tú", PronounReferentClass::SecondPersonSelf, false),
            (&es_tag, "tu", PronounReferentClass::SecondPersonSelf, false),
            (&es_tag, "usted", PronounReferentClass::SecondPersonSelf, false),
            (&es_tag, "te", PronounReferentClass::SecondPersonSelf, false),
            (&es_tag, "él", PronounReferentClass::PersonOrEntity, false),
            (&es_tag, "ella", PronounReferentClass::PersonOrEntity, false),
            (&es_tag, "eso", PronounReferentClass::EntityOrObject, false),
            (&es_tag, "esto", PronounReferentClass::EntityOrObject, false),
            (&es_tag, "ellos", PronounReferentClass::PluralAgents, true),
            (&es_tag, "ellas", PronounReferentClass::PluralAgents, true),
            (&de_tag, "ich", PronounReferentClass::FirstPersonSpeaker, false),
            (&de_tag, "mir", PronounReferentClass::FirstPersonSpeaker, false),
            (&de_tag, "mich", PronounReferentClass::FirstPersonSpeaker, false),
            (&de_tag, "mein", PronounReferentClass::FirstPersonSpeaker, false),
            (&de_tag, "du", PronounReferentClass::SecondPersonSelf, false),
            (&de_tag, "dir", PronounReferentClass::SecondPersonSelf, false),
            (&de_tag, "dich", PronounReferentClass::SecondPersonSelf, false),
            (&de_tag, "dein", PronounReferentClass::SecondPersonSelf, false),
            (&de_tag, "er", PronounReferentClass::PersonOrEntity, false),
            (&de_tag, "sie", PronounReferentClass::PersonOrEntity, false),
            (&de_tag, "es", PronounReferentClass::EntityOrObject, false),
            (&de_tag, "das", PronounReferentClass::EntityOrObject, false),
            (&de_tag, "dies", PronounReferentClass::EntityOrObject, false),
        ] {
            self.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::PronounRule {
                    surface: surf.to_string(),
                    referent_class: class,
                    plural,
                },
            );
        }
        for det in ["el", "la", "un", "una", "los", "las"] {
            self.add_seeded_rule(
                es_tag.clone(),
                GrammarRuleKind::DeterminerRule {
                    surface: det.to_string(),
                },
            );
        }
        for det in ["der", "die", "das", "ein", "eine"] {
            self.add_seeded_rule(
                de_tag.clone(),
                GrammarRuleKind::DeterminerRule {
                    surface: det.to_string(),
                },
            );
        }
        for neg in ["no", "nunca", "ni"] {
            self.add_seeded_rule(
                es_tag.clone(),
                GrammarRuleKind::NegationCueRule {
                    surface: neg.to_string(),
                },
            );
        }
        for neg in ["nicht", "nein", "nie", "kein"] {
            self.add_seeded_rule(
                de_tag.clone(),
                GrammarRuleKind::NegationCueRule {
                    surface: neg.to_string(),
                },
            );
        }
        for &(lang, cues, intent) in &[
            (&es_tag, &["qué", "es"][..], "define"),
            (&es_tag, &["que", "es"][..], "define"),
            (&es_tag, &["qué"][..], "query"),
            (&es_tag, &["que"][..], "query"),
            (&es_tag, &["quién"][..], "query"),
            (&es_tag, &["quien"][..], "query"),
            (&es_tag, &["dónde"][..], "locate"),
            (&es_tag, &["donde"][..], "locate"),
            (&de_tag, &["was", "ist"][..], "define"),
            (&de_tag, &["was"][..], "query"),
            (&de_tag, &["wer"][..], "query"),
            (&de_tag, &["wo"][..], "locate"),
        ] {
            self.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::QuestionSchemaRule {
                    cue_tokens: cues.iter().map(|s| s.to_string()).collect(),
                    intent: intent.to_string(),
                },
            );
        }
        for &(lang, pat, kind, neg) in &[
            (&es_tag, "es un tipo de", SemanticRelationKind::Hypernym, false),
            (&es_tag, "es un", SemanticRelationKind::Hypernym, false),
            (&es_tag, "es una", SemanticRelationKind::Hypernym, false),
            (&es_tag, "es", SemanticRelationKind::Hypernym, false),
            (&es_tag, "no es", SemanticRelationKind::Hypernym, true),
            (&de_tag, "ist eine art", SemanticRelationKind::Hypernym, false),
            (&de_tag, "ist ein", SemanticRelationKind::Hypernym, false),
            (&de_tag, "ist eine", SemanticRelationKind::Hypernym, false),
            (&de_tag, "ist", SemanticRelationKind::Hypernym, false),
            (&de_tag, "ist nicht", SemanticRelationKind::Hypernym, true),
        ] {
            self.add_seeded_rule(
                lang.clone(),
                GrammarRuleKind::RelationPatternRule {
                    pattern_tokens: pat.split_whitespace().map(String::from).collect(),
                    relation: kind,
                    negated: neg,
                },
            );
        }
        for (lang_tag, conj) in [(&es_tag, "y"), (&de_tag, "und")] {
            self.add_seeded_rule(
                lang_tag.clone(),
                GrammarRuleKind::ConjunctionRule {
                    surface: conj.to_string(),
                },
            );
        }
        for (lang_tag, template) in [
            (
                &es_tag,
                "Pensabas que {subj} era {believed}, pero en realidad es {truth}.",
            ),
            (
                &de_tag,
                "Du dachtest, {subj} sei {believed}, aber tatsächlich ist es {truth}.",
            ),
        ] {
            self.add_seeded_rule(
                lang_tag.clone(),
                GrammarRuleKind::StatusPhraseRule {
                    key: "reconcile_belief".to_string(),
                    template: template.to_string(),
                },
            );
        }
        for (lang_tag, intent, phrases) in [
            (
                &es_tag,
                "social_greeting",
                &[
                    "hola",
                    "buenos días",
                    "buenos dias",
                    "buenas tardes",
                    "buenas noches",
                    "gracias",
                    "adiós",
                    "adios",
                ][..],
            ),
            (
                &es_tag,
                "wellbeing_query",
                &[
                    "cómo estás",
                    "como estas",
                    "qué tal",
                    "que tal",
                    "cómo te sientes",
                    "como te sientes",
                ][..],
            ),
            (
                &es_tag,
                "followup_elaborate",
                &["cuéntame más", "cuentame mas", "dime más", "dime mas"][..],
            ),
            (
                &de_tag,
                "social_greeting",
                &[
                    "hallo",
                    "guten tag",
                    "guten morgen",
                    "guten abend",
                    "servus",
                    "moin",
                    "danke",
                    "tschüss",
                    "tschuss",
                ][..],
            ),
            (
                &de_tag,
                "wellbeing_query",
                &[
                    "wie geht es dir",
                    "wie geht's",
                    "wie fühlst du dich",
                    "wie fuhlst du dich",
                ][..],
            ),
            (
                &de_tag,
                "followup_elaborate",
                &["erzähl mir mehr", "erzahl mir mehr", "sag mir mehr"][..],
            ),
        ] {
            for &phrase in phrases {
                self.add_seeded_rule(
                    lang_tag.clone(),
                    GrammarRuleKind::PragmaticCueRule {
                        phrase: phrase.to_string(),
                        intent: intent.to_string(),
                    },
                );
            }
        }
        self.seed_conversational_pragmatic_cues(true);
        self.seed_cross_lingual_suffix_bridges(true);
    }

    /// Seeds declarative EN/PT (and when `include_multilingual`, ES/DE) conversational
    /// `PragmaticCueRule`s consumed by `speak_planner.rs` (Invariant 1 — retiring hardcoded arrays).
    pub fn seed_conversational_pragmatic_cues(&mut self, include_multilingual: bool) {
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let es = LanguageTag::new("es");
        let de = LanguageTag::new("de");

        let mut push_many = |lang: &LanguageTag, intent: &str, phrases: &[&str]| {
            if !include_multilingual && (lang.as_str() == "es" || lang.as_str() == "de") {
                return;
            }
            for &phrase in phrases {
                self.add_seeded_rule(
                    lang.clone(),
                    GrammarRuleKind::PragmaticCueRule {
                        phrase: phrase.to_string(),
                        intent: intent.to_string(),
                    },
                );
            }
        };

        // Greetings (`social_greeting`).
        push_many(&en, "social_greeting", &["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening"]);
        push_many(&pt, "social_greeting", &["oi", "olá", "ola", "bom dia", "boa tarde", "boa noite"]);
        push_many(&es, "social_greeting", &["hola", "buenos días", "buenos dias", "buenas tardes", "buenas noches"]);
        push_many(&de, "social_greeting", &["hallo", "guten tag", "guten morgen", "guten abend", "moin"]);

        // Wellbeing / affect queries (`wellbeing_query`).
        push_many(&en, "wellbeing_query", &["how are you", "how are u", "how do you feel", "how are you doing"]);
        push_many(&pt, "wellbeing_query", &["como você está", "como voce esta", "como vc está", "como vai", "como você se sente", "tudo bem"]);
        push_many(&es, "wellbeing_query", &["cómo estás", "como estas", "cómo te sientes", "como te sientes", "qué tal", "que tal"]);
        push_many(&de, "wellbeing_query", &["wie geht es dir", "wie geht's", "wie gehts", "wie fühlst du dich", "wie fuhlst du dich"]);

        // Follow-up elaboration (`followup_elaborate`).
        push_many(&en, "followup_elaborate", &["tell me more", "more about it", "elaborate", "go on", "anything else"]);
        push_many(&pt, "followup_elaborate", &["me conte mais", "fale mais", "conte mais", "mais sobre isso"]);
        push_many(&es, "followup_elaborate", &["cuéntame más", "cuentame mas", "dime más", "más sobre eso"]);
        push_many(&de, "followup_elaborate", &["erzähl mir mehr", "erzahl mir mehr", "mehr darüber", "mehr daruber"]);

        // Meta-dialogue recap (`meta_dialogue_recap`).
        push_many(&en, "meta_dialogue_recap", &["what did we just talk about", "what did we talk about", "what were we talking about", "what did we discuss", "what were we discussing", "recap our conversation", "what did we just say"]);
        push_many(&pt, "meta_dialogue_recap", &["sobre o que acabamos de falar", "do que acabamos de falar", "sobre o que falamos", "do que estávamos falando", "do que estavamos falando", "o que conversamos"]);
        push_many(&es, "meta_dialogue_recap", &["de qué acabamos de hablar", "de que acabamos de hablar", "de qué estábamos hablando", "sobre qué hablamos"]);
        push_many(&de, "meta_dialogue_recap", &["worüber haben wir gerade gesprochen", "woruber haben wir gerade gesprochen", "worüber haben wir gesprochen", "was haben wir gerade besprochen"]);

        // Speaker self-fact introductions (`speaker_self_name_intro`, `speaker_self_loc_intro`).
        push_many(&en, "speaker_self_name_intro", &["my name is ", "i am called ", "i'm called "]);
        push_many(&pt, "speaker_self_name_intro", &["meu nome é ", "meu nome e ", "me chamo "]);
        push_many(&es, "speaker_self_name_intro", &["mi nombre es ", "me llamo "]);
        push_many(&de, "speaker_self_name_intro", &["mein name ist ", "ich heiße ", "ich heisse "]);

        push_many(&en, "speaker_self_loc_intro", &["i live in ", "i'm living in ", "i am living in "]);
        push_many(&pt, "speaker_self_loc_intro", &["eu moro em ", "eu moro no ", "eu moro na ", "moro em ", "moro no ", "moro na "]);
        push_many(&es, "speaker_self_loc_intro", &["yo vivo en ", "vivo en "]);
        push_many(&de, "speaker_self_loc_intro", &["ich wohne in ", "ich lebe in "]);

        // Speaker self-fact queries (`speaker_self_name_query`, `speaker_self_loc_query`).
        push_many(&en, "speaker_self_name_query", &["what is my name", "what's my name", "who am i"]);
        push_many(&pt, "speaker_self_name_query", &["qual é meu nome", "qual é o meu nome", "qual e meu nome", "qual o meu nome", "como eu me chamo"]);
        push_many(&es, "speaker_self_name_query", &["cuál es mi nombre", "cual es mi nombre", "cómo me llamo"]);
        push_many(&de, "speaker_self_name_query", &["wie heiße ich", "wie heisse ich", "was ist mein name"]);

        push_many(&en, "speaker_self_loc_query", &["where do i live", "where am i living"]);
        push_many(&pt, "speaker_self_loc_query", &["onde eu moro", "onde moro"]);
        push_many(&es, "speaker_self_loc_query", &["donde vivo", "donde vivo yo", "dónde vivo"]);
        push_many(&de, "speaker_self_loc_query", &["wo wohne ich", "wo lebe ich"]);

        // Personal statement intros (`personal_self_intro`).
        push_many(&en, "personal_self_intro", &["i am ", "i'm ", "i feel ", "i felt "]);
        push_many(&pt, "personal_self_intro", &["eu estou ", "estou ", "eu me sinto ", "me sinto "]);
        push_many(&es, "personal_self_intro", &["yo estoy ", "estoy ", "me siento "]);
        push_many(&de, "personal_self_intro", &["ich bin ", "ich fühle mich ", "ich fuhle mich "]);

        // Personal statement emotions (`personal_emotion:<normalized>`).
        for (lang, norm, words) in [
            (&en, "tired", &["tired"][..]),
            (&en, "exhausted", &["exhausted"][..]),
            (&en, "stressed", &["stressed"][..]),
            (&en, "overwhelmed", &["overwhelmed"][..]),
            (&en, "anxious", &["anxious"][..]),
            (&en, "frustrated", &["frustrated"][..]),
            (&en, "sleepy", &["sleepy"][..]),
            (&en, "excited", &["excited"][..]),
            (&en, "happy", &["happy"][..]),
            (&en, "busy", &["busy"][..]),
            (&en, "sad", &["sad"][..]),
            (&pt, "tired", &["cansado", "cansada"][..]),
            (&pt, "exhausted", &["exausto", "exausta"][..]),
            (&pt, "stressed", &["estressado", "estressada"][..]),
            (&pt, "sad", &["triste"][..]),
            (&pt, "happy", &["feliz"][..]),
            (&es, "exhausted", &["agotado", "agotada"][..]),
            (&es, "stressed", &["estresado", "estresada"][..]),
            (&es, "tired", &["cansado", "cansada"][..]),
            (&es, "sad", &["triste"][..]),
            (&es, "happy", &["feliz"][..]),
            (&de, "tired", &["müde", "mude"][..]),
            (&de, "exhausted", &["erschöpft"][..]),
            (&de, "stressed", &["gestresst"][..]),
            (&de, "sad", &["traurig"][..]),
            (&de, "happy", &["glücklich"][..]),
        ] {
            push_many(lang, &format!("personal_emotion:{norm}"), words);
        }

        // Personal statement topic cues (`personal_topic`).
        push_many(&en, "personal_topic", &["project", "work", "study", "day"]);
        push_many(&pt, "personal_topic", &["projeto", "trabalho", "estudo", "dia"]);
        push_many(&es, "personal_topic", &["proyecto", "trabajo", "día", "dia"]);
        push_many(&de, "personal_topic", &["projekt", "arbeit", "tag"]);

        // Compare patterns (`compare_pattern`, encoded as `"<prefix>|<sep>"`).
        push_many(&en, "compare_pattern", &["compare | and ", "difference between | and "]);
        push_many(&pt, "compare_pattern", &["compare | e ", "comparar | e ", "diferença entre | e "]);
        push_many(&es, "compare_pattern", &["compara | y ", "comparar | y ", "diferencia entre | y "]);
        push_many(&de, "compare_pattern", &["vergleiche | und ", "vergleich | und ", "unterschied zwischen | und "]);
    }

    /// Seeds declarative cross-lingual derivational suffix bridges (`M140-4`), keeping
    /// ES/DE rules strictly behind `include_multilingual == true` so EN/PT defaults never leak L3.
    pub fn seed_cross_lingual_suffix_bridges(&mut self, include_multilingual: bool) {
        let pt = LanguageTag::pt();
        for &(src, dst) in &[
            ("cao", "tion"),
            ("sao", "sion"),
            ("idade", "ity"),
            ("dade", "ty"),
            ("ismo", "ism"),
            ("encia", "ence"),
            ("ancia", "ance"),
            ("mento", "ment"),
            ("logia", "logy"),
            ("cracia", "cracy"),
            ("grafia", "graphy"),
            ("ia", "y"),
            ("ica", "ic"),
            ("ica", "ics"),
        ] {
            self.add_seeded_rule(
                pt.clone(),
                GrammarRuleKind::CrossLingualSuffixBridgeRule {
                    src_suffix: src.to_string(),
                    dst_suffix: dst.to_string(),
                },
            );
        }
        if include_multilingual {
            let es = LanguageTag::new("es");
            for &(src, dst) in &[
                ("cion", "tion"),
                ("sion", "sion"),
                ("idad", "ity"),
                ("dad", "ty"),
                ("miento", "ment"),
            ] {
                self.add_seeded_rule(
                    es.clone(),
                    GrammarRuleKind::CrossLingualSuffixBridgeRule {
                        src_suffix: src.to_string(),
                        dst_suffix: dst.to_string(),
                    },
                );
            }
            let de = LanguageTag::new("de");
            for &(src, dst) in &[("heit", "ness"), ("keit", "ty"), ("ung", "tion")] {
                self.add_seeded_rule(
                    de.clone(),
                    GrammarRuleKind::CrossLingualSuffixBridgeRule {
                        src_suffix: src.to_string(),
                        dst_suffix: dst.to_string(),
                    },
                );
            }
        }
    }

    /// Extracts all active declarative cross-lingual suffix bridges (`M140-4`).
    pub fn cross_lingual_suffix_bridges(&self) -> Vec<neuroaxis_memory::CrossLingualSuffixBridge> {
        let mut out = Vec::new();
        for r in &self.rules {
            if r.retracted {
                continue;
            }
            if let GrammarRuleKind::CrossLingualSuffixBridgeRule {
                src_suffix,
                dst_suffix,
            } = &r.kind
            {
                if !out.iter().any(|e: &neuroaxis_memory::CrossLingualSuffixBridge| {
                    e.src_suffix == *src_suffix && e.dst_suffix == *dst_suffix
                }) {
                    out.push(neuroaxis_memory::CrossLingualSuffixBridge {
                        src_suffix: src_suffix.clone(),
                        dst_suffix: dst_suffix.clone(),
                        support: 0,
                    });
                }
            }
        }
        out
    }

    fn add_seeded_rule(&mut self, lang: LanguageTag, kind: GrammarRuleKind) {
        let id = Self::make_rule_id(&lang, &kind);
        let mut r = DeclarativeGrammarRule::new(id, lang, kind, 0);
        r.stability = 8.0;
        r.spaced_rehearsals = 5;
        r.entrenchment = 0.95;
        r.confidence = 0.98;
        r.distilled_epoch = Some(0);
        self.rules.push(r);
    }

    fn make_rule_id(lang: &LanguageTag, kind: &GrammarRuleKind) -> String {
        let sig = format!("{}:{:?}", lang.as_str(), kind);
        format!("gr_{}_{:08x}", lang.as_str(), stable_hash(sig.as_bytes()) as u32)
    }

    pub fn retired_surface_table_count(&self) -> usize {
        self.retired_surface_tables
    }

    pub fn total_surface_table_count(&self) -> usize {
        self.total_surface_tables
    }

    pub fn retired_surface_fraction(&self) -> f32 {
        if self.total_surface_tables == 0 {
            0.0
        } else {
            self.retired_surface_tables as f32 / self.total_surface_tables as f32
        }
    }

    pub fn rules(&self) -> &[DeclarativeGrammarRule] {
        &self.rules
    }

    pub fn active_rule_count(&self) -> usize {
        self.rules.iter().filter(|r| !r.retracted).count()
    }

    pub fn rules_for_lang(&self, lang: &LanguageTag) -> Vec<&DeclarativeGrammarRule> {
        self.rules
            .iter()
            .filter(|r| !r.retracted && r.lang == *lang)
            .collect()
    }

    pub fn has_morphosyntactic_rules_for(&self, lang: &LanguageTag) -> bool {
        self.rules.iter().any(|r| {
            !r.retracted
                && r.lang == *lang
                && matches!(
                    r.kind,
                    GrammarRuleKind::CaseMarkerRole { .. }
                        | GrammarRuleKind::PrepositionCaseRule { .. }
                        | GrammarRuleKind::WordOrderTemplate { .. }
                )
        })
    }

    pub fn add_rule(&mut self, lang: LanguageTag, kind: GrammarRuleKind, epoch: u64) -> String {
        if let Some(existing) = self
            .rules
            .iter_mut()
            .find(|r| r.lang == lang && r.kind == kind)
        {
            existing.retracted = false;
            existing.exercise(epoch, true, 1);
            return existing.id.clone();
        }
        let id = Self::make_rule_id(&lang, &kind);
        self.rules
            .push(DeclarativeGrammarRule::new(id.clone(), lang, kind, epoch));
        id
    }

    pub fn retract_rule(&mut self, id: &str, epoch: u64) -> bool {
        if let Some(r) = self.rules.iter_mut().find(|r| r.id == id) {
            r.retracted = true;
            r.last_exercised_epoch = epoch;
            return true;
        }
        false
    }

    pub fn exercise_rule(
        &mut self,
        id: &str,
        epoch: u64,
        success: bool,
        min_spacing_gap: u64,
    ) -> bool {
        if let Some(r) = self.rules.iter_mut().find(|r| r.id == id) {
            r.exercise(epoch, success, min_spacing_gap);
            return true;
        }
        false
    }

    pub fn mark_rules_distilled(&mut self, rule_ids: &[String], epoch: u64) {
        let set: HashSet<&str> = rule_ids.iter().map(String::as_str).collect();
        for r in &mut self.rules {
            if set.contains(r.id.as_str()) {
                r.distilled_epoch = Some(epoch);
            }
        }
    }

    pub fn add_belief_revision(&mut self, task: BeliefRevisionTask) {
        if let Some(ex) = self.belief_revisions.iter_mut().find(|t| t.id == task.id) {
            *ex = task;
        } else {
            self.belief_revisions.push(task);
        }
    }

    pub fn belief_revisions(&self) -> &[BeliefRevisionTask] {
        &self.belief_revisions
    }

    pub fn belief_revisions_mut(&mut self) -> &mut Vec<BeliefRevisionTask> {
        &mut self.belief_revisions
    }

    /// Splits non-retracted, not-yet-distilled morphosyntactic rules into `(ready, blocked_unentrenched)`.
    pub fn ready_rules_for_deep_sleep(
        &self,
        cfg: &DeepSleepGateConfig,
    ) -> (Vec<&DeclarativeGrammarRule>, Vec<&DeclarativeGrammarRule>) {
        let mut ready = Vec::new();
        let mut blocked = Vec::new();
        for r in &self.rules {
            if r.retracted || r.distilled_epoch.is_some() {
                continue;
            }
            if r.is_ready_for_deep_sleep(cfg) {
                ready.push(r);
            } else {
                blocked.push(r);
            }
        }
        (ready, blocked)
    }

    /// Parses explicit System-2 grammar teaching utterances (completely language-agnostic):
    /// - `"grammar rule <lang>: marker '<tok>' marks <case> <role>"`
    /// - `"grammar rule <lang>: preposition '<prep>' governs <case> <role>"`
    /// - `"grammar rule <lang>: order <role1> <role2> ..."`
    /// - `"grammar rule <lang>: relation <kind> pattern '<phrase>'"`
    /// - `"grammar rule <lang>: negated relation <kind> pattern '<phrase>'"`
    /// - `"grammar rule <lang>: contraction '<surf>' -> '<exp>'"`
    /// - `"retract grammar rule <id>"`
    pub fn try_teach_grammar_rule(
        &mut self,
        default_lang: &LanguageTag,
        utterance: &str,
        epoch: u64,
    ) -> Option<String> {
        let trimmed = utterance.trim();
        let low = trimmed.to_lowercase();

        if let Some(rest) = low.strip_prefix("retract grammar rule ") {
            let id = rest.trim();
            if self.retract_rule(id, epoch) {
                return Some(format!("retracted grammar rule '{id}'."));
            }
            return None;
        }

        let after_prefix = low.strip_prefix("grammar rule ")?;
        let (lang_str, body) = match after_prefix.split_once(':') {
            Some((l, b)) => (l.trim(), b.trim()),
            None => (default_lang.as_str(), after_prefix.trim()),
        };
        let lang = if lang_str.is_empty() {
            default_lang.clone()
        } else {
            LanguageTag::new(lang_str)
        };

        // 1. marker '<tok>' marks <case> <role>
        if let Some(rest) = body.strip_prefix("marker ") {
            let (marker, tail) = extract_quoted_or_word(rest)?;
            let tail_clean = tail.trim().strip_prefix("marks")?.trim();
            let mut parts = tail_clean.split_whitespace();
            let case_tag = GrammaticalCase::parse_label(parts.next()?)?;
            let role = ThematicRole::parse_label(parts.next()?)?;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::CaseMarkerRole {
                    marker: marker.to_lowercase(),
                    case_tag,
                    role,
                    requires_following_noun: true,
                },
                epoch,
            );
            return Some(format!(
                "learned grammar rule {id} ({}): marker '{marker}' -> {:?}/{:?}",
                lang.as_str(),
                case_tag,
                role
            ));
        }

        // 2. preposition '<prep>' governs <case> <role>
        if let Some(rest) = body.strip_prefix("preposition ") {
            let (prep, tail) = extract_quoted_or_word(rest)?;
            let tail_clean = tail.trim().strip_prefix("governs")?.trim();
            let mut parts = tail_clean.split_whitespace();
            let governs_case = GrammaticalCase::parse_label(parts.next()?)?;
            let role = ThematicRole::parse_label(parts.next()?)?;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::PrepositionCaseRule {
                    preposition: prep.to_lowercase(),
                    governs_case,
                    role,
                },
                epoch,
            );
            return Some(format!(
                "learned grammar rule {id} ({}): preposition '{prep}' -> {:?}/{:?}",
                lang.as_str(),
                governs_case,
                role
            ));
        }

        // 3. order <role1> <role2> ...
        if let Some(rest) = body.strip_prefix("order ") {
            let mut roles = Vec::new();
            let mut verb_pos = None;
            for (idx, w) in rest.split_whitespace().enumerate() {
                if w == "verb" || w == "v" {
                    verb_pos = Some(idx);
                } else if let Some(r) = ThematicRole::parse_label(w) {
                    roles.push(r);
                }
            }
            if !roles.is_empty() {
                let id = self.add_rule(
                    lang.clone(),
                    GrammarRuleKind::WordOrderTemplate {
                        role_sequence: roles,
                        verb_position: verb_pos,
                    },
                    epoch,
                );
                return Some(format!("learned word-order rule {id} ({})", lang.as_str()));
            }
        }

        // 4. [negated] relation <kind> pattern '<phrase>'
        let (negated, rel_rest) = if let Some(r) = body.strip_prefix("negated relation ") {
            (true, Some(r))
        } else {
            (false, body.strip_prefix("relation "))
        };
        if let Some(rest) = rel_rest {
            let (kind_str, after_kind) = rest.split_once(" pattern ")?;
            let rel = parse_relation_kind_label(kind_str.trim())?;
            let (phrase, _) = extract_quoted_or_word(after_kind.trim())?;
            let pat_tokens: Vec<String> = phrase
                .split_whitespace()
                .map(|s| s.to_lowercase())
                .collect();
            if !pat_tokens.is_empty() {
                let id = self.add_rule(
                    lang.clone(),
                    GrammarRuleKind::RelationPatternRule {
                        pattern_tokens: pat_tokens,
                        relation: rel,
                        negated,
                    },
                    epoch,
                );
                return Some(format!(
                    "learned {}relation rule {id} ({}): '{phrase}' -> {:?}",
                    if negated { "negated " } else { "" },
                    lang.as_str(),
                    rel
                ));
            }
        }

        // 5. contraction '<surf>' -> '<exp>'
        if let Some(rest) = body.strip_prefix("contraction ") {
            let (surf, tail) = extract_quoted_or_word(rest)?;
            let exp_raw = tail.trim().strip_prefix("->")?.trim();
            let (exp, _) = extract_quoted_or_word(exp_raw)?;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::ContractionRule {
                    surface: surf.to_lowercase(),
                    expansion: exp.to_lowercase(),
                },
                epoch,
            );
            return Some(format!(
                "learned contraction rule {id} ({}): '{surf}' -> '{exp}'",
                lang.as_str()
            ));
        }

        // 6. determiner '<tok>' (`M65`)
        if let Some(rest) = body.strip_prefix("determiner ") {
            let (det, _) = extract_quoted_or_word(rest)?;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::DeterminerRule {
                    surface: det.to_lowercase(),
                },
                epoch,
            );
            return Some(format!(
                "learned determiner rule {id} ({}): '{det}'",
                lang.as_str()
            ));
        }

        // 7. negation '<tok>' (`M65`)
        if let Some(rest) = body.strip_prefix("negation ") {
            let (neg, _) = extract_quoted_or_word(rest)?;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::NegationCueRule {
                    surface: neg.to_lowercase(),
                },
                epoch,
            );
            return Some(format!(
                "learned negation rule {id} ({}): '{neg}'",
                lang.as_str()
            ));
        }

        // 8. pronoun '<tok>' <class> (`M65`)
        if let Some(rest) = body.strip_prefix("pronoun ") {
            let (pron, tail) = extract_quoted_or_word(rest)?;
            let class = PronounReferentClass::parse_label(tail.trim())?;
            let plural = class == PronounReferentClass::PluralAgents;
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::PronounRule {
                    surface: pron.to_lowercase(),
                    referent_class: class,
                    plural,
                },
                epoch,
            );
            return Some(format!(
                "learned pronoun rule {id} ({}): '{pron}' -> {:?}",
                lang.as_str(),
                class
            ));
        }

        // 9. connective '<phrase>' (`M65`)
        if let Some(rest) = body.strip_prefix("connective ") {
            let (conn, _) = extract_quoted_or_word(rest)?;
            let formatted = if conn.starts_with(',') {
                format!("{conn} ")
            } else {
                format!(", {conn} ")
            };
            let id = self.add_rule(
                lang.clone(),
                GrammarRuleKind::ClauseConnectiveRule {
                    connective: formatted,
                },
                epoch,
            );
            return Some(format!(
                "learned connective rule {id} ({}): '{conn}'",
                lang.as_str()
            ));
        }

        // 10. question '<phrase>' -> <intent> (`M65`)
        if let Some(rest) = body.strip_prefix("question ") {
            let (phrase, tail) = extract_quoted_or_word(rest)?;
            let intent_raw = tail.trim().strip_prefix("->")?.trim();
            let (intent, _) = extract_quoted_or_word(intent_raw)?;
            let cue_tokens: Vec<String> = phrase
                .split_whitespace()
                .map(|s| s.to_lowercase())
                .collect();
            if !cue_tokens.is_empty() {
                let id = self.add_rule(
                    lang.clone(),
                    GrammarRuleKind::QuestionSchemaRule {
                        cue_tokens,
                        intent: intent.to_lowercase(),
                    },
                    epoch,
                );
                return Some(format!(
                    "learned question rule {id} ({}): '{phrase}' -> '{intent}'",
                    lang.as_str()
                ));
            }
        }

        None
    }

    /// Induces a `CaseMarkerRole` rule automatically from a paired `(clause, target_noun, case, role)`
    /// observation by inspecting the immediately preceding marker token.
    pub fn induce_case_rule_from_example(
        &mut self,
        lang: &LanguageTag,
        clause: &str,
        target_noun: &str,
        case_tag: GrammaticalCase,
        role: ThematicRole,
        epoch: u64,
    ) -> Option<String> {
        let toks = tokenize_words(clause);
        let tgt = target_noun.trim().to_lowercase();
        let pos = toks.iter().position(|t| *t == tgt)?;
        if pos == 0 {
            return None;
        }
        let marker = toks[pos - 1].clone();
        if marker.is_empty() {
            return None;
        }
        Some(self.add_rule(
            lang.clone(),
            GrammarRuleKind::CaseMarkerRole {
                marker,
                case_tag,
                role,
                requires_following_noun: true,
            },
            epoch,
        ))
    }

    /// System-2 deliberate morphosyntactic parser: resolves thematic roles strictly from the
    /// active declarative rules for `lang` (ZERO hardcoded language-specific branches!).
    pub fn parse_clause_roles(
        &mut self,
        lang: &LanguageTag,
        clause: &str,
        epoch: u64,
    ) -> Option<GrammarParseResult> {
        let toks = tokenize_words(clause);
        if toks.len() < 2 {
            return None;
        }

        // Snapshot active morphosyntactic rules for `lang`.
        let mut prep_rules: Vec<(String, String, GrammaticalCase, ThematicRole)> = Vec::new();
        let mut marker_rules: Vec<(String, String, GrammaticalCase, ThematicRole)> = Vec::new();
        let mut known_markers: HashSet<String> = HashSet::new();

        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            match &r.kind {
                GrammarRuleKind::PrepositionCaseRule {
                    preposition,
                    governs_case,
                    role,
                } => {
                    prep_rules.push((r.id.clone(), preposition.clone(), *governs_case, *role));
                }
                GrammarRuleKind::CaseMarkerRole {
                    marker,
                    case_tag,
                    role,
                    ..
                } => {
                    known_markers.insert(marker.clone());
                    marker_rules.push((r.id.clone(), marker.clone(), *case_tag, *role));
                }
                _ => {}
            }
        }
        if prep_rules.is_empty() && marker_rules.is_empty() {
            return None;
        }

        let mut consumed = vec![false; toks.len()];
        let mut bindings: Vec<GrammarParseBinding> = Vec::new();
        let mut applied_ids: Vec<String> = Vec::new();

        // Pass 1: Preposition government (`prep + optional_article + noun`) takes precedence
        // over bare article markers so e.g. `mit dem Messer` binds to Instrument, not Recipient.
        for i in 0..toks.len() {
            if consumed[i] {
                continue;
            }
            if let Some((rid, _, gov_case, role)) =
                prep_rules.iter().find(|(_, p, _, _)| *p == toks[i])
            {
                let (noun_idx, mark_idx) = if i + 2 < toks.len() && known_markers.contains(&toks[i + 1]) {
                    (i + 2, Some(i + 1))
                } else if i + 1 < toks.len() {
                    (i + 1, None)
                } else {
                    continue;
                };
                if consumed[noun_idx] {
                    continue;
                }
                consumed[i] = true;
                if let Some(mi) = mark_idx {
                    consumed[mi] = true;
                }
                consumed[noun_idx] = true;
                bindings.push(GrammarParseBinding {
                    surface: toks[noun_idx].clone(),
                    token_index: noun_idx,
                    case_tag: *gov_case,
                    role: *role,
                    rule_id: rid.clone(),
                });
                if !applied_ids.contains(rid) {
                    applied_ids.push(rid.clone());
                }
            }
        }

        // Pass 2: Explicit case markers (`marker + following_noun`).
        for i in 0..toks.len().saturating_sub(1) {
            if consumed[i] || consumed[i + 1] {
                continue;
            }
            if let Some((rid, _, case_tag, role)) =
                marker_rules.iter().find(|(_, m, _, _)| *m == toks[i])
            {
                let noun_idx = i + 1;
                // Skip if the token after the marker is itself another marker or preposition.
                if known_markers.contains(&toks[noun_idx])
                    || prep_rules.iter().any(|(_, p, _, _)| *p == toks[noun_idx])
                {
                    continue;
                }
                consumed[i] = true;
                consumed[noun_idx] = true;
                bindings.push(GrammarParseBinding {
                    surface: toks[noun_idx].clone(),
                    token_index: noun_idx,
                    case_tag: *case_tag,
                    role: *role,
                    rule_id: rid.clone(),
                });
                if !applied_ids.contains(rid) {
                    applied_ids.push(rid.clone());
                }
            }
        }

        if bindings.is_empty() {
            return None;
        }
        bindings.sort_by_key(|b| b.token_index);

        // Exercise applied rules to grow spaced-repetition stability & entrenchment.
        let min_gap = DeepSleepGateConfig::default().min_spacing_gap;
        for rid in &applied_ids {
            self.exercise_rule(rid, epoch, true, min_gap);
        }

        let mut res = GrammarParseResult {
            lang: lang.clone(),
            bindings: bindings.clone(),
            agent: None,
            patient: None,
            recipient: None,
            location: None,
            instrument: None,
            applied_rule_ids: applied_ids,
        };
        for b in &bindings {
            match b.role {
                ThematicRole::Agent if res.agent.is_none() => res.agent = Some(b.surface.clone()),
                ThematicRole::Patient if res.patient.is_none() => {
                    res.patient = Some(b.surface.clone())
                }
                ThematicRole::Recipient if res.recipient.is_none() => {
                    res.recipient = Some(b.surface.clone())
                }
                ThematicRole::Location if res.location.is_none() => {
                    res.location = Some(b.surface.clone())
                }
                ThematicRole::Instrument if res.instrument.is_none() => {
                    res.instrument = Some(b.surface.clone())
                }
                _ => {}
            }
        }
        Some(res)
    }

    /// Declarative contraction lookup (replaces hardcoded `EN_CONTRACTIONS`/`PT_CONTRACTIONS`).
    pub fn lookup_contraction(&self, lang: &LanguageTag, tok_lower: &str) -> Option<&str> {
        if let Some(exp) = self.rules.iter().find_map(|r| {
            if r.retracted || r.lang != *lang {
                return None;
            }
            match &r.kind {
                GrammarRuleKind::ContractionRule { surface, expansion }
                    if surface == tok_lower =>
                {
                    Some(expansion.as_str())
                }
                _ => None,
            }
        }) {
            return Some(exp);
        }
        if lang.as_str() != "en" {
            return self.rules.iter().find_map(|r| {
                if r.retracted || r.lang.as_str() != "en" {
                    return None;
                }
                match &r.kind {
                    GrammarRuleKind::ContractionRule { surface, expansion }
                        if surface == tok_lower =>
                    {
                        Some(expansion.as_str())
                    }
                    _ => None,
                }
            });
        }
        None
    }

    /// Declarative typed-relation pattern matcher (replaces hardcoded `TYPED_RELATION_PATTERNS`
    /// and `NEGATED_RELATION_PATTERNS` in `discourse.rs`). Matches longest pattern first so
    /// `"is not located in"` precedes `"is not in"` and `"is not"`.
    pub fn match_relation_pattern(
        &self,
        lang: &LanguageTag,
        tokens: &[String],
        negated: bool,
    ) -> Option<(usize, usize, SemanticRelationKind)> {
        let mut candidates: Vec<(&[String], SemanticRelationKind, bool)> = self
            .rules
            .iter()
            .filter_map(|r| {
                if r.retracted {
                    return None;
                }
                match &r.kind {
                    GrammarRuleKind::RelationPatternRule {
                        pattern_tokens,
                        relation,
                        negated: neg,
                    } if *neg == negated && !pattern_tokens.is_empty() => {
                        let lang_match = r.lang == *lang;
                        let fallback_ok = r.lang.as_str() == "en" || r.lang.as_str() == "pt";
                        (lang_match || fallback_ok).then_some((
                            pattern_tokens.as_slice(),
                            *relation,
                            lang_match,
                        ))
                    }
                    _ => None,
                }
            })
            .collect();

        // Longest pattern first, breaking ties in favor of exact `lang` match.
        candidates.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| b.2.cmp(&a.2)));

        for (pat_words, rel_kind, _) in candidates {
            let plen = pat_words.len();
            if tokens.len() < plen + 2 {
                continue;
            }
            for start in 1..=(tokens.len() - plen - 1) {
                if pat_words
                    .iter()
                    .enumerate()
                    .all(|(k, pw)| tokens[start + k] == *pw)
                {
                    return Some((start, start + plen, rel_kind));
                }
            }
        }
        None
    }

    /// Returns active clause-splitting connectives for `lang` (plus seeded EN/PT fallbacks when
    /// present in `self.rules`; returns empty on an empty store).
    pub fn clause_connectives(&self, lang: &LanguageTag) -> Vec<&str> {
        let mut exact = Vec::new();
        let mut fallback = Vec::new();
        for r in &self.rules {
            if r.retracted {
                continue;
            }
            if let GrammarRuleKind::ClauseConnectiveRule { connective } = &r.kind {
                if r.lang == *lang {
                    if !exact.contains(&connective.as_str()) {
                        exact.push(connective.as_str());
                    }
                } else if (r.lang.as_str() == "en" || r.lang.as_str() == "pt")
                    && !fallback.contains(&connective.as_str())
                {
                    fallback.push(connective.as_str());
                }
            }
        }
        for c in fallback {
            if !exact.contains(&c) {
                exact.push(c);
            }
        }
        exact
    }

    /// Declarative anaphoric pronoun lookup (`M65`): exact `lang` match first, then EN/PT rules
    /// ONLY if present in `self.rules` (returns `None` on an empty store).
    pub fn lookup_pronoun(
        &self,
        lang: &LanguageTag,
        tok_lower: &str,
    ) -> Option<(PronounReferentClass, bool)> {
        if let Some(hit) = self.rules.iter().find_map(|r| {
            if r.retracted || r.lang != *lang {
                return None;
            }
            match &r.kind {
                GrammarRuleKind::PronounRule {
                    surface,
                    referent_class,
                    plural,
                } if surface == tok_lower => Some((*referent_class, *plural)),
                _ => None,
            }
        }) {
            return Some(hit);
        }
        self.rules.iter().find_map(|r| {
            if r.retracted || (r.lang.as_str() != "en" && r.lang.as_str() != "pt") {
                return None;
            }
            match &r.kind {
                GrammarRuleKind::PronounRule {
                    surface,
                    referent_class,
                    plural,
                } if surface == tok_lower => Some((*referent_class, *plural)),
                _ => None,
            }
        })
    }

    /// Declarative coordinating conjunction used when joining plural antecedents (`M65`).
    pub fn plural_conjunction(&self, lang: &LanguageTag) -> Option<&str> {
        if let Some(hit) = self.rules.iter().find_map(|r| {
            if r.retracted || r.lang != *lang {
                return None;
            }
            match &r.kind {
                GrammarRuleKind::ConjunctionRule { surface } => Some(surface.as_str()),
                _ => None,
            }
        }) {
            return Some(hit);
        }
        self.rules.iter().find_map(|r| {
            if r.retracted || r.lang.as_str() != "en" {
                return None;
            }
            match &r.kind {
                GrammarRuleKind::ConjunctionRule { surface } => Some(surface.as_str()),
                _ => None,
            }
        })
    }

    /// Returns `true` if the token window matches a declarative [`GrammarRuleKind::DummyCopulaRule`].
    pub fn is_dummy_copula(
        &self,
        lang: &LanguageTag,
        prev: Option<&str>,
        cur: &str,
        next1: Option<&str>,
        next2: Option<&str>,
        idx: usize,
    ) -> bool {
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            if !lang_ok {
                return false;
            }
            match &r.kind {
                GrammarRuleKind::DummyCopulaRule {
                    pronoun,
                    copula,
                    determiner,
                    inverted_question,
                } => {
                    if pronoun != cur {
                        return false;
                    }
                    if *inverted_question {
                        idx > 0 && idx <= 2 && prev == Some(copula.as_str())
                    } else {
                        next1 == Some(copula.as_str())
                            && determiner.as_deref().is_none_or(|d| next2 == Some(d))
                    }
                }
                _ => false,
            }
        })
    }

    /// Returns `true` if `tok_lower` is an active [`GrammarRuleKind::DeterminerRule`] for `lang`
    /// (or seeded EN/PT when present in `self.rules`).
    pub fn is_determiner(&self, lang: &LanguageTag, tok_lower: &str) -> bool {
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            lang_ok
                && matches!(
                    &r.kind,
                    GrammarRuleKind::DeterminerRule { surface } if surface == tok_lower
                )
        })
    }

    /// Strips a single leading declarative determiner from `tokens` if present.
    pub fn strip_leading_determiner<'a>(
        &self,
        lang: &LanguageTag,
        tokens: &'a [String],
    ) -> &'a [String] {
        if let Some(first) = tokens.first() {
            if self.is_determiner(lang, first.as_str()) {
                return &tokens[1..];
            }
        }
        tokens
    }

    /// Returns `true` if `tok_lower` is an active [`GrammarRuleKind::NegationCueRule`].
    pub fn is_negation_cue(&self, lang: &LanguageTag, tok_lower: &str) -> bool {
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            lang_ok
                && matches!(
                    &r.kind,
                    GrammarRuleKind::NegationCueRule { surface } if surface == tok_lower
                )
        })
    }

    /// Returns `true` if any token in `tokens` matches an active [`GrammarRuleKind::NegationCueRule`].
    pub fn contains_negation_cue(&self, lang: &LanguageTag, tokens: &[String]) -> bool {
        tokens.iter().any(|t| self.is_negation_cue(lang, t.as_str()))
    }

    /// Returns `true` if `tokens` starts with any active [`GrammarRuleKind::QuestionSchemaRule`] cue.
    pub fn is_question_cue(&self, lang: &LanguageTag, tokens: &[String]) -> bool {
        if tokens.is_empty() {
            return false;
        }
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            if !lang_ok {
                return false;
            }
            match &r.kind {
                GrammarRuleKind::QuestionSchemaRule { cue_tokens, .. }
                    if !cue_tokens.is_empty() && tokens.len() >= cue_tokens.len() =>
                {
                    cue_tokens
                        .iter()
                        .enumerate()
                        .all(|(i, c)| tokens[i] == *c)
                }
                _ => false,
            }
        })
    }

    /// Returns `true` if `tok_lower` is a single-token relational cue (e.g. `"is"`, `"é"`, `"es"`, `"ist"`).
    pub fn is_single_token_relation_cue(&self, lang: &LanguageTag, tok_lower: &str) -> bool {
        self.rules.iter().any(|r| {
            if r.retracted || r.lang != *lang {
                return false;
            }
            matches!(
                &r.kind,
                GrammarRuleKind::RelationPatternRule { pattern_tokens, .. }
                    if pattern_tokens.len() == 1 && pattern_tokens[0] == tok_lower
            )
        })
    }

    /// Returns `true` if `tok_lower` is an active pronoun or single-token question cue for `lang`.
    pub fn is_pronoun_or_interrogative(&self, lang: &LanguageTag, tok_lower: &str) -> bool {
        if self.lookup_pronoun(lang, tok_lower).is_some() {
            return true;
        }
        if self.looks_like_question_cue_typo(lang, tok_lower) {
            return true;
        }
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            lang_ok
                && matches!(
                    &r.kind,
                    GrammarRuleKind::QuestionSchemaRule { cue_tokens, .. }
                        if cue_tokens.len() == 1 && cue_tokens[0] == tok_lower
                )
        })
    }

    /// Data-driven detection of dropped-space or single-edit typos of multi-word question cues
    /// (e.g. `"oque"` from `"o que"`, `"whatis"` from `"what is"`, `"quees"` from `"que es"`,
    /// `"wasist"` from `"was ist"`, `M97`).
    pub fn looks_like_question_cue_typo(&self, lang: &LanguageTag, tok_lower: &str) -> bool {
        let tok = neuroaxis_core::normalize_token(tok_lower);
        let tok_len = tok.chars().count();
        if tok_len < 4 {
            return false;
        }
        self.rules.iter().any(|r| {
            if r.retracted {
                return false;
            }
            let lang_ok = r.lang == *lang || r.lang.as_str() == "en" || r.lang.as_str() == "pt";
            if !lang_ok {
                return false;
            }
            match &r.kind {
                GrammarRuleKind::QuestionSchemaRule { cue_tokens, .. } if cue_tokens.len() >= 2 => {
                    let joined: String = cue_tokens
                        .iter()
                        .map(|t| neuroaxis_core::normalize_token(t))
                        .collect();
                    let j_len = joined.chars().count();
                    if j_len < 4 {
                        return false;
                    }
                    tok == joined
                        || (tok_len >= 5 && j_len >= 5 && edit_distance_le_one(&tok, &joined))
                }
                _ => false,
            }
        })
    }

    /// Matches the longest specific [`GrammarRuleKind::QuestionSchemaRule`] prefix for `lang`,
    /// returning `(prefix_len, intent)` for emergent L3 Q&A (`M65`).
    pub fn match_question_schema<'a>(
        &'a self,
        lang: &LanguageTag,
        tokens: &[String],
    ) -> Option<(usize, &'a str)> {
        let mut best: Option<(usize, &str)> = None;
        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            if let GrammarRuleKind::QuestionSchemaRule { cue_tokens, intent } = &r.kind {
                if cue_tokens.is_empty() || intent == "query" || tokens.len() <= cue_tokens.len() {
                    continue;
                }
                if cue_tokens
                    .iter()
                    .enumerate()
                    .all(|(i, c)| tokens[i] == *c)
                    && best.is_none_or(|(bl, _)| cue_tokens.len() > bl)
                {
                    best = Some((cue_tokens.len(), intent.as_str()));
                }
            }
        }
        best
    }

    /// Returns the highest-entrenchment active [`GrammarRuleKind::RelationPatternRule`] surface
    /// phrase in `lang` for emergent verbalization (`M65`).
    pub fn best_relation_pattern_for(
        &self,
        lang: &LanguageTag,
        rel: SemanticRelationKind,
        negated: bool,
    ) -> Option<String> {
        let mut best: Option<(&[String], f32)> = None;
        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            if let GrammarRuleKind::RelationPatternRule {
                pattern_tokens,
                relation,
                negated: neg,
            } = &r.kind
            {
                if *relation == rel && *neg == negated && !pattern_tokens.is_empty() {
                    let score = r.entrenchment + 0.01 * (r.correct_applications as f32);
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((pattern_tokens.as_slice(), score));
                    }
                }
            }
        }
        best.map(|(toks, _)| toks.join(" "))
    }

    /// Returns all active statistically discovered morphological suffixes for `lang` (`M65`).
    pub fn morphology_suffixes_for(&self, lang: &LanguageTag) -> Vec<&str> {
        let mut out = Vec::new();
        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            if let GrammarRuleKind::MorphologySuffixRule { suffix } = &r.kind {
                if !out.contains(&suffix.as_str()) {
                    out.push(suffix.as_str());
                }
            }
        }
        out
    }

    /// Evaluates whether `surface` matches an active declarative `AbstractNominalCueRule`
    /// for `lang` (or any active rule when `lang` is `None`) (`M137`).
    pub fn is_abstract_nominal_surface(&self, lang: Option<&LanguageTag>, surface: &str) -> bool {
        let s = surface.trim().to_lowercase();
        let char_len = s.chars().count();
        if char_len < 2 || s.contains('_') {
            return false;
        }
        for r in &self.rules {
            if r.retracted {
                continue;
            }
            if let Some(target_lang) = lang {
                if r.lang != *target_lang {
                    continue;
                }
            }
            if let GrammarRuleKind::AbstractNominalCueRule {
                suffixes,
                stems,
                concrete_exceptions,
            } = &r.kind
            {
                if stems.iter().any(|st| st == &s) {
                    return true;
                }
                if concrete_exceptions
                    .iter()
                    .any(|ex| ex == &s || (ex.len() >= 4 && s.ends_with(ex.as_str())))
                {
                    continue;
                }
                if char_len >= 6
                    && suffixes.iter().any(|suf| {
                        let min_len = if matches!(suf.as_str(), "fia" | "ica" | "ia") {
                            7
                        } else {
                            6
                        };
                        char_len >= min_len && s.ends_with(suf.as_str())
                    })
                {
                    return true;
                }
            }
        }
        false
    }

    /// Extracts `(lang -> AbstractNominalCues)` from active `AbstractNominalCueRule` entries.
    pub fn abstract_nominal_rules_snapshot(
        &self,
    ) -> std::collections::HashMap<String, AbstractNominalCues> {
        let mut out: std::collections::HashMap<String, AbstractNominalCues> =
            std::collections::HashMap::new();
        for r in &self.rules {
            if r.retracted {
                continue;
            }
            if let GrammarRuleKind::AbstractNominalCueRule {
                suffixes,
                stems,
                concrete_exceptions,
            } = &r.kind
            {
                let entry = out.entry(r.lang.as_str().to_string()).or_default();
                for s in suffixes {
                    if !entry.0.contains(s) {
                        entry.0.push(s.clone());
                    }
                }
                for st in stems {
                    if !entry.1.contains(st) {
                        entry.1.push(st.clone());
                    }
                }
                for ex in concrete_exceptions {
                    if !entry.2.contains(ex) {
                        entry.2.push(ex.clone());
                    }
                }
            }
        }
        out
    }

    /// Saves this declarative grammar store atomically as JSON (`M65` session persistence).
    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    WorkspaceError::Store(format!("failed creating grammar dir: {e}"))
                })?;
            }
        }
        let tmp = path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing grammar rules: {e}"))
        })?;
        fs::write(&tmp, bytes)
            .map_err(|e| WorkspaceError::Store(format!("failed writing grammar rules: {e}")))?;
        fs::rename(&tmp, path)
            .map_err(|e| WorkspaceError::Store(format!("failed renaming grammar rules: {e}")))?;
        Ok(())
    }

    /// Returns whether attributive modifiers follow the head noun in `lang`
    /// (`true` when the highest-confidence active `NounModifierOrderRule` says so).
    pub fn is_post_nominal(&self, lang: &LanguageTag) -> bool {
        let mut best: Option<(bool, f32)> = None;
        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            if let GrammarRuleKind::NounModifierOrderRule { post_nominal } = &r.kind {
                let score = r.confidence + r.entrenchment * 0.25;
                if best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((*post_nominal, score));
                }
            }
        }
        best.map(|(v, _)| v).unwrap_or(false)
    }

    /// Returns the highest-confidence active `StatusPhraseRule` template matching `(lang, key)`.
    pub fn status_phrase(&self, lang: &LanguageTag, key: &str) -> Option<&str> {
        let mut best: Option<(&str, f32)> = None;
        for r in &self.rules {
            if r.retracted || r.lang != *lang {
                continue;
            }
            if let GrammarRuleKind::StatusPhraseRule { key: rk, template } = &r.kind {
                if rk == key {
                    let score = r.confidence + r.entrenchment * 0.25;
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((template.as_str(), score));
                    }
                }
            }
        }
        best.map(|(s, _)| s)
    }

    fn normalize_pragmatic_text(text: &str) -> String {
        text.trim()
            .to_lowercase()
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c.is_whitespace() || c == '\'' {
                    c
                } else {
                    ' '
                }
            })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Returns `true` iff any active `PragmaticCueRule` for `(lang, intent)` matches `text`
    /// on a whole-phrase boundary (`M124-7`). Returns `false` on an empty store.
    pub fn matches_pragmatic_cue(&self, lang: &LanguageTag, text: &str, intent: &str) -> bool {
        let collapsed = Self::normalize_pragmatic_text(text);
        if collapsed.is_empty() {
            return false;
        }
        self.rules.iter().any(|r| {
            if r.retracted || r.lang != *lang {
                return false;
            }
            if let GrammarRuleKind::PragmaticCueRule {
                phrase,
                intent: r_intent,
            } = &r.kind
            {
                if r_intent != intent {
                    return false;
                }
                let p = Self::normalize_pragmatic_text(phrase);
                if p.is_empty() {
                    return false;
                }
                collapsed == p
                    || collapsed.starts_with(&format!("{p} "))
                    || collapsed.ends_with(&format!(" {p}"))
                    || collapsed.contains(&format!(" {p} "))
            } else {
                false
            }
        })
    }

    /// Returns `true` when `text` is a short (`<= 12` words) greeting or wellbeing cue in `lang`.
    pub fn is_social_or_greeting(&self, lang: &LanguageTag, text: &str) -> bool {
        let collapsed = Self::normalize_pragmatic_text(text);
        if collapsed.is_empty() || collapsed.split_whitespace().count() > 12 {
            return false;
        }
        self.matches_pragmatic_cue(lang, &collapsed, "social_greeting")
            || self.matches_pragmatic_cue(lang, &collapsed, "wellbeing_query")
    }

    /// Returns `true` when `text` matches a declarative wellbeing cue in `lang`.
    pub fn is_wellbeing_query(&self, lang: &LanguageTag, text: &str) -> bool {
        self.matches_pragmatic_cue(lang, text, "wellbeing_query")
    }

    /// Returns `true` when `text` starts with or equals a declarative follow-up elaboration cue in `lang`.
    pub fn is_followup_elaborate(&self, lang: &LanguageTag, text: &str) -> bool {
        let collapsed = Self::normalize_pragmatic_text(text);
        if collapsed.is_empty() {
            return false;
        }
        self.rules.iter().any(|r| {
            if r.retracted || r.lang != *lang {
                return false;
            }
            if let GrammarRuleKind::PragmaticCueRule {
                phrase,
                intent: r_intent,
            } = &r.kind
            {
                if r_intent != "followup_elaborate" {
                    return false;
                }
                let p = Self::normalize_pragmatic_text(phrase);
                !p.is_empty() && (collapsed == p || collapsed.starts_with(&p))
            } else {
                false
            }
        })
    }

    /// Returns all active `PragmaticCueRule` phrases for `(lang, intent)` (zero hardcoded fallback).
    pub fn pragmatic_phrases_for(&self, lang: &LanguageTag, intent: &str) -> Vec<&str> {
        self.rules
            .iter()
            .filter_map(|r| {
                if r.retracted || r.lang != *lang {
                    return None;
                }
                match &r.kind {
                    GrammarRuleKind::PragmaticCueRule {
                        phrase,
                        intent: r_intent,
                    } if r_intent == intent => Some(phrase.as_str()),
                    _ => None,
                }
            })
            .collect()
    }

    /// Returns `(phrase, intent_suffix)` for active `PragmaticCueRule`s in `lang` whose `intent`
    /// begins with `intent_prefix` (e.g. `"personal_emotion:"`).
    pub fn pragmatic_entries_with_prefix<'a>(
        &'a self,
        lang: &LanguageTag,
        intent_prefix: &str,
    ) -> Vec<(&'a str, &'a str)> {
        self.rules
            .iter()
            .filter_map(|r| {
                if r.retracted || r.lang != *lang {
                    return None;
                }
                match &r.kind {
                    GrammarRuleKind::PragmaticCueRule { phrase, intent } => intent
                        .strip_prefix(intent_prefix)
                        .map(|suffix| (phrase.as_str(), suffix)),
                    _ => None,
                }
            })
            .collect()
    }

    /// Loads a saved [`GrammarRuleStore`] JSON checkpoint if present, or returns an empty store.
    pub fn load_checkpoint_or_empty(path: &Path) -> Self {
        if path.is_file() {
            Self::load_json(path).unwrap_or_else(|_| Self::new_empty())
        } else {
            Self::new_empty()
        }
    }

    /// Loads a saved [`GrammarRuleStore`] JSON checkpoint if present (preserving custom rules), or
    /// initializes a fresh store with seeded EN/PT bootstrap defaults.
    pub fn load_checkpoint_or_bootstrap(path: &Path) -> Self {
        if path.is_file() {
            Self::load_json(path).unwrap_or_else(|_| Self::with_seeded_en_pt_defaults())
        } else {
            Self::with_seeded_en_pt_defaults()
        }
    }

    /// Loads a previously saved [`GrammarRuleStore`] JSON file.
    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed reading grammar rules '{}': {e}",
                path.display()
            ))
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed parsing grammar rules '{}': {e}",
                path.display()
            ))
        })
    }
}

/// Process-wide default declarative EN/PT rule store for legacy `discourse.rs` helpers.
pub fn default_grammar_rule_store() -> &'static GrammarRuleStore {
    static STORE: OnceLock<GrammarRuleStore> = OnceLock::new();
    STORE.get_or_init(GrammarRuleStore::with_seeded_en_pt_defaults)
}

fn extract_quoted_or_word(s: &str) -> Option<(String, &str)> {
    let t = s.trim_start();
    if let Some(after) = t.strip_prefix('\'') {
        let end = after.find('\'')?;
        return Some((after[..end].trim().to_string(), &after[end + 1..]));
    }
    if let Some(after) = t.strip_prefix('"') {
        let end = after.find('"')?;
        return Some((after[..end].trim().to_string(), &after[end + 1..]));
    }
    let end = t.find(char::is_whitespace).unwrap_or(t.len());
    let tok = t[..end].trim();
    (!tok.is_empty()).then(|| (tok.to_string(), &t[end..]))
}

fn parse_relation_kind_label(s: &str) -> Option<SemanticRelationKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "hypernym" | "is_a" | "isa" => Some(SemanticRelationKind::Hypernym),
        "hyponym" => Some(SemanticRelationKind::Hyponym),
        "has_property" | "hasproperty" | "property" => Some(SemanticRelationKind::HasProperty),
        "part_of" | "partof" => Some(SemanticRelationKind::PartOf),
        "located_in" | "locatedin" | "location" => Some(SemanticRelationKind::LocatedIn),
        "causes" | "cause" => Some(SemanticRelationKind::Causes),
        "used_for" | "usedfor" => Some(SemanticRelationKind::UsedFor),
        "depends_on" | "dependson" => Some(SemanticRelationKind::DependsOn),
        "similar" => Some(SemanticRelationKind::Similar),
        "antonym" => Some(SemanticRelationKind::Antonym),
        _ => None,
    }
}

/// Returns `true` if `a` and `b` are within Levenshtein edit distance `<= 1` (ASCII/Unicode char-safe).
fn edit_distance_le_one(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let (al, bl) = (ac.len(), bc.len());
    if al.abs_diff(bl) > 1 {
        return false;
    }
    if al == bl {
        return ac.iter().zip(bc.iter()).filter(|(x, y)| x != y).count() <= 1;
    }
    let (short, long) = if al < bl { (&ac, &bc) } else { (&bc, &ac) };
    let (mut i, mut j, mut edits) = (0usize, 0usize, 0usize);
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            j += 1;
        }
    }
    true
}

#[cfg(test)]
mod m97_seed_merge_tests {
    use super::*;

    #[test]
    fn m97_merge_missing_seeded_defaults_updates_older_store_without_l3() {
        let mut old = GrammarRuleStore::new_empty();
        let added = old.merge_missing_seeded_defaults();
        assert!(added > 0);
        assert_eq!(
            old.lookup_pronoun(&LanguageTag::pt(), "eu"),
            Some((PronounReferentClass::FirstPersonSpeaker, false))
        );
        assert!(old.status_phrase(&LanguageTag::pt(), "clarify_unknown").is_some());
        assert!(old.rules_for_lang(&LanguageTag::new("de")).is_empty());
        assert!(old.rules_for_lang(&LanguageTag::new("es")).is_empty());
        // Idempotent on second call.
        assert_eq!(old.merge_missing_seeded_defaults(), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_store_has_zero_german_rules_and_learns_dative_accusative_from_scratch() {
        let mut store = GrammarRuleStore::new_empty();
        let de = LanguageTag::new("de");
        assert!(store.rules_for_lang(&de).is_empty());
        assert!(!store.has_morphosyntactic_rules_for(&de));

        // Teach German Nominativ/Akkusativ/Dativ + prepositions explicitly in System 2.
        let lessons = [
            "grammar rule de: marker 'der' marks nominative agent",
            "grammar rule de: marker 'den' marks accusative patient",
            "grammar rule de: marker 'dem' marks dative recipient",
            "grammar rule de: marker 'das' marks accusative patient",
            "grammar rule de: preposition 'mit' governs dative instrument",
            "grammar rule de: preposition 'zu' governs dative location",
        ];
        for (i, lesson) in lessons.iter().enumerate() {
            assert!(
                store.try_teach_grammar_rule(&de, lesson, i as u64 + 1).is_some(),
                "failed teaching: {lesson}"
            );
        }

        // Unseen German probes including scrambled OVS & Dat-first order!
        #[allow(clippy::type_complexity)]
        let probes: &[(&str, Option<&str>, Option<&str>, Option<&str>)] = &[
            ("Der Hund beißt den Mann", Some("hund"), Some("mann"), None),
            ("Den Mann beißt der Hund", Some("hund"), Some("mann"), None),
            ("Der Lehrer gibt dem Kind den Apfel", Some("lehrer"), Some("apfel"), Some("kind")),
            ("Dem Kind gibt der Lehrer den Apfel", Some("lehrer"), Some("apfel"), Some("kind")),
            ("Den Ball wirft der Junge dem Freund", Some("junge"), Some("ball"), Some("freund")),
            ("Der Koch schneidet das Brot mit dem Messer", Some("koch"), Some("brot"), None),
        ];
        let mut hits = 0usize;
        for (idx, &(clause, exp_ag, exp_pat, exp_rec)) in probes.iter().enumerate() {
            let parsed = store
                .parse_clause_roles(&de, clause, 20 + (idx as u64) * 3)
                .expect("parsed German clause");
            if parsed.agent.as_deref() == exp_ag
                && parsed.patient.as_deref() == exp_pat
                && parsed.recipient.as_deref() == exp_rec
            {
                hits += 1;
            }
        }
        assert_eq!(hits, probes.len());
        let prep_check = store
            .parse_clause_roles(&de, "Der Koch schneidet das Brot mit dem Messer", 100)
            .expect("instrument check");
        assert_eq!(prep_check.instrument.as_deref(), Some("messer"));
    }

    #[test]
    fn deep_sleep_entrenchment_gate_blocks_unentrenched_and_passes_spaced_rules() {
        let mut store = GrammarRuleStore::new_empty();
        let de = LanguageTag::new("de");
        let gate = DeepSleepGateConfig::default();

        let id_spaced = store.add_rule(
            de.clone(),
            GrammarRuleKind::CaseMarkerRole {
                marker: "dem".to_string(),
                case_tag: GrammaticalCase::Dative,
                role: ThematicRole::Recipient,
                requires_following_noun: true,
            },
            1,
        );
        let id_fresh = store.add_rule(
            de.clone(),
            GrammarRuleKind::CaseMarkerRole {
                marker: "des".to_string(),
                case_tag: GrammaticalCase::Genitive,
                role: ThematicRole::Modifier,
                requires_following_noun: true,
            },
            10,
        );

        // Massed rehearsal on same epoch must NOT pass spaced gate!
        for _ in 0..5 {
            store.exercise_rule(&id_fresh, 10, true, gate.min_spacing_gap);
        }
        // Spaced rehearsal across epochs passes gate!
        store.exercise_rule(&id_spaced, 4, true, gate.min_spacing_gap);
        store.exercise_rule(&id_spaced, 8, true, gate.min_spacing_gap);
        store.exercise_rule(&id_spaced, 12, true, gate.min_spacing_gap);

        let (ready, blocked) = store.ready_rules_for_deep_sleep(&gate);
        assert!(ready.iter().any(|r| r.id == id_spaced));
        assert!(blocked.iter().any(|r| r.id == id_fresh));
    }

    #[test]
    fn seeded_en_pt_defaults_retire_majority_of_hardcoded_surface_tables() {
        let store = GrammarRuleStore::with_seeded_en_pt_defaults();
        assert_eq!(store.retired_surface_table_count(), 4);
        assert_eq!(store.total_surface_table_count(), 4);
        assert!((store.retired_surface_fraction() - 1.0).abs() < 1e-6);
        assert_eq!(store.lookup_contraction(&LanguageTag::en(), "isn't"), Some("is not"));
        assert_eq!(store.lookup_contraction(&LanguageTag::pt(), "pra"), Some("para"));
        let toks = tokenize_words("dog is not located in kitchen");
        let m = store.match_relation_pattern(&LanguageTag::en(), &toks, true);
        assert_eq!(m, Some((1, 5, SemanticRelationKind::LocatedIn)));
        assert!(store.is_determiner(&LanguageTag::en(), "the"));
        assert!(store.is_negation_cue(&LanguageTag::pt(), "não"));
        assert!(store.lookup_pronoun(&LanguageTag::en(), "he").is_some());
        assert!(store.rules_for_lang(&LanguageTag::new("de")).is_empty());
        assert!(store.rules_for_lang(&LanguageTag::new("es")).is_empty());
    }

    #[test]
    fn empty_store_has_zero_hardcoded_surface_fallbacks_for_any_language() {
        let empty = GrammarRuleStore::new_empty();
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let es = LanguageTag::new("es");
        let de = LanguageTag::new("de");
        assert_eq!(empty.active_rule_count(), 0);
        assert!(empty.clause_connectives(&en).is_empty());
        assert!(empty.lookup_pronoun(&en, "he").is_none());
        assert!(empty.lookup_pronoun(&pt, "ele").is_none());
        assert!(empty.plural_conjunction(&en).is_none());
        assert!(!empty.is_determiner(&en, "the"));
        assert!(!empty.is_negation_cue(&en, "not"));
        assert!(!empty.is_question_cue(&en, &tokenize_words("what is dog")));
        assert!(empty.rules_for_lang(&es).is_empty());
        assert!(empty.rules_for_lang(&de).is_empty());
    }
}
