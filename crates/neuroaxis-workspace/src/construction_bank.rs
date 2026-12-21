//! Milestone 99 (`DIALOGUE-3`, `R-247`, `R-248`): Episodic Construction Bank.
//!
//! Stores grounded conversational phrasing skeletons keyed by
//! `(DialogueAct, AffectBucket, ConfidenceBucket, Lang)` with optional `512d` prototype vectors.
//! At inference time, the top-k matching skeletons are compiled into masked `BD3-LM` canvases
//! where `{SLOT_k}` tokens map to locked `Plane-3` copy tokens (`BPE_COPY_BASE_ID + k`) and
//! `[MASK]` tokens mark open infilling holes for neural realization.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use neuroaxis_core::{SemanticRelationKind, cosine_similarity};
use neuroaxis_grounding::{BPE_COPY_BASE_ID, BPE_MASK_ID, BPE_PAD_ID, ByteBpeTokenizer};
use serde::{Deserialize, Serialize};

use crate::discourse::DialogueAct;
use crate::inner_voice::LeveltSelfMonitor;

pub const DEFAULT_CONSTRUCTION_BANK_REL: &str = "data/checkpoints/construction_bank.json";
pub const DEFAULT_CONSTRUCTION_BANK_VERSION: &str = "m105-bank-v5";
pub const DEFAULT_CONSTRUCTION_SOURCE: &str = "m105_default";
pub const LEARNED_CONSTRUCTION_SOURCE: &str = "m100_online_consolidated";
pub const USER_TAUGHT_CONSTRUCTION_SOURCE: &str = "m106_user_taught";

/// Discourse role of a clause inside a multi-proposition reply (`M103`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClauseRole {
    Definition,
    DistinguishingProperty,
    RelationDetail,
    FollowUp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AffectBucket {
    Negative,
    Neutral,
    Positive,
}

impl AffectBucket {
    pub fn from_valence_pain_joy(valence: f32, pain: f32, joy: f32) -> Self {
        if pain >= 0.40 || valence <= -0.25 {
            Self::Negative
        } else if joy >= 0.40 || valence >= 0.25 {
            Self::Positive
        } else {
            Self::Neutral
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConfidenceBucket {
    Low,
    Medium,
    High,
}

impl ConfidenceBucket {
    pub fn from_confidence(c: f32) -> Self {
        if c < 0.45 {
            Self::Low
        } else if c < 0.78 {
            Self::Medium
        } else {
            Self::High
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstructionEntry {
    pub id: String,
    pub act: DialogueAct,
    pub affect: AffectBucket,
    pub confidence: ConfidenceBucket,
    pub lang: String,
    /// Phrasing template containing `{SLOT_0}`, `{SLOT_1}`, ... and optional `[MASK]` holes.
    pub template: String,
    #[serde(default)]
    pub prototype_key: Option<Vec<f32>>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub clause_role: Option<ClauseRole>,
    #[serde(default)]
    pub relation_hint: Option<SemanticRelationKind>,
}

/// Pre-registered `M100` (`D-096`) quarantine admission and sleep consolidation thresholds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationalConsolidationConfig {
    pub min_corroboration_count: u32,
    pub min_round_trip_cosine: f32,
    pub min_plane3_fidelity: f32,
    pub max_quarantine_entries: usize,
    pub max_learned_constructions: usize,
    pub quarantine_ttl_sleeps: u32,
}

impl Default for ConversationalConsolidationConfig {
    fn default() -> Self {
        Self {
            min_corroboration_count: 2,
            min_round_trip_cosine: 0.55,
            min_plane3_fidelity: 1.0,
            max_quarantine_entries: 128,
            max_learned_constructions: 128,
            quarantine_ttl_sleeps: 4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuarantinedConstruction {
    pub skeleton_key: String,
    pub act: DialogueAct,
    pub affect: AffectBucket,
    pub confidence: ConfidenceBucket,
    pub lang: String,
    pub template: String,
    pub corroborations: u32,
    pub mean_round_trip_cosine: f32,
    pub mean_fidelity: f32,
    pub first_epoch: u64,
    pub last_epoch: u64,
    pub sleep_age: u32,
    pub provenance: String,
    #[serde(default)]
    pub clause_role: Option<ClauseRole>,
    #[serde(default)]
    pub relation_hint: Option<SemanticRelationKind>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuarantineAdmissionResult {
    Admitted { corroborations: u32 },
    RejectedProvenance,
    RejectedEvalOverlap,
    RejectedQuality(&'static str),
    RejectedSkeleton,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructionConsolidationReport {
    pub promoted: usize,
    pub expired: usize,
    pub remaining_quarantined: usize,
    pub eval_overlap_rejected: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EpisodicConstructionBank {
    pub version: String,
    pub entries: Vec<ConstructionEntry>,
    #[serde(default)]
    pub quarantine: Vec<QuarantinedConstruction>,
    #[serde(skip)]
    recent_ids: Vec<String>,
    #[serde(skip)]
    eval_exclusion_hashes: HashSet<u64>,
    #[serde(skip)]
    pub eval_overlap_rejects: usize,
}

fn normalize_lang(lang: &str) -> String {
    lang.trim()
        .to_ascii_lowercase()
        .split(['-', '_'])
        .next()
        .unwrap_or("en")
        .to_string()
}

fn act_match_score(a: DialogueAct, b: DialogueAct) -> f32 {
    if a == b {
        1.0
    } else if matches!(
        (a, b),
        (DialogueAct::Query, DialogueAct::Assert)
            | (DialogueAct::Assert, DialogueAct::Query)
            | (DialogueAct::Query, DialogueAct::FollowUp)
            | (DialogueAct::FollowUp, DialogueAct::Query)
            | (DialogueAct::LexicalCorrect, DialogueAct::FactualCorrect)
            | (DialogueAct::FactualCorrect, DialogueAct::LexicalCorrect)
    ) {
        0.45
    } else {
        0.0
    }
}

impl EpisodicConstructionBank {
    /// Builds the default grounded multilingual (`en`, `pt`, `es`, `de`) construction bank
    /// covering all 8 `DialogueAct`s with multiple distinct natural phrasings per act/language.
    pub fn default_multilingual() -> Self {
        let mut entries = Vec::new();
        let push_entry = |entries: &mut Vec<ConstructionEntry>,
                          id: &str,
                          act: DialogueAct,
                          affect: AffectBucket,
                          confidence: ConfidenceBucket,
                          lang: &str,
                          template: &str| {
            entries.push(ConstructionEntry {
                id: id.to_string(),
                act,
                affect,
                confidence,
                lang: lang.to_string(),
                template: template.to_string(),
                prototype_key: None,
                source: DEFAULT_CONSTRUCTION_SOURCE.to_string(),
                clause_role: matches!(act, DialogueAct::Query | DialogueAct::Assert)
                    .then_some(ClauseRole::Definition),
                relation_hint: None,
            });
        };
        let push_role_entry = |entries: &mut Vec<ConstructionEntry>,
                               id: &str,
                               act: DialogueAct,
                               role: ClauseRole,
                               rel_hint: Option<SemanticRelationKind>,
                               lang: &str,
                               template: &str| {
            entries.push(ConstructionEntry {
                id: id.to_string(),
                act,
                affect: AffectBucket::Neutral,
                confidence: ConfidenceBucket::High,
                lang: lang.to_string(),
                template: template.to_string(),
                prototype_key: None,
                source: DEFAULT_CONSTRUCTION_SOURCE.to_string(),
                clause_role: Some(role),
                relation_hint: rel_hint,
            });
        };
        macro_rules! push {
            ($id:expr, $act:expr, $aff:expr, $conf:expr, $lang:expr, $tpl:expr) => {
                push_entry(&mut entries, $id, $act, $aff, $conf, $lang, $tpl)
            };
        }
        macro_rules! push_role {
            ($id:expr, $act:expr, $role:expr, $rel:expr, $lang:expr, $tpl:expr) => {
                push_role_entry(&mut entries, $id, $act, $role, $rel, $lang, $tpl)
            };
        }

        // ---- ENGLISH (en) ----
        push!("en_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "{SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "In memory, {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "I know {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "en",
            "Here, {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_q_5", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Specifically, {SLOT_0} is [MASK] {SLOT_1}.");

        push!("en_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Noted: {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "I see {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_a_3", DialogueAct::Assert, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Right, {SLOT_0} is [MASK] {SLOT_1}.");

        push!("en_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Learned: {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_t_2", DialogueAct::Teach, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Thanks, saving {SLOT_0} as [MASK] {SLOT_1}.");

        push!("en_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Using {SLOT_0} as [MASK] {SLOT_1}.");
        push!("en_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Got it: {SLOT_0} is [MASK] {SLOT_1}.");

        push!("en_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Updated: {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Revised: {SLOT_0} is [MASK] {SLOT_1}.");

        push!("en_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Next, {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Also, {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_fu_3", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::Medium, "en",
            "From before, {SLOT_0} is [MASK] {SLOT_1}.");

        push!("en_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "en",
            "Unsure about {SLOT_0}; [MASK] [MASK]?");
        push!("en_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "en",
            "Need context on {SLOT_0}. [MASK]?");

        push!("en_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "en",
            "Confirmed: {SLOT_0} is [MASK] {SLOT_1}.");
        push!("en_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "en",
            "Saved: {SLOT_0} is [MASK] {SLOT_1}.");

        // ---- PORTUGUESE (pt) ----
        push!("pt_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "{SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Na memória, {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Sei que {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "pt",
            "Aqui, {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_q_5", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Isto é, {SLOT_0} é [MASK] {SLOT_1}.");

        push!("pt_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Anotado: {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Vejo que {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_a_3", DialogueAct::Assert, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Certo, {SLOT_0} é [MASK] {SLOT_1}.");

        push!("pt_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Aprendido: {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_t_2", DialogueAct::Teach, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Ok, salvo {SLOT_0} como [MASK] {SLOT_1}.");

        push!("pt_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Usarei {SLOT_0} como [MASK] {SLOT_1}.");
        push!("pt_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Certo: {SLOT_0} é [MASK] {SLOT_1}.");

        push!("pt_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Atualizado: {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Corrigido: {SLOT_0} é [MASK] {SLOT_1}.");

        push!("pt_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Seguindo, {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Além disso, {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_fu_3", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::Medium, "pt",
            "Do turno anterior, {SLOT_0} é [MASK] {SLOT_1}.");

        push!("pt_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "pt",
            "Dúvida em {SLOT_0}; [MASK] [MASK]?");
        push!("pt_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "pt",
            "Falta contexto: {SLOT_0}. [MASK]?");

        push!("pt_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "pt",
            "Confirmado: {SLOT_0} é [MASK] {SLOT_1}.");
        push!("pt_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "pt",
            "Salvo: {SLOT_0} é [MASK] {SLOT_1}.");

        // ---- SPANISH (es) ----
        push!("es_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "{SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "En memoria, {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Sé que {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "es",
            "Aquí, {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Anotado: {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Veo que {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Aprendido: {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Usaré {SLOT_0} como [MASK] {SLOT_1}.");
        push!("es_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Vale: {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Actualizado: {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Corregido: {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Siguiendo, {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Además, {SLOT_0} es [MASK] {SLOT_1}.");

        push!("es_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "es",
            "Duda sobre {SLOT_0}; [MASK] [MASK]?");
        push!("es_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "es",
            "Falta contexto: {SLOT_0}. [MASK]?");

        push!("es_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "es",
            "Confirmado: {SLOT_0} es [MASK] {SLOT_1}.");
        push!("es_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "es",
            "Guardado: {SLOT_0} es [MASK] {SLOT_1}.");

        // ---- GERMAN (de) ----
        push!("de_q_1", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "{SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_q_2", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Im Gedächtnis ist {SLOT_0} [MASK] {SLOT_1}.");
        push!("de_q_3", DialogueAct::Query, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Ich weiß, {SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_q_4", DialogueAct::Query, AffectBucket::Neutral, ConfidenceBucket::Medium, "de",
            "Hier ist {SLOT_0} [MASK] {SLOT_1}.");

        push!("de_a_1", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Vermerkt: {SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_a_2", DialogueAct::Assert, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Notiert: {SLOT_0} ist [MASK] {SLOT_1}.");

        push!("de_t_1", DialogueAct::Teach, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Gelernt: {SLOT_0} ist [MASK] {SLOT_1}.");

        push!("de_lc_1", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Nutze {SLOT_0} als [MASK] {SLOT_1}.");
        push!("de_lc_2", DialogueAct::LexicalCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Verstanden: {SLOT_0} ist [MASK] {SLOT_1}.");

        push!("de_fc_1", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Aktualisiert: {SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_fc_2", DialogueAct::FactualCorrect, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Korrigiert: {SLOT_0} ist [MASK] {SLOT_1}.");

        push!("de_fu_1", DialogueAct::FollowUp, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Weiter: {SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_fu_2", DialogueAct::FollowUp, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Zudem ist {SLOT_0} [MASK] {SLOT_1}.");

        push!("de_cl_1", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "de",
            "Unsicher bei {SLOT_0}; [MASK] [MASK]?");
        push!("de_cl_2", DialogueAct::Clarify, AffectBucket::Neutral, ConfidenceBucket::Low, "de",
            "Mehr Kontext zu {SLOT_0}. [MASK]?");

        push!("de_ak_1", DialogueAct::Acknowledge, AffectBucket::Positive, ConfidenceBucket::High, "de",
            "Bestätigt: {SLOT_0} ist [MASK] {SLOT_1}.");
        push!("de_ak_2", DialogueAct::Acknowledge, AffectBucket::Neutral, ConfidenceBucket::High, "de",
            "Gespeichert: {SLOT_0} ist [MASK] {SLOT_1}.");

        // ---- M103/M105 CLAUSE-ROLE SKELETONS (clean, zero forced `[MASK]` before adj/objects) ----
        // English (en)
        push_role!("en_prop_1", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "en",
            "Also, {SLOT_0} is {SLOT_1}.");
        push_role!("en_prop_2", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "en",
            "It is notably {SLOT_1}.");
        push_role!("en_prop_3", DialogueAct::Query, ClauseRole::DistinguishingProperty, None, "en",
            "Notably, {SLOT_0} is {SLOT_1}.");
        push_role!("en_rel_loc_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "en",
            "It is found in {SLOT_1}.");
        push_role!("en_rel_loc_2", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "en",
            "In habitat, it lives in {SLOT_1}.");
        push_role!("en_rel_use_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "en",
            "Also, {SLOT_0} is used for {SLOT_1}.");
        push_role!("en_rel_use_2", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "en",
            "It is useful for {SLOT_1}.");
        push_role!("en_rel_part_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::PartOf), "en",
            "It is part of {SLOT_1}.");
        push_role!("en_rel_mero_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Meronym), "en",
            "It includes {SLOT_1}.");
        push_role!("en_rel_holo_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Holonym), "en",
            "It belongs to {SLOT_1}.");
        push_role!("en_rel_cause_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Causes), "en",
            "Furthermore, it leads to {SLOT_1}.");
        push_role!("en_rel_gen_1", DialogueAct::Query, ClauseRole::RelationDetail, None, "en",
            "Furthermore, {SLOT_0} relates to {SLOT_1}.");

        // Portuguese (pt)
        push_role!("pt_prop_1", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "pt",
            "Além disso, {SLOT_0} é {SLOT_1}.");
        push_role!("pt_prop_2", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "pt",
            "Também se destaca como {SLOT_1}.");
        push_role!("pt_prop_3", DialogueAct::Query, ClauseRole::DistinguishingProperty, None, "pt",
            "Em especial, {SLOT_0} é {SLOT_1}.");
        push_role!("pt_rel_loc_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "pt",
            "É encontrado em {SLOT_1}.");
        push_role!("pt_rel_loc_2", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "pt",
            "Costuma ficar em {SLOT_1}.");
        push_role!("pt_rel_use_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "pt",
            "Também, {SLOT_0} serve para {SLOT_1}.");
        push_role!("pt_rel_use_2", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "pt",
            "É útil para {SLOT_1}.");
        push_role!("pt_rel_part_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::PartOf), "pt",
            "Faz parte de {SLOT_1}.");
        push_role!("pt_rel_mero_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Meronym), "pt",
            "Inclui {SLOT_1}.");
        push_role!("pt_rel_holo_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Holonym), "pt",
            "Pertence a {SLOT_1}.");
        push_role!("pt_rel_cause_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Causes), "pt",
            "Além disso, causa {SLOT_1}.");
        push_role!("pt_rel_gen_1", DialogueAct::Query, ClauseRole::RelationDetail, None, "pt",
            "Além disso, {SLOT_0} se liga a {SLOT_1}.");

        // Spanish (es)
        push_role!("es_prop_1", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "es",
            "Además, {SLOT_0} es {SLOT_1}.");
        push_role!("es_rel_loc_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "es",
            "Se encuentra en {SLOT_1}.");
        push_role!("es_rel_use_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "es",
            "También sirve para {SLOT_1}.");
        push_role!("es_rel_part_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::PartOf), "es",
            "Forma parte de {SLOT_1}.");
        push_role!("es_rel_cause_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Causes), "es",
            "Además, produce {SLOT_1}.");
        push_role!("es_rel_gen_1", DialogueAct::Query, ClauseRole::RelationDetail, None, "es",
            "Además, {SLOT_0} se relaciona con {SLOT_1}.");

        // German (de)
        push_role!("de_prop_1", DialogueAct::Query, ClauseRole::DistinguishingProperty, Some(SemanticRelationKind::HasProperty), "de",
            "Außerdem ist {SLOT_0} {SLOT_1}.");
        push_role!("de_rel_loc_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::LocatedIn), "de",
            "Es befindet sich in {SLOT_1}.");
        push_role!("de_rel_use_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::UsedFor), "de",
            "Es wird für {SLOT_1} genutzt.");
        push_role!("de_rel_part_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::PartOf), "de",
            "Es ist Teil von {SLOT_1}.");
        push_role!("de_rel_cause_1", DialogueAct::Query, ClauseRole::RelationDetail, Some(SemanticRelationKind::Causes), "de",
            "Außerdem führt es zu {SLOT_1}.");
        push_role!("de_rel_gen_1", DialogueAct::Query, ClauseRole::RelationDetail, None, "de",
            "Außerdem hängt {SLOT_0} mit {SLOT_1} zusammen.");

        Self {
            version: DEFAULT_CONSTRUCTION_BANK_VERSION.to_string(),
            entries,
            quarantine: Vec::new(),
            recent_ids: Vec::new(),
            eval_exclusion_hashes: HashSet::new(),
            eval_overlap_rejects: 0,
        }
    }

    pub fn normalize_for_overlap(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut prev_space = true;
        for ch in s.chars().flat_map(|c| c.to_lowercase()) {
            if ch.is_alphanumeric() {
                out.push(ch);
                prev_space = false;
            } else if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        }
        out.trim().to_string()
    }

    pub fn overlap_hash(s: &str) -> u64 {
        let norm = Self::normalize_for_overlap(s);
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in norm.as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    fn collect_json_strings(val: &serde_json::Value, out: &mut HashSet<u64>) {
        match val {
            serde_json::Value::String(s) => {
                let norm = Self::normalize_for_overlap(s);
                if norm.len() >= 10 {
                    out.insert(Self::overlap_hash(&norm));
                }
            }
            serde_json::Value::Array(arr) => {
                for v in arr {
                    Self::collect_json_strings(v, out);
                }
            }
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    if matches!(
                        k.as_str(),
                        "text"
                            | "user_text"
                            | "utterance"
                            | "query"
                            | "expected"
                            | "expected_reply"
                            | "prompt"
                            | "history"
                            | "turns"
                    ) || matches!(v, serde_json::Value::Array(_) | serde_json::Value::Object(_))
                    {
                        Self::collect_json_strings(v, out);
                    }
                }
            }
            _ => {}
        }
    }

    /// Loads normalized hashes of all embedded dialogue eval suites so online consolidation
    /// can never admit or promote phrasing verbatim from held-out eval splits (`M67` / `D-096`).
    pub fn load_default_eval_exclusions(&mut self) {
        let mut hashes = HashSet::new();
        for raw in [
            include_str!("dialogue_bench_suite.json"),
            include_str!("dialogue_noisy_suite.json"),
            include_str!("dialogue_broca_suite.json"),
        ] {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
                Self::collect_json_strings(&val, &mut hashes);
            }
        }
        self.eval_exclusion_hashes = hashes;
    }

    pub fn eval_exclusion_count(&self) -> usize {
        self.eval_exclusion_hashes.len()
    }

    pub fn has_eval_overlap(&self, text: &str) -> bool {
        if self.eval_exclusion_hashes.is_empty() {
            return false;
        }
        let norm = Self::normalize_for_overlap(text);
        if norm.len() < 10 {
            return false;
        }
        self.eval_exclusion_hashes
            .contains(&Self::overlap_hash(&norm))
    }

    /// Case-insensitively replaces the first occurrence of `needle` with `replacement`.
    fn replace_ci_once(haystack: &str, needle: &str, replacement: &str) -> Option<String> {
        let n_trim = needle.trim();
        if n_trim.is_empty() {
            return None;
        }
        let h_lower = haystack.to_lowercase();
        let n_lower = n_trim.to_lowercase();
        let byte_pos = h_lower.find(&n_lower)?;
        // Map lowercased char index safely back to original haystack char boundaries.
        let char_start = h_lower[..byte_pos].chars().count();
        let char_len = n_lower.chars().count();
        let orig_start = haystack
            .char_indices()
            .nth(char_start)
            .map(|(i, _)| i)?;
        let orig_end = haystack
            .char_indices()
            .nth(char_start + char_len)
            .map(|(i, _)| i)
            .unwrap_or(haystack.len());
        let mut out = String::with_capacity(haystack.len() + replacement.len());
        out.push_str(&haystack[..orig_start]);
        out.push_str(replacement);
        out.push_str(&haystack[orig_end..]);
        Some(out)
    }

    /// Extracts a reusable `{SLOT_0}`, `{SLOT_1}`, ... phrasing skeleton from a rendered reply
    /// by substituting grounded `copy_spans` longest-first.
    pub fn extract_skeleton(rendered_text: &str, copy_spans: &[String]) -> Option<String> {
        let trimmed = rendered_text.trim();
        if trimmed.len() < 6 || trimmed.len() > 160 || LeveltSelfMonitor::is_degenerate(trimmed) {
            return None;
        }
        if copy_spans.is_empty() {
            return None;
        }
        let mut indexed: Vec<(usize, &str)> = copy_spans
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.trim()))
            .filter(|(_, s)| !s.is_empty())
            .collect();
        // Longest-first replacement prevents shorter spans from corrupting longer ones.
        indexed.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

        let mut skel = trimmed.to_string();
        let mut replaced_any = false;
        for (idx, span) in indexed {
            let ph = format!("{{SLOT_{idx}}}");
            if let Some(next) = Self::replace_ci_once(&skel, span, &ph) {
                skel = next;
                replaced_any = true;
            }
        }
        if !replaced_any || !skel.contains("{SLOT_0}") {
            return None;
        }
        let cleaned = skel.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.len() < 6 || cleaned.len() > 140 {
            return None;
        }
        Some(cleaned)
    }

    /// Quarantines a verified external human conversational turn (`M67` / `D-096`).
    #[allow(clippy::too_many_arguments)]
    pub fn quarantine_verified_turn(
        &mut self,
        cfg: &ConversationalConsolidationConfig,
        is_external_human: bool,
        epoch: u64,
        lang: &str,
        act: DialogueAct,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        raw_user_text: &str,
        rendered_reply: &str,
        copy_spans: &[String],
        round_trip_cosine: f32,
        plane3_fidelity: f32,
        provenance: &str,
    ) -> QuarantineAdmissionResult {
        if !is_external_human {
            return QuarantineAdmissionResult::RejectedProvenance;
        }
        if self.eval_exclusion_hashes.is_empty() {
            self.load_default_eval_exclusions();
        }
        if self.has_eval_overlap(raw_user_text) || self.has_eval_overlap(rendered_reply) {
            self.eval_overlap_rejects = self.eval_overlap_rejects.saturating_add(1);
            return QuarantineAdmissionResult::RejectedEvalOverlap;
        }
        if !plane3_fidelity.is_finite() || plane3_fidelity < cfg.min_plane3_fidelity {
            return QuarantineAdmissionResult::RejectedQuality("plane3_fidelity");
        }
        if !round_trip_cosine.is_finite() || round_trip_cosine < cfg.min_round_trip_cosine {
            return QuarantineAdmissionResult::RejectedQuality("round_trip_cosine");
        }
        let Some(template) = Self::extract_skeleton(rendered_reply, copy_spans) else {
            return QuarantineAdmissionResult::RejectedSkeleton;
        };
        let short_lang = normalize_lang(lang);
        let skeleton_key = format!("{short_lang}:{act:?}:{template}");

        if let Some(existing) = self
            .quarantine
            .iter_mut()
            .find(|q| q.skeleton_key == skeleton_key)
        {
            if epoch > existing.last_epoch {
                let n = existing.corroborations as f32;
                existing.mean_round_trip_cosine =
                    (existing.mean_round_trip_cosine * n + round_trip_cosine) / (n + 1.0);
                existing.mean_fidelity =
                    (existing.mean_fidelity * n + plane3_fidelity) / (n + 1.0);
                existing.corroborations = existing.corroborations.saturating_add(1);
                existing.last_epoch = epoch;
                existing.sleep_age = 0;
            }
            return QuarantineAdmissionResult::Admitted {
                corroborations: existing.corroborations,
            };
        }

        if self.quarantine.len() >= cfg.max_quarantine_entries {
            // Evict the oldest, lowest-corroboration entry.
            if let Some((evict_idx, _)) = self
                .quarantine
                .iter()
                .enumerate()
                .min_by_key(|(_, q)| (q.corroborations, std::cmp::Reverse(q.sleep_age)))
            {
                self.quarantine.swap_remove(evict_idx);
            }
        }
        self.quarantine.push(QuarantinedConstruction {
            skeleton_key,
            act,
            affect,
            confidence,
            lang: short_lang,
            template,
            corroborations: 1,
            mean_round_trip_cosine: round_trip_cosine,
            mean_fidelity: plane3_fidelity,
            first_epoch: epoch,
            last_epoch: epoch,
            sleep_age: 0,
            provenance: provenance.to_string(),
            clause_role: None,
            relation_hint: None,
        });
        QuarantineAdmissionResult::Admitted { corroborations: 1 }
    }

    /// Quarantines a **user-taught** bidirectional construction (`M106`, `R-147`/`R-262`) directly
    /// from an external human utterance containing both grounded spans `{SLOT_0}` and `{SLOT_1}`.
    /// Immediately retrievable for unseeded languages (before sleep promotion) without touching
    /// any frozen `.bpk` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn quarantine_user_taught_construction(
        &mut self,
        cfg: &ConversationalConsolidationConfig,
        is_external_human: bool,
        epoch: u64,
        lang: &str,
        act: DialogueAct,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        raw_user_text: &str,
        copy_spans: &[String],
        clause_role: Option<ClauseRole>,
        relation_hint: Option<SemanticRelationKind>,
    ) -> QuarantineAdmissionResult {
        if !is_external_human {
            return QuarantineAdmissionResult::RejectedProvenance;
        }
        if self.eval_exclusion_hashes.is_empty() {
            self.load_default_eval_exclusions();
        }
        if self.has_eval_overlap(raw_user_text) {
            self.eval_overlap_rejects = self.eval_overlap_rejects.saturating_add(1);
            return QuarantineAdmissionResult::RejectedEvalOverlap;
        }
        if copy_spans.len() < 2 {
            return QuarantineAdmissionResult::RejectedSkeleton;
        }
        let Some(template) = Self::extract_skeleton(raw_user_text, &copy_spans[..2]) else {
            return QuarantineAdmissionResult::RejectedSkeleton;
        };
        if template.len() > 120 || !template.contains("{SLOT_0}") || !template.contains("{SLOT_1}") {
            return QuarantineAdmissionResult::RejectedSkeleton;
        }
        let short_lang = normalize_lang(lang);
        let skeleton_key = format!("{short_lang}:user:{act:?}:{template}");
        if let Some(existing) = self
            .quarantine
            .iter_mut()
            .find(|q| q.skeleton_key == skeleton_key)
        {
            if epoch > existing.last_epoch {
                existing.corroborations = existing.corroborations.saturating_add(1);
                existing.last_epoch = epoch;
                existing.sleep_age = 0;
            }
            if existing.clause_role.is_none() {
                existing.clause_role = clause_role;
            }
            if existing.relation_hint.is_none() {
                existing.relation_hint = relation_hint;
            }
            return QuarantineAdmissionResult::Admitted {
                corroborations: existing.corroborations,
            };
        }
        if self.quarantine.len() >= cfg.max_quarantine_entries {
            if let Some((evict_idx, _)) = self
                .quarantine
                .iter()
                .enumerate()
                .min_by_key(|(_, q)| (q.corroborations, std::cmp::Reverse(q.sleep_age)))
            {
                self.quarantine.swap_remove(evict_idx);
            }
        }
        self.quarantine.push(QuarantinedConstruction {
            skeleton_key,
            act,
            affect,
            confidence,
            lang: short_lang,
            template,
            corroborations: 1,
            mean_round_trip_cosine: 1.0,
            mean_fidelity: 1.0,
            first_epoch: epoch,
            last_epoch: epoch,
            sleep_age: 0,
            provenance: USER_TAUGHT_CONSTRUCTION_SOURCE.to_string(),
            clause_role,
            relation_hint,
        });
        QuarantineAdmissionResult::Admitted { corroborations: 1 }
    }

    /// Projects quarantined `M106` user-taught entries for an unseeded language so it can
    /// immediately generate in that language before sleep consolidation completes.
    fn quarantined_entries_for_unseeded_lang(&self, short: &str) -> Vec<ConstructionEntry> {
        self.quarantine
            .iter()
            .filter(|q| {
                q.provenance == USER_TAUGHT_CONSTRUCTION_SOURCE && normalize_lang(&q.lang) == short
            })
            .map(|q| {
                let hash = Self::overlap_hash(&q.skeleton_key);
                ConstructionEntry {
                    id: format!("m106q_{short}_{:08x}", hash as u32),
                    act: q.act,
                    affect: q.affect,
                    confidence: q.confidence,
                    lang: q.lang.clone(),
                    template: q.template.clone(),
                    prototype_key: None,
                    source: USER_TAUGHT_CONSTRUCTION_SOURCE.to_string(),
                    clause_role: q.clause_role,
                    relation_hint: q.relation_hint,
                }
            })
            .collect()
    }

    /// Bi-directional FCG-style comprehension matcher (`M106`, `R-147`): matches an utterance
    /// against learned or quarantined user-taught `{SLOT_0}`/`{SLOT_1}` constructions for `lang`
    /// (works for SVO and spaceless SOV, handling either slot ordering).
    pub fn match_learned_construction(
        &self,
        lang: &str,
        utterance: &str,
    ) -> Option<(String, String, Option<SemanticRelationKind>)> {
        let short = normalize_lang(lang);
        let utt = utterance.trim();
        if utt.len() < 3 {
            return None;
        }
        let utt_low = utt.to_lowercase();
        let mut candidates: Vec<(&str, Option<SemanticRelationKind>)> = Vec::new();
        for e in &self.entries {
            if normalize_lang(&e.lang) == short
                && (e.source == LEARNED_CONSTRUCTION_SOURCE
                    || e.source == USER_TAUGHT_CONSTRUCTION_SOURCE)
                && !e.template.contains("[MASK]")
                && e.template.contains("{SLOT_0}")
                && e.template.contains("{SLOT_1}")
            {
                candidates.push((e.template.as_str(), e.relation_hint));
            }
        }
        for q in &self.quarantine {
            if normalize_lang(&q.lang) == short
                && q.provenance == USER_TAUGHT_CONSTRUCTION_SOURCE
                && !q.template.contains("[MASK]")
                && q.template.contains("{SLOT_0}")
                && q.template.contains("{SLOT_1}")
            {
                candidates.push((q.template.as_str(), q.relation_hint));
            }
        }
        // Prefer more specific (longer literal scaffold) templates first.
        candidates.sort_by_key(|(tpl, _)| std::cmp::Reverse(tpl.len()));

        for (tpl, rel_hint) in candidates {
            let p0 = tpl.find("{SLOT_0}");
            let p1 = tpl.find("{SLOT_1}");
            let (Some(i0), Some(i1)) = (p0, p1) else {
                continue;
            };
            let (first_pos, second_pos, swapped) = if i0 < i1 {
                (i0, i1, false)
            } else {
                (i1, i0, true)
            };
            let prefix = tpl[..first_pos].to_lowercase();
            let infix = tpl[first_pos + 8..second_pos].to_lowercase();
            let suffix_raw = tpl[second_pos + 8..].to_lowercase();
            if infix.is_empty() {
                continue;
            }
            if !utt_low.starts_with(&prefix) {
                continue;
            }
            let after_prefix_len = prefix.len();
            let utt_end = if !suffix_raw.is_empty() && utt_low.ends_with(&suffix_raw) {
                utt_low.len() - suffix_raw.len()
            } else if suffix_raw == "." || suffix_raw == "!" || suffix_raw == "。" {
                if let Some(stripped) = utt_low.strip_suffix(['.', '!', '。']) {
                    stripped.len()
                } else {
                    utt_low.len()
                }
            } else if suffix_raw.is_empty() {
                utt_low.len()
            } else {
                continue;
            };
            if after_prefix_len >= utt_end {
                continue;
            }
            let mid_low = &utt_low[after_prefix_len..utt_end];
            let Some(inf_pos) = mid_low.find(&infix) else {
                continue;
            };
            let s_first_low = mid_low[..inf_pos].trim();
            let s_second_low = mid_low[inf_pos + infix.len()..].trim();
            if s_first_low.is_empty() || s_second_low.is_empty() {
                continue;
            }
            // Reject unmatched multi-clause fragments on whitespace-delimited languages.
            if infix.contains(' ') && (s_first_low.split_whitespace().count() > 3 || s_second_low.split_whitespace().count() > 3) {
                continue;
            }
            let (slot0, slot1) = if swapped {
                (s_second_low.to_string(), s_first_low.to_string())
            } else {
                (s_first_low.to_string(), s_second_low.to_string())
            };
            return Some((slot0, slot1, rel_hint));
        }
        None
    }

    /// Matches an utterance against learned/quarantined user-taught constructions in **any**
    /// language (`M106b`), enabling automatic language detection in live chat without `/lang`.
    /// Returns `(lang_code, slot0, slot1, relation_hint)`.
    pub fn match_learned_construction_any_lang(
        &self,
        utterance: &str,
    ) -> Option<(String, String, String, Option<SemanticRelationKind>)> {
        let mut langs: Vec<String> = Vec::new();
        for e in &self.entries {
            if (e.source == LEARNED_CONSTRUCTION_SOURCE
                || e.source == USER_TAUGHT_CONSTRUCTION_SOURCE)
                && !e.template.contains("[MASK]")
                && e.template.contains("{SLOT_0}")
                && e.template.contains("{SLOT_1}")
            {
                let l = normalize_lang(&e.lang);
                if !langs.contains(&l) {
                    langs.push(l);
                }
            }
        }
        for q in &self.quarantine {
            if q.provenance == USER_TAUGHT_CONSTRUCTION_SOURCE
                && !q.template.contains("[MASK]")
                && q.template.contains("{SLOT_0}")
                && q.template.contains("{SLOT_1}")
            {
                let l = normalize_lang(&q.lang);
                if !langs.contains(&l) {
                    langs.push(l);
                }
            }
        }
        for l in langs {
            if let Some((s0, s1, rel)) = self.match_learned_construction(&l, utterance) {
                return Some((l, s0, s1, rel));
            }
        }
        None
    }

    /// Promotes corroborated quarantined skeletons into `self.entries` during sleep and expires
    /// stale uncorroborated entries (`D-096`). Intended to run inside `SleepRetentionGate`.
    pub fn consolidate_in_sleep(
        &mut self,
        cfg: &ConversationalConsolidationConfig,
    ) -> ConstructionConsolidationReport {
        let mut promoted = 0usize;
        let mut expired = 0usize;
        let mut eval_overlap_rejected = 0usize;
        let mut keep = Vec::with_capacity(self.quarantine.len());

        let old_q = std::mem::take(&mut self.quarantine);
        for mut q in old_q {
            if self.has_eval_overlap(&q.template) {
                eval_overlap_rejected += 1;
                self.eval_overlap_rejects = self.eval_overlap_rejects.saturating_add(1);
                continue;
            }
            let already_exists = self.entries.iter().any(|e| {
                normalize_lang(&e.lang) == q.lang
                    && e.act == q.act
                    && e.template == q.template
            });
            if already_exists {
                continue;
            }
            if q.corroborations >= cfg.min_corroboration_count
                && q.mean_round_trip_cosine >= cfg.min_round_trip_cosine
                && q.mean_fidelity >= cfg.min_plane3_fidelity
            {
                let learned_count = self.learned_entry_count();
                if learned_count >= cfg.max_learned_constructions {
                    if let Some(rm_idx) = self.entries.iter().position(|e| {
                        e.source == LEARNED_CONSTRUCTION_SOURCE
                            || e.source == USER_TAUGHT_CONSTRUCTION_SOURCE
                    }) {
                        self.entries.remove(rm_idx);
                    }
                }
                let hash = Self::overlap_hash(&q.skeleton_key);
                let id = format!("m100_{}_{:08x}", q.lang, hash as u32);
                self.entries.push(ConstructionEntry {
                    id,
                    act: q.act,
                    affect: q.affect,
                    confidence: q.confidence,
                    lang: q.lang,
                    template: q.template,
                    prototype_key: None,
                    source: if q.provenance == USER_TAUGHT_CONSTRUCTION_SOURCE {
                        USER_TAUGHT_CONSTRUCTION_SOURCE.to_string()
                    } else {
                        LEARNED_CONSTRUCTION_SOURCE.to_string()
                    },
                    clause_role: q.clause_role,
                    relation_hint: q.relation_hint,
                });
                promoted += 1;
            } else {
                q.sleep_age = q.sleep_age.saturating_add(1);
                if q.sleep_age >= cfg.quarantine_ttl_sleeps {
                    expired += 1;
                } else {
                    keep.push(q);
                }
            }
        }
        self.quarantine = keep;
        ConstructionConsolidationReport {
            promoted,
            expired,
            remaining_quarantined: self.quarantine.len(),
            eval_overlap_rejected,
        }
    }

    pub fn learned_entry_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.source == LEARNED_CONSTRUCTION_SOURCE)
            .count()
    }

    pub fn quarantine_len(&self) -> usize {
        self.quarantine.len()
    }

    /// Read-only retrieval against an external `recent_ids` slice so `Decoder::on_routed`
    /// can query `engine.construction_bank()` without mutating `CognitiveEngine`.
    #[allow(clippy::too_many_arguments)]
    pub fn retrieve_top_k_readonly(
        &self,
        act: DialogueAct,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        lang: &str,
        query_vec: Option<&[f32]>,
        k: usize,
        recent_ids: &[String],
    ) -> Vec<ConstructionEntry> {
        let short = normalize_lang(lang);
        let mut scored: Vec<(f32, usize)> = Vec::new();
        for (idx, e) in self.entries.iter().enumerate() {
            if normalize_lang(&e.lang) != short {
                continue;
            }
            let mut s = act_match_score(act, e.act) * 3.0;
            if matches!(
                e.clause_role,
                Some(ClauseRole::DistinguishingProperty | ClauseRole::RelationDetail)
            ) {
                s -= 1.5;
            }
            if e.affect == affect {
                s += 0.6;
            }
            if e.confidence == confidence {
                s += 0.6;
            }
            if let (Some(qv), Some(pk)) = (query_vec, e.prototype_key.as_deref()) {
                if qv.len() == pk.len() && !qv.is_empty() {
                    s += cosine_similarity(qv, pk).clamp(-1.0, 1.0) * 1.2;
                }
            }
            if let Some(pos) = recent_ids.iter().rev().position(|id| id == &e.id) {
                s -= 1.2 / ((pos + 1) as f32);
            }
            scored.push((s, idx));
        }
        if scored.is_empty() {
            let unseeded = self.quarantined_entries_for_unseeded_lang(&short);
            if !unseeded.is_empty() {
                let mut q_scored: Vec<(f32, usize)> = unseeded
                    .iter()
                    .enumerate()
                    .map(|(qi, e)| (act_match_score(act, e.act) * 3.0, qi))
                    .collect();
                q_scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                return q_scored
                    .into_iter()
                    .take(k.max(1))
                    .map(|(_, qi)| unseeded[qi].clone())
                    .collect();
            }
            for (idx, e) in self.entries.iter().enumerate() {
                if e.lang == "en" {
                    scored.push((act_match_score(act, e.act) * 3.0, idx));
                }
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(k.max(1))
            .map(|(_, idx)| self.entries[idx].clone())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn retrieve_for_clause_role_readonly(
        &self,
        act: DialogueAct,
        role: ClauseRole,
        relation_hint: Option<SemanticRelationKind>,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        lang: &str,
        query_vec: Option<&[f32]>,
        k: usize,
        recent_ids: &[String],
    ) -> Vec<ConstructionEntry> {
        let short = normalize_lang(lang);
        let mut scored: Vec<(f32, usize)> = Vec::new();
        for (idx, e) in self.entries.iter().enumerate() {
            if normalize_lang(&e.lang) != short {
                continue;
            }
            let mut s = act_match_score(act, e.act) * 2.0;
            let role_score = match (role, e.clause_role) {
                (ClauseRole::Definition, Some(ClauseRole::Definition)) => 4.0,
                (ClauseRole::Definition, None) => 3.2,
                (r, Some(er)) if r == er => 4.0,
                _ => -2.5,
            };
            s += role_score;
            if let Some(rh) = relation_hint {
                if e.relation_hint == Some(rh) {
                    s += 3.0;
                } else if e.relation_hint.is_none() && e.clause_role == Some(role) {
                    s += 0.8;
                } else if e.relation_hint.is_some() {
                    s -= 1.5;
                }
            }
            if e.affect == affect {
                s += 0.4;
            }
            if e.confidence == confidence {
                s += 0.4;
            }
            if let (Some(qv), Some(pk)) = (query_vec, e.prototype_key.as_deref()) {
                if qv.len() == pk.len() && !qv.is_empty() {
                    s += cosine_similarity(qv, pk).clamp(-1.0, 1.0) * 1.0;
                }
            }
            if let Some(pos) = recent_ids.iter().rev().position(|id| id == &e.id) {
                s -= 1.2 / ((pos + 1) as f32);
            }
            scored.push((s, idx));
        }
        if scored.is_empty() {
            return self.retrieve_top_k_readonly(
                act,
                affect,
                confidence,
                lang,
                query_vec,
                k,
                recent_ids,
            );
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(k.max(1))
            .map(|(_, idx)| self.entries[idx].clone())
            .collect()
    }

    pub fn insert(&mut self, entry: ConstructionEntry) {
        if !self.entries.iter().any(|e| e.id == entry.id) {
            self.entries.push(entry);
        }
    }

    /// Retrieves top-`k` grounded skeletons matching `(act, affect, confidence, lang)` and optional
    /// semantic `query_vec`, applying a mild recency penalty so consecutive turns rotate phrasing.
    pub fn retrieve_top_k(
        &mut self,
        act: DialogueAct,
        affect: AffectBucket,
        confidence: ConfidenceBucket,
        lang: &str,
        query_vec: Option<&[f32]>,
        k: usize,
    ) -> Vec<ConstructionEntry> {
        let short = normalize_lang(lang);
        let mut scored: Vec<(f32, usize)> = Vec::new();
        for (idx, e) in self.entries.iter().enumerate() {
            if normalize_lang(&e.lang) != short {
                continue;
            }
            let mut s = act_match_score(act, e.act) * 3.0;
            if matches!(
                e.clause_role,
                Some(ClauseRole::DistinguishingProperty | ClauseRole::RelationDetail)
            ) {
                s -= 1.5;
            }
            if e.affect == affect {
                s += 0.6;
            }
            if e.confidence == confidence {
                s += 0.6;
            }
            if let (Some(qv), Some(pk)) = (query_vec, e.prototype_key.as_deref()) {
                if qv.len() == pk.len() && !qv.is_empty() {
                    s += cosine_similarity(qv, pk).clamp(-1.0, 1.0) * 1.2;
                }
            }
            if let Some(pos) = self.recent_ids.iter().rev().position(|id| id == &e.id) {
                s -= 1.2 / ((pos + 1) as f32);
            }
            scored.push((s, idx));
        }
        if scored.is_empty() {
            let unseeded = self.quarantined_entries_for_unseeded_lang(&short);
            if !unseeded.is_empty() {
                let mut q_scored: Vec<(f32, usize)> = unseeded
                    .iter()
                    .enumerate()
                    .map(|(qi, e)| (act_match_score(act, e.act) * 3.0, qi))
                    .collect();
                q_scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                return q_scored
                    .into_iter()
                    .take(k.max(1))
                    .map(|(_, qi)| unseeded[qi].clone())
                    .collect();
            }
            // Fallback to English if an unseeded language is queried.
            for (idx, e) in self.entries.iter().enumerate() {
                if e.lang == "en" {
                    scored.push((act_match_score(act, e.act) * 3.0, idx));
                }
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let out: Vec<ConstructionEntry> = scored
            .into_iter()
            .take(k.max(1))
            .map(|(_, idx)| self.entries[idx].clone())
            .collect();
        if let Some(first) = out.first() {
            self.recent_ids.push(first.id.clone());
            if self.recent_ids.len() > 8 {
                self.recent_ids.remove(0);
            }
        }
        out
    }

    /// Compiles a `ConstructionEntry` into a fixed-length `(template_ids, hole_mask)` canvas
    /// ready for `TextVocoder::inpaint_canvas_with_adapter`.
    /// `{SLOT_k}` becomes a locked `BPE_COPY_BASE_ID + k` token when `k < n_copy_slots`.
    /// `[MASK]` becomes a masked hole (`hole_mask[p] == true`).
    pub fn compile_to_canvas(
        entry: &ConstructionEntry,
        bpe: &ByteBpeTokenizer,
        block_size: usize,
        n_copy_slots: usize,
    ) -> (Vec<u16>, Vec<bool>) {
        let mut ids: Vec<u16> = Vec::with_capacity(block_size);
        let mut holes: Vec<bool> = Vec::with_capacity(block_size);
        let mut rest = entry.template.as_str();
        while !rest.is_empty() && ids.len() < block_size {
            let next_slot = rest.find("{SLOT_");
            let next_mask = rest.find("[MASK]");
            let next_tok = match (next_slot, next_mask) {
                (Some(a), Some(b)) => {
                    if a <= b {
                        Some((a, true))
                    } else {
                        Some((b, false))
                    }
                }
                (Some(a), None) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };
            let Some((pos, is_slot)) = next_tok else {
                for tid in bpe.encode(rest) {
                    if ids.len() >= block_size {
                        break;
                    }
                    ids.push(tid);
                    holes.push(false);
                }
                break;
            };
            if pos > 0 {
                for tid in bpe.encode(&rest[..pos]) {
                    if ids.len() >= block_size {
                        break;
                    }
                    ids.push(tid);
                    holes.push(false);
                }
            }
            if ids.len() >= block_size {
                break;
            }
            if is_slot {
                let after = &rest[pos + 6..];
                if let Some(close) = after.find('}') {
                    if let Ok(slot_idx) = after[..close].parse::<usize>() {
                        if slot_idx < n_copy_slots {
                            ids.push(BPE_COPY_BASE_ID + slot_idx as u16);
                            holes.push(false);
                        } else {
                            ids.push(BPE_MASK_ID);
                            holes.push(true);
                        }
                    }
                    rest = &after[close + 1..];
                    continue;
                }
                rest = after;
            } else {
                ids.push(BPE_MASK_ID);
                holes.push(true);
                rest = &rest[pos + 6..];
            }
        }
        while ids.len() < block_size {
            ids.push(BPE_PAD_ID);
            holes.push(false);
        }
        ids.truncate(block_size);
        holes.truncate(block_size);
        (ids, holes)
    }

    /// Deterministic 100%-faithful realization filling `{SLOT_k}` directly from `copy_spans`
    /// and stripping any unfilled `[MASK]` marker cleanly.
    pub fn realize_grounded_fallback(entry: &ConstructionEntry, copy_spans: &[String]) -> String {
        let mut s = entry.template.clone();
        for (idx, sp) in copy_spans.iter().enumerate() {
            let ph = format!("{{SLOT_{idx}}}");
            s = s.replace(&ph, sp.trim());
        }
        // If a template referenced {SLOT_1} and only 1 span exists, fold cleanly.
        if s.contains("{SLOT_1}") {
            let fallback = copy_spans
                .first()
                .map(|x| x.trim())
                .unwrap_or("this topic");
            s = s.replace("{SLOT_1}", fallback);
        }
        if s.contains("{SLOT_0}") {
            s = s.replace("{SLOT_0}", "this");
        }
        s = s.replace("[MASK]", "");
        // Append any extra required copy spans beyond SLOT_1 so Plane-3 fidelity stays 100%.
        let mut lower = s.to_lowercase();
        let missing: Vec<&str> = copy_spans
            .iter()
            .skip(2)
            .map(|x| x.trim())
            .filter(|x| !x.is_empty() && !lower.contains(&x.to_lowercase()))
            .collect();
        if !missing.is_empty() {
            let base = s.trim_end_matches(['.', '!', '?']).trim();
            let joiner = match normalize_lang(&entry.lang).as_str() {
                "pt" => "e",
                "es" => "y",
                "de" => "und",
                _ => "and",
            };
            s = format!("{base} ({} {}).", joiner, missing.join(", "));
            lower = s.to_lowercase();
            let _ = lower;
        }
        let cleaned = s.split_whitespace().collect::<Vec<_>>().join(" ");
        cleaned.replace(" .", ".").replace(" ,", ",").replace(" ?", "?")
    }

    /// Count entries per language (for diagnostics).
    pub fn counts_by_lang(&self) -> HashMap<String, usize> {
        let mut m = HashMap::new();
        for e in &self.entries {
            *m.entry(normalize_lang(&e.lang)).or_insert(0) += 1;
        }
        m
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("construction bank mkdir {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("construction bank serialize: {e}"))?;
        fs::write(path, body)
            .map_err(|e| format!("construction bank write {}: {e}", path.display()))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("construction bank read {}: {e}", path.display()))?;
        let mut bank: Self =
            serde_json::from_str(&raw).map_err(|e| format!("construction bank parse: {e}"))?;
        bank.load_default_eval_exclusions();
        Ok(bank)
    }

    pub fn load_or_default(path: &Path) -> Self {
        let mut bank = if path.is_file() {
            Self::load_json(path).unwrap_or_else(|_| Self::default_multilingual())
        } else {
            Self::default_multilingual()
        };
        // In-memory upgrade of legacy bank versions while keeping disk files untouched (`M101`).
        if bank.version != DEFAULT_CONSTRUCTION_BANK_VERSION {
            let learned: Vec<ConstructionEntry> = bank
                .entries
                .into_iter()
                .filter(|e| e.source == LEARNED_CONSTRUCTION_SOURCE)
                .collect();
            let mut upgraded = Self::default_multilingual();
            upgraded.entries.extend(learned);
            upgraded.quarantine = bank.quarantine;
            upgraded.recent_ids = bank.recent_ids;
            upgraded.eval_exclusion_hashes = bank.eval_exclusion_hashes;
            upgraded.eval_overlap_rejects = bank.eval_overlap_rejects;
            bank = upgraded;
        }
        bank.load_default_eval_exclusions();
        bank
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_grounding::BPE_DEFAULT_VOCAB_SIZE;

    #[test]
    fn construction_bank_retrieves_rotates_compiles_and_persists() {
        let mut bank = EpisodicConstructionBank::default_multilingual();
        let first = bank.retrieve_top_k(
            DialogueAct::Query,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "pt",
            None,
            2,
        );
        assert_eq!(first.len(), 2);
        let second = bank.retrieve_top_k(
            DialogueAct::Query,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "pt",
            None,
            1,
        );
        assert_ne!(first[0].id, second[0].id, "recency penalty should rotate phrasing");

        let bpe = ByteBpeTokenizer::train_from_texts(&["hello world".to_string()], BPE_DEFAULT_VOCAB_SIZE);
        let entry = ConstructionEntry {
            id: "t1".into(),
            act: DialogueAct::Query,
            affect: AffectBucket::Neutral,
            confidence: ConfidenceBucket::High,
            lang: "en".into(),
            template: "{SLOT_0} is [MASK] {SLOT_1}.".into(),
            prototype_key: None,
            source: "test".into(),
            clause_role: None,
            relation_hint: None,
        };
        let (ids, holes) = EpisodicConstructionBank::compile_to_canvas(&entry, &bpe, 16, 2);
        assert_eq!(ids.len(), 16);
        assert_eq!(holes.len(), 16);
        assert!(ids.contains(&BPE_COPY_BASE_ID));
        assert!(ids.contains(&(BPE_COPY_BASE_ID + 1)));
        assert!(holes.iter().any(|&h| h));

        let realized = EpisodicConstructionBank::realize_grounded_fallback(
            &entry,
            &["obsidian".into(), "volcanic glass".into(), "dark".into()],
        );
        assert!(realized.contains("obsidian"));
        assert!(realized.contains("volcanic glass"));
        assert!(realized.contains("dark"));
        assert!(!realized.contains("[MASK]"));

        let tmp = std::env::temp_dir().join("m99_bank_test.json");
        bank.save_json(&tmp).expect("save bank");
        let loaded = EpisodicConstructionBank::load_json(&tmp).expect("load bank");
        assert_eq!(loaded.entries.len(), bank.entries.len());
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn m100_quarantine_corroboration_eval_dedup_and_sleep_consolidation() {
        let cfg = ConversationalConsolidationConfig::default();
        let mut bank = EpisodicConstructionBank::default_multilingual();
        bank.load_default_eval_exclusions();
        assert!(bank.eval_exclusion_count() > 0);
        let base_entries = bank.entries.len();

        // Reject non-human provenance (M67).
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                false,
                1,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "What is basalt?",
                "Clearly basalt is a volcanic rock.",
                &["basalt".into(), "volcanic rock".into()],
                0.78,
                1.0,
                "inner_voice",
            ),
            QuarantineAdmissionResult::RejectedProvenance
        );

        // Reject low cosine & low fidelity.
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                true,
                2,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "What is basalt?",
                "Clearly basalt is a volcanic rock.",
                &["basalt".into(), "volcanic rock".into()],
                0.30,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::RejectedQuality("round_trip_cosine")
        );
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                true,
                3,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "What is basalt?",
                "Clearly basalt is a volcanic rock.",
                &["basalt".into(), "volcanic rock".into()],
                0.80,
                0.5,
                "human_chat",
            ),
            QuarantineAdmissionResult::RejectedQuality("plane3_fidelity")
        );

        // Reject verbatim overlap from embedded eval suite.
        let suite: serde_json::Value =
            serde_json::from_str(include_str!("dialogue_bench_suite.json")).expect("parse suite");
        let eval_text = suite["dialogues"][0]["turns"][0]["user_text"]
            .as_str()
            .expect("eval suite user_text")
            .to_string();
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                true,
                4,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                &eval_text,
                "Clearly basalt is a volcanic rock.",
                &["basalt".into(), "volcanic rock".into()],
                0.80,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::RejectedEvalOverlap
        );

        // Single corroboration stays in quarantine during sleep.
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                true,
                10,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "Tell me about obsidian please.",
                "Clearly obsidian is a glassy rock.",
                &["obsidian".into(), "glassy rock".into()],
                0.76,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::Admitted { corroborations: 1 }
        );
        let rep1 = bank.consolidate_in_sleep(&cfg);
        assert_eq!(rep1.promoted, 0);
        assert_eq!(rep1.remaining_quarantined, 1);

        // Second corroboration on a different epoch promotes on next sleep.
        assert_eq!(
            bank.quarantine_verified_turn(
                &cfg,
                true,
                15,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "Can you explain granite geology?",
                "Clearly granite is a hard stone.",
                &["granite".into(), "hard stone".into()],
                0.81,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::Admitted { corroborations: 2 }
        );
        let rep2 = bank.consolidate_in_sleep(&cfg);
        assert_eq!(rep2.promoted, 1);
        assert_eq!(rep2.remaining_quarantined, 0);
        assert_eq!(bank.entries.len(), base_entries + 1);
        assert_eq!(bank.learned_entry_count(), 1);
        assert!(bank
            .entries
            .iter()
            .any(|e| e.source == LEARNED_CONSTRUCTION_SOURCE
                && e.template == "Clearly {SLOT_0} is a {SLOT_1}."));
    }

    #[test]
    fn m101_copula_scaffolding_and_legacy_upgrade_preserves_learned() {
        let bank = EpisodicConstructionBank::default_multilingual();
        assert_eq!(bank.version, DEFAULT_CONSTRUCTION_BANK_VERSION);
        for lang in ["en", "pt", "es", "de"] {
            let expected_copula = match lang {
                "en" => " is ",
                "pt" => " é ",
                "es" => " es ",
                _ => " ist ",
            };
            let q = bank
                .entries
                .iter()
                .find(|e| e.lang == lang && e.act == DialogueAct::Query)
                .expect("query entry");
            assert!(
                q.template.contains(expected_copula),
                "expected copula {expected_copula:?} in {lang} template {:?}",
                q.template
            );
        }

        // Write a legacy v2 bank with one m100 learned entry and verify in-memory upgrade.
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m101_bank_upgrade_{}.json",
            std::process::id()
        ));
        let mut legacy = EpisodicConstructionBank::default_multilingual();
        legacy.version = "m99b-bank-v2".to_string();
        legacy.entries.retain(|e| e.lang == "en");
        for e in &mut legacy.entries {
            e.source = "m99_default".to_string();
            e.template = "{SLOT_0} [MASK] {SLOT_1}.".to_string();
        }
        legacy.entries.push(ConstructionEntry {
            id: "learned_custom".to_string(),
            act: DialogueAct::Query,
            affect: AffectBucket::Neutral,
            confidence: ConfidenceBucket::High,
            lang: "en".to_string(),
            template: "Remember: {SLOT_0} is {SLOT_1}.".to_string(),
            prototype_key: None,
            source: LEARNED_CONSTRUCTION_SOURCE.to_string(),
            clause_role: None,
            relation_hint: None,
        });
        legacy.save_json(&tmp).expect("save legacy");
        let upgraded = EpisodicConstructionBank::load_or_default(&tmp);
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(upgraded.version, DEFAULT_CONSTRUCTION_BANK_VERSION);
        assert!(upgraded
            .entries
            .iter()
            .any(|e| e.id == "learned_custom" && e.source == LEARNED_CONSTRUCTION_SOURCE));
        assert!(upgraded
            .entries
            .iter()
            .any(|e| e.id == "pt_q_2" && e.template.contains(" é ")));
    }

    #[test]
    fn m103_clause_role_retrieval_and_upgrade_preserves_learned() {
        let bank = EpisodicConstructionBank::default_multilingual();
        let loc = bank.retrieve_for_clause_role_readonly(
            DialogueAct::Query,
            ClauseRole::RelationDetail,
            Some(SemanticRelationKind::LocatedIn),
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "en",
            None,
            2,
            &[],
        );
        assert!(!loc.is_empty());
        assert_eq!(loc[0].clause_role, Some(ClauseRole::RelationDetail));
        assert_eq!(loc[0].relation_hint, Some(SemanticRelationKind::LocatedIn));

        let prop_pt = bank.retrieve_for_clause_role_readonly(
            DialogueAct::Query,
            ClauseRole::DistinguishingProperty,
            Some(SemanticRelationKind::HasProperty),
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "pt",
            None,
            2,
            &[],
        );
        assert!(!prop_pt.is_empty());
        assert_eq!(
            prop_pt[0].clause_role,
            Some(ClauseRole::DistinguishingProperty)
        );
        assert!(prop_pt[0].template.contains(" é ") || prop_pt[0].template.contains("destaca"));
    }

    #[test]
    fn m106_user_taught_constructions_support_svo_and_spaceless_sov_bidirectionally() {
        let mut bank = EpisodicConstructionBank::default_multilingual();
        let cfg = ConversationalConsolidationConfig::default();

        // Teach French (SVO) construction online.
        let r_fr1 = bank.quarantine_user_taught_construction(
            &cfg,
            true,
            10,
            "fr",
            DialogueAct::Teach,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "Un chat est un félin.",
            &["chat".to_string(), "félin".to_string()],
            Some(ClauseRole::Definition),
            Some(SemanticRelationKind::Hypernym),
        );
        assert_eq!(r_fr1, QuarantineAdmissionResult::Admitted { corroborations: 1 });

        // Immediate retrieval for unseeded `fr` must return the user-taught FR construction, NOT EN fallback!
        let fr_hits = bank.retrieve_top_k_readonly(
            DialogueAct::Query,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "fr",
            None,
            1,
            &[],
        );
        assert_eq!(fr_hits[0].lang, "fr");
        assert_eq!(fr_hits[0].template, "Un {SLOT_0} est un {SLOT_1}.");

        // Bi-directional comprehension of an unseen French fact.
        let matched_fr = bank
            .match_learned_construction("fr", "Un tigre est un félin.")
            .expect("expected fr bidirectional match");
        assert_eq!(matched_fr.0, "tigre");
        assert_eq!(matched_fr.1, "félin");
        assert_eq!(matched_fr.2, Some(SemanticRelationKind::Hypernym));

        // Teach Japanese (SOV, spaceless) construction online.
        let r_ja1 = bank.quarantine_user_taught_construction(
            &cfg,
            true,
            11,
            "ja",
            DialogueAct::Teach,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "猫は動物です。",
            &["猫".to_string(), "動物".to_string()],
            Some(ClauseRole::Definition),
            Some(SemanticRelationKind::Hypernym),
        );
        assert_eq!(r_ja1, QuarantineAdmissionResult::Admitted { corroborations: 1 });
        let matched_ja = bank
            .match_learned_construction("ja", "犬は動物です。")
            .expect("expected ja bidirectional match");
        assert_eq!(matched_ja.0, "犬");
        assert_eq!(matched_ja.1, "動物");
        assert_eq!(matched_ja.2, Some(SemanticRelationKind::Hypernym));

        // Corroborate on a distinct epoch and verify sleep consolidation persists both.
        let r_fr2 = bank.quarantine_user_taught_construction(
            &cfg,
            true,
            12,
            "fr",
            DialogueAct::Teach,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "Un chat est un félin.",
            &["chat".to_string(), "félin".to_string()],
            Some(ClauseRole::Definition),
            Some(SemanticRelationKind::Hypernym),
        );
        assert_eq!(r_fr2, QuarantineAdmissionResult::Admitted { corroborations: 2 });
        let r_ja2 = bank.quarantine_user_taught_construction(
            &cfg,
            true,
            13,
            "ja",
            DialogueAct::Teach,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            "猫は動物です。",
            &["猫".to_string(), "動物".to_string()],
            Some(ClauseRole::Definition),
            Some(SemanticRelationKind::Hypernym),
        );
        assert_eq!(r_ja2, QuarantineAdmissionResult::Admitted { corroborations: 2 });
        let rep = bank.consolidate_in_sleep(&cfg);
        assert_eq!(rep.promoted, 2);
        assert_eq!(rep.eval_overlap_rejected, 0);
        assert!(bank
            .entries
            .iter()
            .any(|e| e.lang == "fr" && e.source == USER_TAUGHT_CONSTRUCTION_SOURCE));
        assert!(bank
            .entries
            .iter()
            .any(|e| e.lang == "ja" && e.source == USER_TAUGHT_CONSTRUCTION_SOURCE));
    }
}
