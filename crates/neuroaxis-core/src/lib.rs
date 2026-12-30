//! Core domain contracts and mathematical primitives for `neuroaxis`.
//!
//! All conceptual representations in `neuroaxis` are anchored to language-agnostic
//! [`ConceptId`] identifiers rather than surface text tokens. Surface words in
//! English, Portuguese, or any future language are external lexical bindings
//! attached to these concepts.

use std::fmt;

use serde::{Deserialize, Serialize};

pub mod affect;
pub mod concept_program;
pub mod epistemic;
pub mod jepa1;
pub mod multi_causal;
pub mod scientist;
pub mod system1;
pub mod thought_ir;
pub use multi_causal::{
    MultiVarCausalTracker, MultiVarDiscoverySummary, MultiVarDoAction, MultiVarInterventionSpec,
    MultiVarProbe, MultiVarScm, MultiVarScmError, PairCausalState,
};
pub use concept_program::{
    AbstractionStatus, CmpOp, ConceptExpr, ConceptProgram, ConceptProgramLibrary, ConceptType,
    ConceptValue, DEFAULT_MAX_CONCEPT_PROGRAMS, EvalBudget, EvalFailure, HumanCorrectionReport,
    HumanProgramCorrection, MAX_PROGRAM_SAMPLES, MAX_REFUTED_TOMBSTONES, MAX_WAKE_PROGRAM_TRACES,
    NullProgramHost, ProgramExecutionSample, ProgramHost, ProgramTrace, RepairConfig, RepairReport,
    StitchConfig, StitchConsolidationReport, evaluate_expr, evaluate_program,
    expr_guards_concept_with_fallback, match_pattern, repair_concept_programs_in_sleep,
    rewrite_expr_with_concept, stitch_compress_traces, synthesize_discriminating_predicate,
};
pub use thought_ir::{
    AffectToneHint, ConceptUnfoldDefinition, ConceptUnfoldResolver, ContrastCorrectionRecord,
    DEFAULT_UNFOLD_MAX_DEPTH, DiscourseLink, SPEAK_INTENT_SCHEMA_VERSION, SpeakAct, SpeakContext,
    SpeakIntent, SpeechRegister, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode,
    ThoughtSpeechAct, ThoughtStepAction, TurnSpeechPlan, canonical_relation_tag,
    canonicalize_predicate_label, honest_affect_mood_label, is_raw_unnamed_id_surface,
    is_strict_verbatim_candidate, unfold_concept_expr_for_listener, unfold_concept_for_listener,
    unfold_concept_program_for_listener, unfold_for_listener, unfold_speak_intent_for_listener,
    unfold_turn_speech_plan,
};
pub use affect::{
    AffectConfig, AffectModule, AffectSignals, AffectSnapshot, AffectState,
    compute_resource_pressure,
};
pub use epistemic::{
    AgentTrustProfile, BeliefScope, CalibrationMetrics, CapabilityEntry, CounterfactualTwinPair,
    EpistemicBeliefRecord, EpistemicClaimRecord, EpistemicEpisode, EpistemicPerturbation,
    EpistemicPrimitive, EpistemicProgramHost, EpistemicWorldFact, KnowDoAbstain,
    MetacognitiveDecision, SelfModel, SubjectiveOpinion,
};
pub use scientist::{
    CausalHypothesis, CausalPosterior, GroundedActionStep, GroundedAtom, InterventionAction,
    MAX_WAKE_TRACE_BUFFER, PROVISIONAL_SKILL_CONCEPT_BASE, ProceduralSkill, RelationalDerivation,
    RelationalMotif, SkillArg, SkillInstantiation, SkillStep, SkillUtilityStats, SymbolicAtom,
    expected_information_gain, interventional_outcome_prob, select_best_intervention,
    unfold_grounded_step, update_causal_posterior,
};
pub use jepa1::{
    GroundedGoalCodebook, GroundedGoalEntry, JEPA1_CHUNK_LEN, JEPA1_LATENT_DIM,
    JEPA1_MAX_ACTION_DIM, JEPA1_OBS_DIM, Jepa1ActionChunk, Jepa1Config, Jepa1EventSummary,
    Jepa1ExpertId, Jepa1GoalCommand, Jepa1GoalSource, Jepa1Observation, Jepa1TelemetrySnapshot,
    Jepa1TickOutput,
};
pub use system1::{
    ArbitratorConfig, ArbitratorMode, NmiReason, NmiSignal, S1_OBS_DIM, S1ActionOutput,
    S1Observation, S1TelemetrySnapshot, SkillId,
};

/// Standard conceptual latent dimensionality for grounded `neuroaxis` embeddings.
pub const DEFAULT_CONCEPT_DIM: usize = 512;

/// Number of parallel future latent branches emitted by `WorkspaceModel`'s Branch-JEPA head.
pub const NUM_FUTURE_BRANCHES: usize = 4;

/// Compact optional action/skill conditioning width accepted by `WorkspaceModel`.
pub const ACTION_COND_DIM: usize = 8;

/// Maximum number of ordered/role-tagged sensory entities fed per epoch into `WorkspaceModel`'s
/// slot cross-attention (`[B, M <= 8, D]` in `Compact` profile).
pub const MAX_SENSORY_ENTITIES: usize = 8;

/// Maximum number of ordered/role-tagged sensory entities fed per epoch into `JEPA-2 Core v3`
/// (`[B, M <= 16, D]` in `CoreV3` profile, `M55`).
pub const MAX_CORE_V3_ENTITIES: usize = 16;

/// Dual execution mode controlling `JEPA-2` recurrent test-time thinking depth (`M55`, `R-089`).
///
/// - `EmbodiedRealtime`: low-latency `think_steps = 1` paired with `50–200 Hz` CPU `JEPA-1`.
/// - `Deliberative`: epistemic-dispersion-gated `think_steps = 1..6` over `CoreV3`'s shared
///   recurrent Transformer core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExecutionMode {
    #[default]
    EmbodiedRealtime,
    Deliberative,
}

/// Multi-scale horizon conditioning width accepted by `WorkspaceModel::dt_proj` (`HEPA`).
pub const DT_COND_DIM: usize = 8;

/// Cyclic wall-clock + multi-scale time-cell + subjective density descriptor width (`ModalityId::time()`).
pub const TIME_CELL_FEAT_DIM: usize = 24;

/// Compact asymmetric quasimetric / progression coordinate width (`Intrinsic-Energy JEPA` / `SD-JEPA`).
pub const PROGRESS_DIM: usize = 32;

/// Number of canonical downstream decoder channels routed by `OutputRouterModule` (`M22`, `M124-6`).
pub const NUM_DECODER_CHANNELS: usize = 10;

/// Language-agnostic identifier for an internal semantic concept.
///
/// Concepts are *not* English strings; lexical surface forms in any language
/// map onto [`ConceptId`] values inside `neuroaxis-memory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ConceptId(pub u32);

impl fmt::Display for ConceptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "C{}", self.0)
    }
}

/// Identifier for an emergent conceptual category discovered during offline sleep consolidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CategoryId(pub u32);

impl fmt::Display for CategoryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Cat{}", self.0)
    }
}

/// Identifier for a dynamic RIM specialist cell spawned during offline sleep neurogenesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SpecialistId(pub u32);

impl fmt::Display for SpecialistId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Rim{}", self.0)
    }
}

/// Emergent semantic category materialized dynamically during sleep around an anchor concept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmergentCategory {
    pub id: CategoryId,
    pub name: String,
    pub anchor_concept: ConceptId,
    pub prototype: Vec<f32>,
    pub members: Vec<ConceptId>,
    pub origin_sleep_cycle: u64,
}

/// BCP-47 style language tag for external lexical bindings (e.g. `"en"`, `"pt"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LanguageTag(pub String);

impl LanguageTag {
    /// Creates a normalized lowercase language tag.
    pub fn new(tag: impl Into<String>) -> Self {
        Self(tag.into().trim().to_ascii_lowercase())
    }

    /// English language tag (`"en"`).
    pub fn en() -> Self {
        Self("en".to_string())
    }

    /// Portuguese language tag (`"pt"`).
    pub fn pt() -> Self {
        Self("pt".to_string())
    }

    /// Returns the tag string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for LanguageTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Pure-domain tactile / force-torque contact snapshot (`M51`).
/// Supports both dense taxel pressure grids (e.g. `12x32` robot finger sensors) and
/// 6-axis wrist force-torque + slip/compliance cues from MuJoCo or physical robots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TactileSnapshot {
    /// Flattened row-major taxel pressure readings (`grid_rows * grid_cols`).
    #[serde(default)]
    pub taxels: Vec<f32>,
    #[serde(default)]
    pub grid_rows: usize,
    #[serde(default)]
    pub grid_cols: usize,
    /// 6-axis force-torque vector `[fx, fy, fz, tx, ty, tz]`.
    #[serde(default)]
    pub force_torque: [f32; 6],
    /// Estimated tangential slip magnitude (`>= 0.0`).
    #[serde(default)]
    pub slip_estimate: f32,
    /// Estimated surface compliance / softness (`0.0 = rigid`, `1.0 = soft`).
    #[serde(default)]
    pub compliance_estimate: f32,
    /// Whether physical contact is currently active.
    #[serde(default)]
    pub contact_active: bool,
}

impl Default for TactileSnapshot {
    fn default() -> Self {
        Self {
            taxels: Vec::new(),
            grid_rows: 0,
            grid_cols: 0,
            force_torque: [0.0; 6],
            slip_estimate: 0.0,
            compliance_estimate: 0.0,
            contact_active: false,
        }
    }
}

/// Extensible modality tag identifying a sensory/motor channel (`"text"`, `"vision"`,
/// `"audio"`, `"video"`, `"motor"`, `"sensor"`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ModalityId(pub String);

impl ModalityId {
    /// Creates a normalized lowercase modality identifier.
    pub fn new(tag: impl Into<String>) -> Self {
        Self(tag.into().trim().to_ascii_lowercase())
    }

    pub fn text() -> Self {
        Self("text".to_string())
    }

    pub fn vision() -> Self {
        Self("vision".to_string())
    }

    pub fn audio() -> Self {
        Self("audio".to_string())
    }

    pub fn video() -> Self {
        Self("video".to_string())
    }

    pub fn motor() -> Self {
        Self("motor".to_string())
    }

    pub fn sensor() -> Self {
        Self("sensor".to_string())
    }

    pub fn time() -> Self {
        Self("time".to_string())
    }

    /// Source-tagged guarded inner-voice phonological feedback modality (`M24`, `ADR-029`).
    pub fn inner_voice() -> Self {
        Self("inner_voice".to_string())
    }

    /// Spatial binaural audio cue modality (`ILD`, `IPD`, `ITD`, azimuth — `M31`).
    pub fn audio_spatial() -> Self {
        Self("audio_spatial".to_string())
    }

    /// On-demand auditory focus ("auditory fovea") beamformed/fine-hop modality (`M31`).
    pub fn audio_focus() -> Self {
        Self("audio_focus".to_string())
    }

    /// Force-torque / taxel tactile contact modality (`M51`).
    pub fn tactile() -> Self {
        Self("tactile".to_string())
    }

    /// Returns the modality tag string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModalityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Standardized sensory packet emitted by every per-modality [`InputPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensoryFrame {
    pub modality: ModalityId,
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub raw_features: Option<Vec<f32>>,
    #[serde(default)]
    pub text: Option<(LanguageTag, String)>,
    #[serde(default)]
    pub salience: f32,
    #[serde(default)]
    pub source_summary: Option<String>,
    /// True when this frame was generated internally (e.g. `M66` imagination renderer or
    /// latent rollout) rather than observed from external reality (`M67` provenance quarantine).
    #[serde(default)]
    pub is_imagination: bool,
    /// Optional additional grounded `512d` Plane-1 slots emitted by multi-stream or
    /// object/region-centric encoders so `JEPA-2` receives multiple grounded slots directly
    /// instead of squashing an entire frame/clip/turn into 1 global vector (`M119`).
    #[serde(default)]
    pub slots: Vec<Vec<f32>>,
    /// Optional normalized source-frame bounding boxes `[x, y, w, h]` (`0.0..=1.0`)
    /// corresponding 1:1 to `slots` so `JEPA-2`, `VisualDetailBank`, and planners
    /// know where each high-resolution ROI/fovea slot came from in the full frame.
    #[serde(default)]
    pub slot_boxes: Vec<[f32; 4]>,
}

impl SensoryFrame {
    /// Marks whether this frame originates from internal imagination (`M67`).
    pub fn with_imagination(mut self, is_imagination: bool) -> Self {
        self.is_imagination = is_imagination;
        self
    }

    /// Attaches additional grounded Plane-1 slot vectors for multi-slot `JEPA-2` input (`M119`).
    pub fn with_slots(mut self, slots: Vec<Vec<f32>>) -> Self {
        self.slots = slots;
        self
    }

    /// Attaches normalized source-frame bounding boxes `[x, y, w, h]` aligned 1:1 with `slots`.
    pub fn with_slot_boxes(mut self, slot_boxes: Vec<[f32; 4]>) -> Self {
        self.slot_boxes = slot_boxes;
        self
    }
}

/// Coarse grammatical role used by syntactic composition and zero-shot induction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartOfSpeech {
    Determiner,
    Noun,
    ProperNoun,
    Verb,
    MotionVerb,
    Adjective,
    Adverb,
    SpatialPreposition,
    Preposition,
    Pronoun,
    Conjunction,
    Unknown,
}

/// Ontological category of a concept node in associative memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticCategory {
    PhysicalObject,
    LivingBeing,
    Location,
    Action,
    Property,
    SpatialRelation,
    Abstract,
    Unknown,
}

/// Thematic event action role extracted from an utterance's construction grammar (`M39`, `M53b`, `R-059`, `R-061`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeActionRole {
    #[default]
    Neutral,
    Move,
    Acquire,
    Release,
    Transfer,
    NegateLocation,
    UncertainLocation,
    SpatialRelation,
    AssignClass,
    AssignAttribute,
}

/// Spatial, directional, or size-order cue between two entities (`M53b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpatialRelationCue {
    NorthOf,
    SouthOf,
    EastOf,
    WestOf,
    Above,
    Below,
    LeftOf,
    RightOf,
    BiggerThan,
    FitsInside,
}

impl SpatialRelationCue {
    /// Returns the inverse spatial/size relation (`NorthOf <-> SouthOf`, `BiggerThan <-> FitsInside`, etc.).
    pub const fn opposite(self) -> Self {
        match self {
            Self::NorthOf => Self::SouthOf,
            Self::SouthOf => Self::NorthOf,
            Self::EastOf => Self::WestOf,
            Self::WestOf => Self::EastOf,
            Self::Above => Self::Below,
            Self::Below => Self::Above,
            Self::LeftOf => Self::RightOf,
            Self::RightOf => Self::LeftOf,
            Self::BiggerThan => Self::FitsInside,
            Self::FitsInside => Self::BiggerThan,
        }
    }

    /// Returns `(dx, dy, compass_char)` offset of `subject` relative to `reference` for 2D cues.
    /// E.g., `"A is north of B"` -> `A = B + (0, +1)` with compass step `'n'` from `B` to `A`.
    pub const fn delta_2d(self) -> Option<(i32, i32, char)> {
        match self {
            Self::NorthOf | Self::Above => Some((0, 1, 'n')),
            Self::SouthOf | Self::Below => Some((0, -1, 's')),
            Self::EastOf | Self::RightOf => Some((1, 0, 'e')),
            Self::WestOf | Self::LeftOf => Some((-1, 0, 'w')),
            Self::BiggerThan | Self::FitsInside => None,
        }
    }
}

/// Construction-grammar thematic roles & episodic surface bindings attached to an `EpisodicTrace`
/// (`Fillmore 1968`, `Tulving 1972`, `Goldberg 1995`, `M39`, `M53b`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeRoles {
    #[serde(default)]
    pub agent: Option<ConceptId>,
    #[serde(default)]
    pub agent_surface: Option<String>,
    #[serde(default)]
    pub object: Option<ConceptId>,
    #[serde(default)]
    pub object_surface: Option<String>,
    #[serde(default)]
    pub location: Option<ConceptId>,
    #[serde(default)]
    pub location_surface: Option<String>,
    #[serde(default)]
    pub action_role: EpisodeActionRole,
    #[serde(default)]
    pub temporal_rank: Option<i8>,
    #[serde(default)]
    pub extra_agents: Vec<(ConceptId, String)>,
    #[serde(default)]
    pub recipient: Option<ConceptId>,
    #[serde(default)]
    pub recipient_surface: Option<String>,
    #[serde(default)]
    pub alt_location: Option<ConceptId>,
    #[serde(default)]
    pub alt_location_surface: Option<String>,
    #[serde(default)]
    pub spatial_rel: Option<SpatialRelationCue>,
    #[serde(default)]
    pub attribute: Option<ConceptId>,
    #[serde(default)]
    pub attribute_surface: Option<String>,
}

impl EpisodeRoles {
    /// Returns `true` when no thematic role, surface binding, or temporal anchor was populated.
    pub fn is_empty(&self) -> bool {
        self.agent.is_none()
            && self.object.is_none()
            && self.location.is_none()
            && self.action_role == EpisodeActionRole::Neutral
            && self.temporal_rank.is_none()
            && self.extra_agents.is_empty()
            && self.recipient.is_none()
            && self.alt_location.is_none()
            && self.spatial_rel.is_none()
            && self.attribute.is_none()
            && self.attribute_surface.is_none()
    }
}

/// Ontological relation kind between grounded concepts (e.g. from WordNet).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticRelationKind {
    Hypernym,
    Hyponym,
    Meronym,
    Holonym,
    Similar,
    Associated,
    HasProperty,
    PartOf,
    LocatedIn,
    Causes,
    UsedFor,
    ActionTarget,
    DependsOn,
    Antonym,
    /// Directed procedural/operator ordering (`op_A` precedes `op_B`, `M129k-2`, `R-365`).
    Precedes,
}

impl SemanticRelationKind {
    /// Human-readable English predicate phrase for this typed semantic relation.
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Hypernym => "is a",
            Self::Hyponym => "includes",
            Self::Meronym | Self::PartOf => "is part of",
            Self::Holonym => "contains",
            Self::Similar => "is similar to",
            Self::Associated => "is associated with",
            Self::HasProperty => "has",
            Self::LocatedIn => "is located in",
            Self::Causes => "causes",
            Self::UsedFor => "is used for",
            Self::ActionTarget => "acts on",
            Self::DependsOn => "depends on",
            Self::Antonym => "is opposite of",
            Self::Precedes => "precedes",
        }
    }

    /// Human-readable Portuguese predicate phrase for this typed semantic relation.
    pub const fn label_pt(self) -> &'static str {
        match self {
            Self::Hypernym => "é um(a)",
            Self::Hyponym => "inclui",
            Self::Meronym | Self::PartOf => "faz parte de",
            Self::Holonym => "contém",
            Self::Similar => "é semelhante a",
            Self::Associated => "é associado a",
            Self::HasProperty => "tem",
            Self::LocatedIn => "fica em",
            Self::Causes => "causa",
            Self::UsedFor => "serve para",
            Self::ActionTarget => "age sobre",
            Self::DependsOn => "depende de",
            Self::Antonym => "é o oposto de",
            Self::Precedes => "precede",
        }
    }
}

/// Competitive Recurrent Independent Mechanism (RIM) specialist identity.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum SpecialistKind {
    SyntacticRelational,
    SpatialVisual,
    CausalTemporal,
    SurpriseDetector,
}

impl SpecialistKind {
    /// Fixed ordered list of all 4 competitive RIM specialists.
    pub const ALL: [Self; 4] = [
        Self::SyntacticRelational,
        Self::SpatialVisual,
        Self::CausalTemporal,
        Self::SurpriseDetector,
    ];

    /// Zero-based index into specialist arrays (`0..4`).
    pub const fn index(self) -> usize {
        match self {
            Self::SyntacticRelational => 0,
            Self::SpatialVisual => 1,
            Self::CausalTemporal => 2,
            Self::SurpriseDetector => 3,
        }
    }

    /// Maps an index (`0..4`) back to a [`SpecialistKind`].
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::SyntacticRelational),
            1 => Some(Self::SpatialVisual),
            2 => Some(Self::CausalTemporal),
            3 => Some(Self::SurpriseDetector),
            _ => None,
        }
    }

    /// Stable human-readable label used in telemetry and CLI output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SyntacticRelational => "syntactic_relational",
            Self::SpatialVisual => "spatial_visual",
            Self::CausalTemporal => "causal_temporal",
            Self::SurpriseDetector => "surprise_detector",
        }
    }
}

impl fmt::Display for SpecialistKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Autonomous Active Inference policy decision selected per epoch over the Global Workspace.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum PolicyActionKind {
    InternalRuminate,
    FocusAssociation,
    StoreEpisode,
    EmitConceptualResponse,
}

impl PolicyActionKind {
    /// Fixed ordered list of all 4 Active Inference policy actions.
    pub const ALL: [Self; 4] = [
        Self::InternalRuminate,
        Self::FocusAssociation,
        Self::StoreEpisode,
        Self::EmitConceptualResponse,
    ];

    /// Zero-based index into policy probability arrays (`0..4`).
    pub const fn index(self) -> usize {
        match self {
            Self::InternalRuminate => 0,
            Self::FocusAssociation => 1,
            Self::StoreEpisode => 2,
            Self::EmitConceptualResponse => 3,
        }
    }

    /// Maps an index (`0..4`) back to a [`PolicyActionKind`].
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::InternalRuminate),
            1 => Some(Self::FocusAssociation),
            2 => Some(Self::StoreEpisode),
            3 => Some(Self::EmitConceptualResponse),
            _ => None,
        }
    }

    /// Stable human-readable label used in telemetry, CLI, and GUI inspector.
    pub const fn label(self) -> &'static str {
        match self {
            Self::InternalRuminate => "internal_ruminate",
            Self::FocusAssociation => "focus_association",
            Self::StoreEpisode => "store_episode",
            Self::EmitConceptualResponse => "emit_response",
        }
    }
}

impl fmt::Display for PolicyActionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Metadata for a conceptual node stored in `neuroaxis-memory`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptNode {
    pub id: ConceptId,
    pub category: SemanticCategory,
    pub canonical_pos: PartOfSpeech,
    pub definition: Option<String>,
    pub synset_key: Option<String>,
    pub has_visual_prototype: bool,
    pub origin_epoch: u64,
    #[serde(default)]
    pub provisional: bool,
    #[serde(default)]
    pub emergent_category: Option<CategoryId>,
    #[serde(default)]
    pub origin_modality: Option<ModalityId>,
    #[serde(default)]
    pub nameless: bool,
    /// Number of spaced retrieval/activation exercises accumulated across distinct epochs (`R-051`).
    #[serde(default)]
    pub exercise_count: u32,
    /// Last epoch at which this concept was exercised (`R-051`).
    #[serde(default)]
    pub last_exercised_epoch: u64,
    /// Long-term memory stability / storage strength (`>= 1.0`, growing with spaced exercise).
    #[serde(default = "default_one_f32")]
    pub stability: f32,
    /// True for generic meta-ontology root nouns (excluded from emergent category materialization).
    #[serde(default)]
    pub is_ontology_root: bool,
}

impl ConceptNode {
    /// Returns this concept's epistemic entrenchment score (`R-049`, Gärdenfors & Makinson 1988):
    /// foundational dictionary anchors and frequently spaced-exercised concepts carry high
    /// entrenchment, while provisional / newly induced concepts remain easy to revise.
    pub fn epistemic_entrenchment(&self) -> f32 {
        let base = self.stability.max(1.0) + 0.6 * (1.0 + self.exercise_count as f32).ln();
        let with_anchor = if self.synset_key.is_some() {
            base + 4.0
        } else {
            base
        };
        if self.provisional {
            with_anchor * 0.4
        } else {
            with_anchor
        }
    }
}

/// External or empty sensory input received at the start of an epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SensoryInput {
    /// No external stimulus; the continuous stream of consciousness still advances.
    Idle,
    /// A surface utterance tagged with its input language.
    Utterance { lang: LanguageTag, text: String },
    /// A visual prototype embedding (e.g. from a vision encoder), optionally paired with a hint.
    VisualPrototype {
        embedding: Vec<f32>,
        label_hint: Option<(LanguageTag, String)>,
    },
    /// Simultaneous linguistic and visual stimulus enabling cross-modal grounding.
    MultimodalEpisode {
        lang: LanguageTag,
        text: String,
        visual_embedding: Vec<f32>,
    },
    /// Generic single-modality frame emitted by an `InputPipeline`.
    PerceptualFrame(SensoryFrame),
    /// Simultaneous multi-modality frames emitted by independent `InputPipeline`s.
    MultiFrame(Vec<SensoryFrame>),
}

/// Internal or external action selected during an epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CognitiveAction {
    /// Continue internal processing without emitting an external response.
    InternalRuminate,
    /// Direct workspace attention toward a strongly recalled concept.
    FocusAssociation { target: ConceptId, strength: f32 },
    /// Induce a brand-new concept from syntactic/contextual expectation without labeled samples.
    InduceConcept {
        surface: String,
        lang: LanguageTag,
        pos: PartOfSpeech,
        category: SemanticCategory,
        assigned_id: ConceptId,
    },
    /// Induce a brand-new nameless perceptual concept from an unfamiliar non-verbal modality stimulus.
    InducePerceptualConcept {
        modality: ModalityId,
        assigned_id: ConceptId,
    },
    /// Unify two cross-modally linked concepts into one multimodal concept during sleep.
    UnifyConcepts {
        keep: ConceptId,
        absorbed: ConceptId,
        keep_label: String,
        modalities_merged: Vec<ModalityId>,
        evidence: f32,
    },
    /// Bind a surface word (including from a newly observed language) to an existing grounded concept.
    BindLexeme {
        surface: String,
        lang: LanguageTag,
        concept: ConceptId,
        confidence: f32,
    },
    /// Offline memory consolidation triggered during extended `Idle` streaks.
    ConsolidateSleep {
        replayed_episodes: usize,
        synapses_strengthened: usize,
        synapses_pruned: usize,
        mean_degree: f32,
    },
    /// Learn a typed semantic relation (e.g. `towards --Hypernym--> direction`) from natural language.
    LearnRelation {
        subject: ConceptId,
        subject_surface: String,
        relation: SemanticRelationKind,
        target: ConceptId,
        target_surface: String,
        revised_provisional: bool,
    },
    /// Materialize a brand-new emergent conceptual category during offline sleep consolidation.
    MaterializeCategory {
        category_id: CategoryId,
        name: String,
        anchor_concept: ConceptId,
        member_count: usize,
    },
    /// Spawn a brand-new neural RIM specialist cell during offline sleep neurogenesis.
    SpawnSpecialist {
        specialist_id: SpecialistId,
        name: String,
        cluster_size: usize,
        mean_surprise: f32,
    },
    /// Prune or merge an under-utilized or redundant dynamic RIM specialist during sleep.
    PruneSpecialist {
        specialist_id: SpecialistId,
        name: String,
        reason: String,
        merged_into: Option<SpecialistId>,
    },
    /// Lifelong neural plasticity pass consolidating WorkspaceModel (JEPA) and/or ActiveInferencePolicy during sleep.
    ConsolidateNeuralWeights {
        jepa_windows: usize,
        jepa_loss_before: f32,
        jepa_loss_after: f32,
        policy_samples: usize,
        explicit_feedback_count: usize,
        policy_loss_before: f32,
        policy_loss_after: f32,
    },
    /// Sleep plasticity pass adapting a lightweight modal perceptual encoder (`modality -> 256d`)
    /// via mixed-replay + anchor distillation without forgetting prior perceptions.
    ConsolidatePerceptualAdapter {
        modality: ModalityId,
        samples: usize,
        loss_before: f32,
        loss_after: f32,
        anchor_retention: f32,
    },
    /// Intentionally consolidate a salient episodic snapshot in Modern Hopfield memory.
    StoreEpisode { surprise: f32, active_count: usize },
    /// Spontaneous epistemic curiosity question triggered by Active Inference when a
    /// recurring provisional or nameless concept lacks grounding.
    AskQuestion {
        target: ConceptId,
        question: String,
        uncertainty: f32,
    },
    /// Periodic quarantine sweep pruning transient/noise concepts and promoting grounded ones.
    PruneQuarantine {
        expired_count: usize,
        promoted_count: usize,
        remaining_quarantined: usize,
    },
    /// Post-sleep safety retention verification and automatic rollback telemetry.
    SleepRetentionCheck {
        passed: bool,
        rolled_back: bool,
        recall_retention: f32,
        policy_agreement: f32,
        rim_agreement: f32,
        jepa_finite: bool,
        reason: Option<String>,
        #[serde(default = "default_one_f32")]
        worst_domain_retention: f32,
        #[serde(default)]
        worst_domain: Option<String>,
    },
    /// Emit a conceptual response grounded in active workspace concepts.
    EmitConceptualResponse {
        active_concepts: Vec<ConceptId>,
        summary: String,
    },
    /// Revise a stored concept's belief (category/POS) after trusted teaching or corroborated
    /// spaced counter-evidence overcomes its epistemic entrenchment (`M36`, `R-049`, `R-050`).
    ReviseBelief {
        concept: ConceptId,
        surface: String,
        old_category: SemanticCategory,
        new_category: SemanticCategory,
        reason: String,
    },
    /// Active Inference tool/command invocation gated by `SandboxedCommandExecutor` (`M43`).
    InvokeTool {
        program: String,
        args: Vec<String>,
        allowed: bool,
        output: String,
        expected_free_energy: f32,
    },
    /// Fast read-only CPU `JEPA-1` motor reflex executed on a live embodied frame (`M140-4`).
    EmitMotorReflex {
        concept_id: ConceptId,
        expert_id: String,
        action: Vec<f32>,
        latency_us: u64,
    },
}

/// Live telemetry ("EEG") emitted by each tick of the continuous cognitive loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpochTelemetry {
    pub epoch: u64,
    pub input_summary: String,
    pub active_concepts: Vec<(ConceptId, String, f32)>,
    pub recalled_associations: Vec<(ConceptId, String, f32)>,
    pub workspace_energy: f32,
    pub slot_energies: Vec<f32>,
    pub prediction_surprise: f32,
    pub active_specialists: Vec<(SpecialistKind, f32)>,
    #[serde(default)]
    pub active_dynamic_specialists: Vec<(SpecialistId, String, f32)>,
    pub policy_probs: [(PolicyActionKind, f32); 4],
    pub free_energy: f32,
    #[serde(default)]
    pub epistemic_dispersion: f32,
    /// Orthogonal aleatoric uncertainty (`H(pi_theta) + mixture branch spread`, `M146-4`, `R-389`/`R-392`).
    #[serde(default)]
    pub aleatoric_spread: f32,
    #[serde(default)]
    pub elapsed_dt_secs: f32,
    #[serde(default)]
    pub subjective_time_density: f32,
    #[serde(default)]
    pub timestamp_unix_secs: u64,
    #[serde(default)]
    pub router_gates: Vec<(DecoderChannelKind, f32)>,
    #[serde(default)]
    pub is_inner_voice: bool,
    /// True when this epoch received internally imagined frames (`M67` provenance quarantine).
    #[serde(default)]
    pub is_imagination: bool,
    #[serde(default)]
    pub affect: AffectSnapshot,
    /// Optional explicit, ToM-unfolded `ThoughtIR` emitted on active speech/Q&A ticks (`M125-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_ir: Option<ThoughtIR>,
    /// Optional sequential `Think` + `Speak(SpeakIntent)` + `Yield` plan for this turn (`M138`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_speech_plan: Option<TurnSpeechPlan>,
    /// Optional structured contrast belief-correction emitted on this tick (`M138`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast_correction: Option<ContrastCorrectionRecord>,
    pub actions: Vec<CognitiveAction>,
}

/// Summary memory and plasticity counters captured alongside each [`ThoughtState`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeMemoryStats {
    pub concept_count: usize,
    pub nameless_count: usize,
    pub merged_aliases: usize,
    pub synapse_count: usize,
    pub max_synapse_degree: usize,
    pub episode_count: usize,
    pub emergent_categories: usize,
    pub dynamic_specialists: usize,
    pub jepa_updates: u64,
    pub policy_updates: u64,
    pub pending_jepa_windows: usize,
    pub pending_explicit_feedback: usize,
    #[serde(default)]
    pub quarantined_count: usize,
    #[serde(default)]
    pub retention_rollbacks: u64,
}

/// Stereo/mono spatial audio & Plane 2/3 focus telemetry shared across daemon IPC and cockpit UI (`M35`/`M37`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioSpatialTelemetry {
    pub is_stereo: bool,
    pub azimuth_deg: f32,
    pub ild_db: f32,
    pub focus_active: bool,
    pub detail_entries: usize,
}

/// Complete internal state snapshot emitted at the end of each epoch in the continuous loop,
/// consumed downstream by decoupled `OutputPipeline`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThoughtState {
    pub epoch: u64,
    pub elapsed_ms: u64,
    pub step_latency_ms: f64,
    pub preferred_lang: LanguageTag,
    pub is_idle: bool,
    pub idle_streak: u64,
    pub sleep_cycles: u64,
    pub telemetry: EpochTelemetry,
    pub context_state: Vec<f32>,
    pub memory_stats: RuntimeMemoryStats,
}

/// Speech/language utterance emitted by `LanguageOutputPipeline` when un-inhibited.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechOutput {
    pub epoch: u64,
    pub lang: LanguageTag,
    pub text: String,
    pub emit_prob: f32,
    pub triggered_by_milestone: bool,
}

/// Discrete high-level action kind emitted by `MotorActuatorOutputPipeline`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorActionKind {
    Hold,
    OrientFocus,
    Approach,
    Explore,
    Rest,
}

impl MotorActionKind {
    /// Stable lowercase identifier for telemetry, logs, and serialized motor frames.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::OrientFocus => "orient_focus",
            Self::Approach => "approach",
            Self::Explore => "explore",
            Self::Rest => "rest",
        }
    }
}

impl fmt::Display for MotorActionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Continuous motor/actuator control command emitted from thought dynamics into robotics,
/// simulated environments, or external electronics buses (`axes = [linear_vel, angular_yaw, gaze_pitch]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotorCommand {
    pub epoch: u64,
    pub kind: MotorActionKind,
    pub target_concept: Option<ConceptId>,
    pub target_label: Option<String>,
    pub axes: [f32; 3],
    pub intensity: f32,
    pub reason: String,
}

/// Encodes a [`MotorCommand`] into the fixed `[ACTION_COND_DIM]` conditioning vector consumed by
/// `WorkspaceModel`'s `action_proj` (`[ax, ay, az, intensity, one-hot(OrientFocus, Approach, Explore, Hold)]`;
/// zero-intensity `Rest` encodes to all zeros, matching `action_cond = None`).
pub fn encode_motor_action_cond(cmd: &MotorCommand) -> [f32; ACTION_COND_DIM] {
    let sanitize = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut out = [0.0f32; ACTION_COND_DIM];
    out[0] = sanitize(cmd.axes[0]).clamp(-1.0, 1.0);
    out[1] = sanitize(cmd.axes[1]).clamp(-1.0, 1.0);
    out[2] = sanitize(cmd.axes[2]).clamp(-1.0, 1.0);
    out[3] = sanitize(cmd.intensity).clamp(0.0, 1.0);
    match cmd.kind {
        MotorActionKind::OrientFocus => out[4] = 1.0,
        MotorActionKind::Approach => out[5] = 1.0,
        MotorActionKind::Explore => out[6] = 1.0,
        MotorActionKind::Hold => out[7] = 1.0,
        MotorActionKind::Rest => {}
    }
    out
}

/// Compact node snapshot rendered cleanly by UI/EEG subscribers without locking memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EegNodeSnapshot {
    pub id: ConceptId,
    pub label: String,
    pub weight: f32,
    pub is_active: bool,
    pub category: SemanticCategory,
    pub category_display: String,
    pub pos: PartOfSpeech,
    pub definition: Option<String>,
    pub provisional: bool,
    pub nameless: bool,
    pub origin_modality: Option<ModalityId>,
    pub emergent_category: Option<CategoryId>,
    pub modalities: Vec<ModalityId>,
    pub relations: Vec<String>,
    pub neighbors: Vec<(String, f32)>,
}

/// Compact directed/undirected edge snapshot for decoupled EEG graph rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EegEdgeSnapshot {
    pub from: ConceptId,
    pub to: ConceptId,
    pub weight: f32,
    pub is_hypernym: bool,
}

/// Active sub-graph snapshot transmitted inside an [`EegPacket`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EegGraphSnapshot {
    pub nodes: Vec<EegNodeSnapshot>,
    pub edges: Vec<EegEdgeSnapshot>,
}

/// Full decoupled EEG packet emitted each epoch by `EegInspectorOutputPipeline` / `EegOutputSubscriber`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EegPacket {
    pub thought: ThoughtState,
    pub graph: EegGraphSnapshot,
    pub emergent_categories: Vec<(CategoryId, String, usize)>,
    pub dynamic_specialists: Vec<(SpecialistId, String, u64, u64)>,
}

/// Unique normalized identifier for a registered downstream decoder (`M22`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DecoderId(pub String);

impl DecoderId {
    /// Creates a normalized lowercase decoder identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into().trim().to_ascii_lowercase())
    }

    /// Returns the identifier string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for DecoderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Sparse downstream output channel targeted by `OutputRouterModule` (`M22`, `ADR-029`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DecoderChannelKind {
    Silent,
    BrocaSpeech,
    LlmTalker,
    InnerVoice,
    ElectricalSignal,
    MotorActuator,
    AgentBridge,
    /// Native pure-Rust spoken audio output channel (`M45`, shares extensible router slot 7).
    AudioSpeech,
    /// Native pure-Rust Block-Masked-Diffusion text synthesizer (`M57`, shares talker slot 2).
    TextVocoder,
    /// Native grammar-masked AST-hole code synthesizer (`M58`, shares agent slot 6).
    CodeSynth,
    /// Dedicated visual imagination renderer channel (`M124-6`, slot 8).
    VisualImagination,
    /// Dedicated acoustic imagination renderer channel (`M124-6`, slot 9).
    SoundImagination,
    Custom(String),
}

impl DecoderChannelKind {
    /// Stable slot index in `0..NUM_DECODER_CHANNELS` used by `OutputRouterModule`.
    pub fn index(&self) -> usize {
        match self {
            Self::Silent => 0,
            Self::BrocaSpeech => 1,
            Self::LlmTalker | Self::TextVocoder => 2,
            Self::InnerVoice => 3,
            Self::ElectricalSignal => 4,
            Self::MotorActuator => 5,
            Self::AgentBridge | Self::CodeSynth => 6,
            Self::AudioSpeech | Self::Custom(_) => 7,
            Self::VisualImagination => 8,
            Self::SoundImagination => 9,
        }
    }

    /// Converts a router head index `0..NUM_DECODER_CHANNELS` back into a [`DecoderChannelKind`].
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Silent,
            1 => Self::BrocaSpeech,
            2 => Self::LlmTalker,
            3 => Self::InnerVoice,
            4 => Self::ElectricalSignal,
            5 => Self::MotorActuator,
            6 => Self::AgentBridge,
            7 => Self::Custom("custom".to_string()),
            8 => Self::VisualImagination,
            9 => Self::SoundImagination,
            _ => Self::Custom("custom".to_string()),
        }
    }

    /// Canonical list of all 10 router channel slots in index order.
    pub fn builtin_all() -> [Self; NUM_DECODER_CHANNELS] {
        [
            Self::Silent,
            Self::BrocaSpeech,
            Self::LlmTalker,
            Self::InnerVoice,
            Self::ElectricalSignal,
            Self::MotorActuator,
            Self::AgentBridge,
            Self::Custom("custom".to_string()),
            Self::VisualImagination,
            Self::SoundImagination,
        ]
    }

    /// Human-readable lowercase channel label.
    pub fn label(&self) -> &str {
        match self {
            Self::Silent => "silent",
            Self::BrocaSpeech => "broca_speech",
            Self::LlmTalker => "llm_talker",
            Self::InnerVoice => "inner_voice",
            Self::ElectricalSignal => "electrical_signal",
            Self::MotorActuator => "motor_actuator",
            Self::AgentBridge => "agent_bridge",
            Self::AudioSpeech => "audio_speech",
            Self::TextVocoder => "text_vocoder",
            Self::CodeSynth => "code_synth",
            Self::VisualImagination => "visual_imagination",
            Self::SoundImagination => "sound_imagination",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Default [`DecoderId`] matching this channel kind.
    pub fn default_decoder_id(&self) -> DecoderId {
        DecoderId::new(self.label())
    }
}

impl fmt::Display for DecoderChannelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Routed downstream packet dispatched only to selected decoders, preserving the intact `512d`
/// latent payload alongside active concepts and the full [`ThoughtState`] (`M22`, `ADR-029`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutedOutputPacket {
    pub epoch: u64,
    pub decoder_id: DecoderId,
    pub channel: DecoderChannelKind,
    pub gate_prob: f32,
    pub workspace_summary: Vec<f32>,
    pub context_state: Vec<f32>,
    pub active_concepts: Vec<(ConceptId, String, f32)>,
    pub recalled_associations: Vec<(ConceptId, String, f32)>,
    pub thought: ThoughtState,
}

/// Signal encoding mode for a physical electrical output channel (`M23`, `ADR-029`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElectricalChannelMode {
    /// Bounded continuous analog/DAC control signal in `[min_bound, max_bound]`.
    Continuous,
    /// Pulse-width modulation duty cycle strictly in `[0.0, 1.0]`.
    Pwm,
    /// Binary GPIO logic pin strictly `{0.0, 1.0}`.
    Gpio,
}

/// Single bounded electrical channel value emitted by `ElectricalSignalDecoder` (`M23`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElectricalChannelValue {
    pub name: String,
    pub mode: ElectricalChannelMode,
    pub value: f32,
    pub min_bound: f32,
    pub max_bound: f32,
}

/// Multi-channel bounded electrical actuator frame with explicit safe-idle cutoff flag (`M23`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElectricalSignalFrame {
    pub epoch: u64,
    pub safe_idle_cutoff: bool,
    pub channels: Vec<ElectricalChannelValue>,
    pub source_decoder: DecoderId,
}

/// Structured language-agnostic conceptual brief handed to an external LLM "Talker" (`M23`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptBrief {
    pub epoch: u64,
    pub language: LanguageTag,
    pub active_concepts: Vec<(ConceptId, String, f32)>,
    pub recalled_associations: Vec<(ConceptId, String, f32)>,
    pub broca_draft: String,
    pub epistemic_dispersion: f32,
    pub free_energy: f32,
    #[serde(default)]
    pub soft_prompt: Option<Vec<f32>>,
}

/// Origin of a verbalized utterance produced by `LlmTalkerBridge` (`M23`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TalkerSource {
    /// Verbalized by an external attached LLM Talker service.
    ExternalLlm,
    /// Synthesized natively by `neuroaxis`'s non-autoregressive Block-Masked-Diffusion `TextVocoder` (`M57`).
    NativeVocoder,
    /// Synthesized natively by `neuroaxis`'s grammar-masked AST-hole `CodeVocoder` (`M58`).
    NativeCodeVocoder,
    /// Automatically failed over to `neuroaxis`'s native LLM-free Broca v2 speech decoder.
    BrocaFallback,
}

/// Output produced by `LlmTalkerBridge` with source attribution and failover diagnostics (`M23`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TalkerOutput {
    pub epoch: u64,
    pub language: LanguageTag,
    pub text: String,
    pub source: TalkerSource,
    pub latency_ms: f32,
    pub fallback_reason: Option<String>,
}

/// Normalizes a surface token by trimming edge punctuation and lowercasing (UTF-8 aware).
pub fn normalize_token(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
        .to_lowercase()
}

/// Tokenizes text into normalized non-empty word tokens.
pub fn tokenize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(normalize_token)
        .filter(|tok| !tok.is_empty())
        .collect()
}

/// Normalizes a plural English noun to its singular base lemma (`M49`).
///
/// Handles common English irregulars (`mice -> mouse`, `children -> child`), `-ves` nouns
/// (`wolves -> wolf`, `knives -> knife`), `-ies -> -y`, `-ches/-shes/-xes/-zes/-sses`, and
/// productive trailing `-s` while preserving short words (`is`, `us`, `as`) and `-ss`/`-us`/`-is`
/// stems (`grass`, `bus`, `valdris`).
pub fn singularize_en_lemma(word: &str) -> String {
    let w = normalize_token(word);
    match w.as_str() {
        "mice" => return "mouse".to_string(),
        "geese" => return "goose".to_string(),
        "men" => return "man".to_string(),
        "women" => return "woman".to_string(),
        "children" => return "child".to_string(),
        "teeth" => return "tooth".to_string(),
        "feet" => return "foot".to_string(),
        "oxen" => return "ox".to_string(),
        "wolves" | "calves" | "halves" | "leaves" | "loaves" | "shelves" | "thieves" | "elves"
        | "sheaves" => {
            if let Some(stem) = w.strip_suffix("ves") {
                return format!("{stem}f");
            }
        }
        "knives" | "wives" | "lives" => {
            if let Some(stem) = w.strip_suffix("ves") {
                return format!("{stem}fe");
            }
        }
        _ => {}
    }
    if w.is_ascii() && w.len() >= 5 {
        if let Some(stem) = w.strip_suffix("ies") {
            return format!("{stem}y");
        }
        if w.ends_with("ches")
            || w.ends_with("shes")
            || w.ends_with("xes")
            || w.ends_with("zes")
            || w.ends_with("sses")
        {
            return w[..w.len() - 2].to_string();
        }
    }
    if w.is_ascii()
        && w.len() >= 4
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
        && !w.ends_with("os")
    {
        return w[..w.len() - 1].to_string();
    }
    w
}

/// Generates candidate base English lemmas alongside optional morphological POS hints
/// for an inflected surface token.
///
/// Used as a lightweight morphological fallback after explicit lexicon and WordNet `*.exc`
/// exception lookups so inflected utterances (e.g. `"walked"`) resolve onto WordNet base
/// synsets (`"walk"`) while disambiguating verb vs noun senses.
pub fn english_lemma_candidates_with_pos(token: &str) -> Vec<(String, Option<PartOfSpeech>)> {
    let norm = normalize_token(token);
    if norm.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(String, Option<PartOfSpeech>)> = vec![(norm.clone(), None)];
    let irregular: Option<(&'static str, PartOfSpeech)> = match norm.as_str() {
        "went" | "gone" | "going" => Some(("go", PartOfSpeech::MotionVerb)),
        "walked" | "walking" | "walks" => Some(("walk", PartOfSpeech::MotionVerb)),
        "traveled" | "travelled" | "traveling" | "travelling" => {
            Some(("travel", PartOfSpeech::MotionVerb))
        }
        "ran" | "running" => Some(("run", PartOfSpeech::MotionVerb)),
        "entered" | "entering" | "enters" => Some(("enter", PartOfSpeech::MotionVerb)),
        "arrived" | "arriving" | "arrives" => Some(("arrive", PartOfSpeech::MotionVerb)),
        "sailed" | "sailing" | "sails" => Some(("sail", PartOfSpeech::MotionVerb)),
        "flew" | "flying" | "flies" => Some(("fly", PartOfSpeech::MotionVerb)),
        "climbed" | "climbing" => Some(("climb", PartOfSpeech::MotionVerb)),
        "crossed" | "crossing" => Some(("cross", PartOfSpeech::MotionVerb)),
        "stayed" | "staying" => Some(("stay", PartOfSpeech::MotionVerb)),
        "reached" | "reaching" => Some(("reach", PartOfSpeech::MotionVerb)),
        "visited" | "visiting" => Some(("visit", PartOfSpeech::MotionVerb)),
        "left" | "leaving" => Some(("leave", PartOfSpeech::MotionVerb)),
        "approached" => Some(("approach", PartOfSpeech::MotionVerb)),
        "explored" => Some(("explore", PartOfSpeech::MotionVerb)),
        "saw" | "seen" => Some(("see", PartOfSpeech::Verb)),
        "opened" | "opening" | "opens" => Some(("open", PartOfSpeech::Verb)),
        "held" | "holding" => Some(("hold", PartOfSpeech::Verb)),
        "found" | "finding" => Some(("find", PartOfSpeech::Verb)),
        "built" | "building" => Some(("build", PartOfSpeech::Verb)),
        "bought" | "buying" => Some(("buy", PartOfSpeech::Verb)),
        "broke" | "broken" | "breaking" => Some(("break", PartOfSpeech::Verb)),
        "threw" | "throwing" => Some(("throw", PartOfSpeech::Verb)),
        "felt" | "feeling" => Some(("feel", PartOfSpeech::Verb)),
        "became" | "becoming" => Some(("become", PartOfSpeech::Verb)),
        "grew" | "growing" => Some(("grow", PartOfSpeech::Verb)),
        "carried" | "carrying" => Some(("carry", PartOfSpeech::Verb)),
        "grabbed" | "grabbing" => Some(("grab", PartOfSpeech::Verb)),
        "dropped" | "dropping" => Some(("drop", PartOfSpeech::Verb)),
        "lifted" | "lifting" => Some(("lift", PartOfSpeech::Verb)),
        "fixed" | "fixing" => Some(("fix", PartOfSpeech::Verb)),
        "repaired" | "repairing" => Some(("repair", PartOfSpeech::Verb)),
        "cut" | "cutting" => Some(("cut", PartOfSpeech::Verb)),
        "placed" | "placing" => Some(("place", PartOfSpeech::Verb)),
        "painted" | "painting" => Some(("paint", PartOfSpeech::Verb)),
        "forged" | "forging" => Some(("forge", PartOfSpeech::Verb)),
        "examined" | "examining" => Some(("examine", PartOfSpeech::Verb)),
        "tried" | "trying" => Some(("try", PartOfSpeech::Verb)),
        "wanted" | "wanting" => Some(("want", PartOfSpeech::Verb)),
        "seemed" | "seems" => Some(("seem", PartOfSpeech::Verb)),
        "looked" | "looks" => Some(("look", PartOfSpeech::Verb)),
        "remained" | "remains" => Some(("remain", PartOfSpeech::Verb)),
        "blew" => Some(("blow", PartOfSpeech::Verb)),
        "rested" => Some(("rest", PartOfSpeech::Verb)),
        "lay" => Some(("lie", PartOfSpeech::Verb)),
        "was" | "were" | "been" | "am" | "are" | "is" => Some(("be", PartOfSpeech::Verb)),
        "mice" => Some(("mouse", PartOfSpeech::Noun)),
        "leaves" => Some(("leaf", PartOfSpeech::Noun)),
        "wolves" => Some(("wolf", PartOfSpeech::Noun)),
        "children" => Some(("child", PartOfSpeech::Noun)),
        "men" => Some(("man", PartOfSpeech::Noun)),
        "women" => Some(("woman", PartOfSpeech::Noun)),
        "trees" => Some(("tree", PartOfSpeech::Noun)),
        "beaches" => Some(("beach", PartOfSpeech::Noun)),
        "oceans" => Some(("ocean", PartOfSpeech::Noun)),
        "forests" => Some(("forest", PartOfSpeech::Noun)),
        "cities" => Some(("city", PartOfSpeech::Noun)),
        _ => None,
    };
    if let Some((base, pos)) = irregular {
        out.push((base.to_string(), Some(pos)));
    }

    if let Some(stem) = norm.strip_suffix("ies") {
        if stem.len() >= 2 {
            out.push((format!("{stem}y"), None));
        }
    }
    if let Some(stem) = norm.strip_suffix("ied") {
        if stem.len() >= 2 {
            out.push((format!("{stem}y"), Some(PartOfSpeech::Verb)));
        }
    }
    if let Some(stem) = norm.strip_suffix("ed") {
        if stem.len() >= 2 {
            out.push((stem.to_string(), Some(PartOfSpeech::Verb)));
            out.push((format!("{stem}e"), Some(PartOfSpeech::Verb)));
            let bytes = stem.as_bytes();
            if bytes.len() >= 2
                && bytes[bytes.len() - 1].is_ascii_alphabetic()
                && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
            {
                if let Some(trimmed) = stem.get(..stem.len() - 1) {
                    out.push((trimmed.to_string(), Some(PartOfSpeech::Verb)));
                }
            }
        }
    }
    if let Some(stem) = norm.strip_suffix("ing") {
        if stem.len() >= 2 {
            out.push((stem.to_string(), Some(PartOfSpeech::Verb)));
            out.push((format!("{stem}e"), Some(PartOfSpeech::Verb)));
            let bytes = stem.as_bytes();
            if bytes.len() >= 2
                && bytes[bytes.len() - 1].is_ascii_alphabetic()
                && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
            {
                if let Some(trimmed) = stem.get(..stem.len() - 1) {
                    out.push((trimmed.to_string(), Some(PartOfSpeech::Verb)));
                }
            }
        }
    }
    if let Some(stem) = norm.strip_suffix("es") {
        if stem.len() >= 2 {
            out.push((stem.to_string(), None));
        }
    }
    if let Some(stem) = norm.strip_suffix('s') {
        if stem.len() >= 2 && !norm.ends_with("ss") {
            out.push((stem.to_string(), None));
        }
    }

    dedup_lemma_candidates(out)
}

fn dedup_lemma_candidates(
    candidates: Vec<(String, Option<PartOfSpeech>)>,
) -> Vec<(String, Option<PartOfSpeech>)> {
    let mut deduped: Vec<(String, Option<PartOfSpeech>)> = Vec::with_capacity(candidates.len());
    for (lemma, pos) in candidates {
        if let Some(existing) = deduped.iter_mut().find(|(l, _)| *l == lemma) {
            if existing.1.is_none() {
                existing.1 = pos;
            }
        } else {
            deduped.push((lemma, pos));
        }
    }
    deduped
}

/// Generates candidate base English lemmas for an inflected surface token.
///
/// Used as a lightweight morphological fallback after explicit lexicon and
/// WordNet `*.exc` exception lookups so inflected utterances (e.g. `"walked"`)
/// resolve onto WordNet base synsets (`"walk"`).
pub fn english_lemma_candidates(token: &str) -> Vec<String> {
    english_lemma_candidates_with_pos(token)
        .into_iter()
        .map(|(lemma, _)| lemma)
        .collect()
}

/// Generates candidate base Portuguese lemmas alongside optional morphological POS hints
/// for an inflected surface token (UTF-8 aware).
pub fn portuguese_lemma_candidates_with_pos(token: &str) -> Vec<(String, Option<PartOfSpeech>)> {
    let norm = normalize_token(token);
    if norm.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(String, Option<PartOfSpeech>)> = vec![(norm.clone(), None)];

    let irregular: Option<(&'static str, PartOfSpeech)> = match norm.as_str() {
        "caminhou" | "caminhava" | "caminhando" | "caminha" | "caminharam" => {
            Some(("caminhar", PartOfSpeech::MotionVerb))
        }
        "andou" | "andava" | "andando" | "anda" | "andaram" => {
            Some(("andar", PartOfSpeech::MotionVerb))
        }
        "viajou" | "viajava" | "viajando" | "viaja" | "viajaram" => {
            Some(("viajar", PartOfSpeech::MotionVerb))
        }
        "foi" | "ia" | "indo" | "vai" | "foram" | "vão" => {
            Some(("ir", PartOfSpeech::MotionVerb))
        }
        "chegou" | "chegava" | "chegando" | "chega" | "chegaram" => {
            Some(("chegar", PartOfSpeech::MotionVerb))
        }
        "entrou" | "entrava" | "entrando" | "entra" | "entraram" => {
            Some(("entrar", PartOfSpeech::MotionVerb))
        }
        "correu" | "corria" | "correndo" | "corre" | "correram" => {
            Some(("correr", PartOfSpeech::MotionVerb))
        }
        "atravessou" | "atravessava" | "atravessando" | "atravessa" | "atravessaram" => {
            Some(("atravessar", PartOfSpeech::MotionVerb))
        }
        "navegou" | "navegava" | "navegando" => Some(("navegar", PartOfSpeech::MotionVerb)),
        "voou" | "voava" | "voando" => Some(("voar", PartOfSpeech::MotionVerb)),
        "subiu" | "subia" | "subindo" | "sobe" => Some(("subir", PartOfSpeech::MotionVerb)),
        "saiu" | "saía" | "saindo" | "sai" => Some(("sair", PartOfSpeech::MotionVerb)),
        "explorou" | "explorava" | "explorando" => Some(("explorar", PartOfSpeech::MotionVerb)),
        "viu" | "via" | "vendo" | "vê" | "viram" => Some(("ver", PartOfSpeech::Verb)),
        "abriu" | "abria" | "abrindo" | "abre" | "abriram" => Some(("abrir", PartOfSpeech::Verb)),
        "carregou" | "carregando" | "carrega" => Some(("carregar", PartOfSpeech::Verb)),
        "segurou" | "segurando" | "segura" => Some(("segurar", PartOfSpeech::Verb)),
        "encontrou" | "encontrando" | "encontra" => Some(("encontrar", PartOfSpeech::Verb)),
        "construiu" | "construindo" => Some(("construir", PartOfSpeech::Verb)),
        "quebrou" | "quebrando" => Some(("quebrar", PartOfSpeech::Verb)),
        "colocou" | "colocando" => Some(("colocar", PartOfSpeech::Verb)),
        "descansou" | "descansando" => Some(("descansar", PartOfSpeech::Verb)),
        "é" | "era" | "eram" | "são" | "estava" | "está" | "estão" => {
            Some(("ser", PartOfSpeech::Verb))
        }
        "parece" | "parecia" | "parecem" => Some(("parecer", PartOfSpeech::Verb)),
        "ficou" | "ficava" | "fica" => Some(("ficar", PartOfSpeech::Verb)),
        "pode" | "podia" | "podem" => Some(("poder", PartOfSpeech::Verb)),
        "deve" | "deveria" | "devem" => Some(("dever", PartOfSpeech::Verb)),
        _ => None,
    };
    if let Some((base, pos)) = irregular {
        out.push((base.to_string(), Some(pos)));
    }

    for suffix in ["aram", "avam", "ando", "ou", "ava"] {
        if let Some(stem) = norm.strip_suffix(suffix) {
            if stem.chars().count() >= 2 {
                out.push((format!("{stem}ar"), Some(PartOfSpeech::Verb)));
            }
        }
    }
    for suffix in ["eram", "endo", "eu", "ia"] {
        if let Some(stem) = norm.strip_suffix(suffix) {
            if stem.chars().count() >= 2 {
                out.push((format!("{stem}er"), Some(PartOfSpeech::Verb)));
            }
        }
    }
    for suffix in ["iram", "indo", "iu"] {
        if let Some(stem) = norm.strip_suffix(suffix) {
            if stem.chars().count() >= 2 {
                out.push((format!("{stem}ir"), Some(PartOfSpeech::Verb)));
            }
        }
    }
    if let Some(stem) = norm.strip_suffix("ões") {
        if stem.chars().count() >= 2 {
            out.push((format!("{stem}ão"), None));
        }
    }
    if let Some(stem) = norm.strip_suffix("ais") {
        if stem.chars().count() >= 2 {
            out.push((format!("{stem}al"), None));
        }
    }
    if let Some(stem) = norm.strip_suffix("es") {
        if stem.chars().count() >= 3 {
            out.push((stem.to_string(), None));
        }
    }
    if let Some(stem) = norm.strip_suffix("as") {
        if stem.chars().count() >= 2 {
            out.push((format!("{stem}a"), None));
            out.push((format!("{stem}o"), None));
        }
    }
    if let Some(stem) = norm.strip_suffix("os") {
        if stem.chars().count() >= 2 {
            out.push((format!("{stem}o"), None));
        }
    }
    if let Some(stem) = norm.strip_suffix('s') {
        if stem.chars().count() >= 3 {
            out.push((stem.to_string(), None));
        }
    }
    if norm.chars().count() >= 4 {
        if let Some(stem) = norm.strip_suffix('o') {
            if stem.chars().count() >= 3 {
                out.push((format!("{stem}ar"), Some(PartOfSpeech::Verb)));
                out.push((format!("{stem}er"), Some(PartOfSpeech::Verb)));
                out.push((format!("{stem}ir"), Some(PartOfSpeech::Verb)));
            }
        }
        if let Some(stem) = norm.strip_suffix('a') {
            out.push((format!("{stem}o"), None));
            if stem.chars().count() >= 3 {
                out.push((format!("{stem}ar"), Some(PartOfSpeech::Verb)));
            }
        }
    }

    dedup_lemma_candidates(out)
}

/// Computes the Euclidean (L2) norm of a slice.
pub fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Returns an L2-normalized copy of `v`, or zeros if its norm is negligible.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = l2_norm(v);
    if norm <= 1e-8 || !norm.is_finite() {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

/// Computes cosine similarity between two equal-length slices (returns `0.0` on mismatch or zero norm).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-8 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Computes the Euclidean distance between two equal-length vectors.
pub fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

/// Deterministic FNV-1a 64-bit hash for reproducible seed derivation.
pub fn stable_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Generates a reproducible L2-normalized vector of dimension `dim` from `seed`.
pub fn deterministic_unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Map upper 24 bits deterministically to [-1.0, 1.0].
        let unit = ((z >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit);
    }
    l2_normalize(&out)
}

/// Encodes a prediction horizon `dt` (relative to 1 nominal tick) into a bounded
/// `[DT_COND_DIM]` multi-scale log-harmonic feature vector (`HEPA`).
///
/// Returns exact zeros when `dt == 1.0`, `dt <= 0.0`, or non-finite so `dt_cond = None`
/// and `dt_cond = Some(encode_dt_features(1.0))` are bit-for-bit identical.
pub fn encode_dt_features(dt: f32) -> [f32; DT_COND_DIM] {
    if !dt.is_finite() || dt <= 0.0 {
        return [0.0; DT_COND_DIM];
    }
    let u = dt.clamp(1e-3, 1e6).ln();
    [
        (u / 2.5).clamp(-2.0, 2.0),
        u.tanh(),
        u.sin(),
        1.0 - u.cos(),
        (2.0 * u).sin(),
        1.0 - (2.0 * u).cos(),
        (4.0 * u).sin(),
        1.0 - (4.0 * u).cos(),
    ]
}

/// Returns current wall-clock Unix seconds (`0` if system clock precedes the Unix epoch).
pub fn current_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Computes continuous exponential decay factor $e^{-\Delta t / \tau}$ clipped to `[0.0, 1.0]`.
pub fn exponential_decay_factor(dt_secs: f32, tau_secs: f32) -> f32 {
    if !dt_secs.is_finite() || dt_secs <= 0.0 {
        return 1.0;
    }
    if !tau_secs.is_finite() || tau_secs <= 1e-6 {
        return 0.0;
    }
    (-dt_secs / tau_secs).exp().clamp(0.0, 1.0)
}

/// Encodes wall-clock circadian/calendar harmonics (10 dims), 4 multi-scale log/exponential
/// time-cell intervals (`dt_tick`, `dt_last_user`, `dt_last_novel`, `dt_last_sleep`, 12 dims),
/// and subjective cognitive time density (2 dims) into `[TIME_CELL_FEAT_DIM]`.
pub fn encode_time_cells(
    unix_secs: u64,
    dt_tick_secs: f32,
    dt_last_user_secs: f32,
    dt_last_novel_secs: f32,
    dt_last_sleep_secs: f32,
    subjective_density: f32,
) -> [f32; TIME_CELL_FEAT_DIM] {
    let mut out = [0.0f32; TIME_CELL_FEAT_DIM];
    let periods: [u64; 5] = [60, 3_600, 86_400, 604_800, 31_557_600];
    for (idx, &p) in periods.iter().enumerate() {
        let phase = std::f64::consts::TAU * ((unix_secs % p) as f64 / (p as f64));
        let p32 = phase as f32;
        out[idx * 2] = p32.sin();
        out[idx * 2 + 1] = p32.cos();
    }

    let intervals = [
        dt_tick_secs,
        dt_last_user_secs,
        dt_last_novel_secs,
        dt_last_sleep_secs,
    ];
    for (idx, &raw_dt) in intervals.iter().enumerate() {
        let dt = if raw_dt.is_finite() {
            raw_dt.max(0.0)
        } else {
            0.0
        };
        let base = 10 + idx * 3;
        out[base] = (dt.ln_1p() / 10.0).clamp(0.0, 1.5);
        out[base + 1] = 1.0 - (-dt / 60.0).exp();
        out[base + 2] = 1.0 - (-dt / 3600.0).exp();
    }

    let d = if subjective_density.is_finite() {
        subjective_density.clamp(0.0, 10.0)
    } else {
        0.0
    };
    out[22] = (d.ln_1p() / 2.5).clamp(0.0, 1.5);
    out[23] = d / (1.0 + d);
    out
}

/// Formats an elapsed duration in seconds cleanly for EN or PT temporal answers.
pub fn format_relative_duration(delta_secs: u64, is_pt: bool) -> String {
    if delta_secs < 5 {
        if is_pt {
            "agora mesmo".to_string()
        } else {
            "just now".to_string()
        }
    } else if delta_secs < 60 {
        if is_pt {
            format!("há {delta_secs}s")
        } else {
            format!("{delta_secs}s ago")
        }
    } else if delta_secs < 3_600 {
        let mins = delta_secs / 60;
        if is_pt {
            format!("há {mins} min")
        } else {
            format!("{mins}m ago")
        }
    } else if delta_secs < 86_400 {
        let hours = delta_secs / 3_600;
        if is_pt {
            format!("há {hours}h")
        } else {
            format!("{hours}h ago")
        }
    } else {
        let days = delta_secs / 86_400;
        if is_pt {
            format!("há {days} dias")
        } else {
            format!("{days}d ago")
        }
    }
}

/// Blends weighted vectors and L2-normalizes the result.
pub fn blend_unit_vecs(weighted: &[(&[f32], f32)], dim: usize) -> Vec<f32> {
    let mut acc = vec![0.0f32; dim];
    for &(vec, weight) in weighted {
        if vec.len() != dim || !weight.is_finite() {
            continue;
        }
        for (dst, &src) in acc.iter_mut().zip(vec.iter()) {
            *dst += src * weight;
        }
    }
    l2_normalize(&acc)
}

fn default_one_f32() -> f32 {
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_vectors_are_unit_normalized() {
        let v = deterministic_unit_vec(42, 64);
        assert_eq!(v.len(), 64);
        assert!((l2_norm(&v) - 1.0).abs() < 1e-5);
        assert_eq!(v, deterministic_unit_vec(42, 64));
    }

    #[test]
    fn tokenize_normalizes_punctuation_and_case() {
        let tokens = tokenize_words("The traveler walked toward Valdris!");
        assert_eq!(tokens, vec!["the", "traveler", "walked", "toward", "valdris"]);
    }

    #[test]
    fn english_lemma_candidates_with_pos_tags_verbal_inflections() {
        let walked = english_lemma_candidates_with_pos("walked");
        assert!(
            walked
                .iter()
                .any(|(lemma, pos)| lemma == "walk" && *pos == Some(PartOfSpeech::MotionVerb)),
            "expected 'walked' to produce ('walk', Some(MotionVerb)), got {walked:?}"
        );

        let jumped = english_lemma_candidates_with_pos("jumped");
        assert!(
            jumped
                .iter()
                .any(|(lemma, pos)| lemma == "jump" && *pos == Some(PartOfSpeech::Verb)),
            "expected 'jumped' to produce ('jump', Some(Verb)), got {jumped:?}"
        );
    }

    #[test]
    fn portuguese_unicode_tokenization_and_morphology() {
        let tokens = tokenize_words("Água! É para a Planície, e não à Xícara.");
        assert_eq!(
            tokens,
            vec!["água", "é", "para", "a", "planície", "e", "não", "à", "xícara"]
        );
        assert_ne!(normalize_token("É"), normalize_token("e"));
        assert_ne!(normalize_token("À"), normalize_token("a"));

        let caminhou = portuguese_lemma_candidates_with_pos("caminhou");
        assert!(
            caminhou
                .iter()
                .any(|(l, p)| l == "caminhar" && *p == Some(PartOfSpeech::MotionVerb))
        );
        let abriu = portuguese_lemma_candidates_with_pos("abriu");
        assert!(
            abriu
                .iter()
                .any(|(l, p)| l == "abrir" && *p == Some(PartOfSpeech::Verb))
        );
        let praias = portuguese_lemma_candidates_with_pos("praias");
        assert!(praias.iter().any(|(l, _)| l == "praia"));
        let florestas = portuguese_lemma_candidates_with_pos("florestas");
        assert!(florestas.iter().any(|(l, _)| l == "floresta"));

        let banco = portuguese_lemma_candidates_with_pos("banco");
        assert!(
            banco
                .iter()
                .any(|(l, p)| l == "bancar" && *p == Some(PartOfSpeech::Verb)),
            "expected 'banco' to propose ('bancar', Some(Verb)), got {banco:?}"
        );
        let corro = portuguese_lemma_candidates_with_pos("corro");
        assert!(
            corro
                .iter()
                .any(|(l, p)| l == "correr" && *p == Some(PartOfSpeech::Verb))
        );
        let parto = portuguese_lemma_candidates_with_pos("parto");
        assert!(
            parto
                .iter()
                .any(|(l, p)| l == "partir" && *p == Some(PartOfSpeech::Verb))
        );
        let banca = portuguese_lemma_candidates_with_pos("banca");
        assert!(
            banca
                .iter()
                .any(|(l, p)| l == "bancar" && *p == Some(PartOfSpeech::Verb))
        );
    }

    #[test]
    fn encode_dt_features_zero_at_unit_horizon_and_bounded() {
        assert_eq!(encode_dt_features(1.0), [0.0; DT_COND_DIM]);
        assert_eq!(encode_dt_features(0.0), [0.0; DT_COND_DIM]);
        assert_eq!(encode_dt_features(f32::NAN), [0.0; DT_COND_DIM]);

        let horizons = [1.0f32, 2.0, 4.0, 8.0];
        let encoded: Vec<[f32; DT_COND_DIM]> =
            horizons.iter().map(|&dt| encode_dt_features(dt)).collect();
        for vec in &encoded {
            for &x in vec {
                assert!(x.is_finite() && x.abs() <= 2.5, "out-of-bounds dt feature {x}");
            }
        }
        for i in 0..encoded.len() {
            for j in (i + 1)..encoded.len() {
                assert_ne!(
                    encoded[i], encoded[j],
                    "horizons {} and {} must be distinct",
                    horizons[i], horizons[j]
                );
            }
        }
    }

    #[test]
    fn encode_motor_action_cond_bounded_and_distinct() {
        let rest_zero = MotorCommand {
            epoch: 0,
            kind: MotorActionKind::Rest,
            target_concept: None,
            target_label: None,
            axes: [0.0, 0.0, 0.0],
            intensity: 0.0,
            reason: String::new(),
        };
        assert_eq!(encode_motor_action_cond(&rest_zero), [0.0; ACTION_COND_DIM]);

        let approach = MotorCommand {
            epoch: 1,
            kind: MotorActionKind::Approach,
            target_concept: None,
            target_label: None,
            axes: [2.5, f32::NAN, -3.0],
            intensity: 1.8,
            reason: "approach".to_string(),
        };
        let a_vec = encode_motor_action_cond(&approach);
        assert_eq!(a_vec, [1.0, 0.0, -1.0, 1.0, 0.0, 1.0, 0.0, 0.0]);

        let orient = MotorCommand {
            kind: MotorActionKind::OrientFocus,
            axes: [0.0, 0.8, 0.0],
            intensity: 0.5,
            ..approach
        };
        let o_vec = encode_motor_action_cond(&orient);
        assert_eq!(o_vec, [0.0, 0.8, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]);
        assert_ne!(a_vec, o_vec);
    }

    #[test]
    fn time_cells_distinguish_circadian_phase_and_pause_scales() {
        let base_ts = 1_700_000_000u64;
        let morning = encode_time_cells(base_ts, 0.1, 2.0, 5.0, 120.0, 1.2);
        let later_day = encode_time_cells(base_ts + 21_600, 0.1, 2.0, 5.0, 120.0, 1.2);
        let long_pause = encode_time_cells(base_ts, 28_800.0, 28_800.0, 28_800.0, 28_800.0, 0.05);

        assert!(morning.iter().all(|v| v.is_finite() && v.abs() <= 1.5));
        assert!(later_day.iter().all(|v| v.is_finite() && v.abs() <= 1.5));
        assert!(long_pause.iter().all(|v| v.is_finite() && v.abs() <= 1.5));
        assert_ne!(morning, later_day);
        assert_ne!(morning, long_pause);
        assert!(long_pause[10] > morning[10]);
        assert!(morning[22] > long_pause[22]);
    }

    #[test]
    fn exponential_decay_is_tick_rate_invariant() {
        let one_step = exponential_decay_factor(10.0, 5.0);
        let ten_steps = (0..10)
            .fold(1.0f32, |acc, _| acc * exponential_decay_factor(1.0, 5.0));
        assert!((one_step - ten_steps).abs() < 1e-5, "{one_step} vs {ten_steps}");
        assert_eq!(exponential_decay_factor(0.0, 5.0), 1.0);
        assert_eq!(exponential_decay_factor(f32::NAN, 5.0), 1.0);
        assert_eq!(exponential_decay_factor(5.0, 0.0), 0.0);
    }

    #[test]
    fn format_relative_duration_covers_en_and_pt_scales() {
        assert_eq!(format_relative_duration(2, false), "just now");
        assert_eq!(format_relative_duration(2, true), "agora mesmo");
        assert_eq!(format_relative_duration(45, false), "45s ago");
        assert_eq!(format_relative_duration(45, true), "há 45s");
        assert_eq!(format_relative_duration(180, false), "3m ago");
        assert_eq!(format_relative_duration(180, true), "há 3 min");
        assert_eq!(format_relative_duration(7200, false), "2h ago");
        assert_eq!(format_relative_duration(7200, true), "há 2h");
        assert_eq!(format_relative_duration(172_800, false), "2d ago");
        assert_eq!(format_relative_duration(172_800, true), "há 2 dias");
    }

    #[test]
    fn singularize_en_lemma_handles_regular_and_irregular_plurals() {
        assert_eq!(singularize_en_lemma("wolves"), "wolf");
        assert_eq!(singularize_en_lemma("mice"), "mouse");
        assert_eq!(singularize_en_lemma("cats"), "cat");
        assert_eq!(singularize_en_lemma("sheep"), "sheep");
        assert_eq!(singularize_en_lemma("cities"), "city");
        assert_eq!(singularize_en_lemma("foxes"), "fox");
        assert_eq!(singularize_en_lemma("knives"), "knife");
        assert_eq!(singularize_en_lemma("grass"), "grass");
        assert_eq!(singularize_en_lemma("valdris"), "valdris");
        assert_eq!(singularize_en_lemma("is"), "is");
    }

    #[test]
    fn text_vocoder_channel_and_source_contracts_roundtrip() {
        let ch = DecoderChannelKind::TextVocoder;
        assert_eq!(ch.index(), DecoderChannelKind::LlmTalker.index());
        assert_eq!(ch.index(), 2);
        assert_eq!(ch.label(), "text_vocoder");
        let src = TalkerSource::NativeVocoder;
        let json = serde_json::to_string(&src).expect("serialize NativeVocoder");
        let back: TalkerSource = serde_json::from_str(&json).expect("deserialize NativeVocoder");
        assert_eq!(back, TalkerSource::NativeVocoder);

        let cch = DecoderChannelKind::CodeSynth;
        assert_eq!(cch.index(), DecoderChannelKind::AgentBridge.index());
        assert_eq!(cch.index(), 6);
        assert_eq!(cch.label(), "code_synth");
        let csrc = TalkerSource::NativeCodeVocoder;
        let cjson = serde_json::to_string(&csrc).expect("serialize NativeCodeVocoder");
        let cback: TalkerSource = serde_json::from_str(&cjson).expect("deserialize NativeCodeVocoder");
        assert_eq!(cback, TalkerSource::NativeCodeVocoder);
    }
}
