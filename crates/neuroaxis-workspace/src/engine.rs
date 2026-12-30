//! Continuous stream-of-consciousness cognitive loop (`CognitiveEngine`).

use std::collections::HashMap;

use burn::prelude::*;
use burn::tensor::TensorData;
use neuroaxis_core::{
    ACTION_COND_DIM, CognitiveAction, ConceptId, DT_COND_DIM, DecoderChannelKind, EpochTelemetry,
    LanguageTag, ModalityId, MotorCommand, NUM_FUTURE_BRANCHES, NmiReason,
    NmiSignal, PartOfSpeech, PolicyActionKind, S1Observation, SemanticRelationKind, SensoryFrame,
    SensoryInput, SkillId, SpecialistKind, blend_unit_vecs, cosine_similarity, current_unix_secs,
    encode_dt_features, encode_motor_action_cond, exponential_decay_factor, l2_distance, l2_norm,
    l2_normalize, tokenize_words,
};
use neuroaxis_grounding::{ContextualTextEncoder, PlausibilityScorer, SenseHead};
use neuroaxis_memory::{
    AssociativeMemory, RelationSource, RelationTriple, SleepConfig, ThoughtOracle,
};

use crate::audio_spatial::{
    AcousticDetailBank, AcousticDetailEntry, DEFAULT_ACOUSTIC_DETAIL_CAPACITY,
};
use crate::deep_sleep::{
    DeepSleepConfig, DeepSleepDistiller, DeepSleepReport, GroundedAnchorSample, RoleDistillExample,
    SpeechDistillSample,
};
use crate::discourse::{
    DialogueAct, DialogueTurn, DiscourseMemory, normalize_discourse_text_with_grammar,
    segment_clauses_with_grammar, try_handle_contrast_repair,
    try_handle_contrast_repair_from_spans, try_induce_typed_relations_with_grammar,
};
use crate::construction_bank::{
    AffectBucket, ConfidenceBucket, ConversationalConsolidationConfig, EpisodicConstructionBank,
    QuarantineAdmissionResult,
};
use crate::encoder_alignment::{AlignedEncoderBridge, AnchorPair, semantic_drift_compensation};
use crate::frame_learner::SyntacticFrameLearner;
use crate::fusion_hygiene::{
    HostFusionHygieneCache, fuse_streams_default, stream_index_for_modality,
};
use crate::generator::generate_conceptual_response_with_grammar;
use crate::grammar_rules::GrammarRuleStore;
use crate::input_pipeline::{
    InputPipeline, TimeInputPipeline, TimeObservation, process_perceptual_frame_with_vram,
};
use crate::language_learner::LanguageSelfLearner;
use crate::l3_immersion::{L3ImmersionConfig, L3ImmersionReport, UnsupervisedL3Immersion};
use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::neurogenesis::{DynamicRimPool, DynamicSpecialistSummary, NeurogenesisConfig};
use crate::output_router::HostOutputRouterCache;
use crate::perceptual_adapter::PerceptualAdapterBank;
use crate::plasticity::{NeuralPlasticityStats, SleepPlasticityConfig, SleepPlasticityEngine};
use crate::policy::{
    ActiveInferencePolicy, NUM_POLICY_ACTIONS, POLICY_CUE_DIM, PolicyConfig, PolicyCueFeatures,
    ranked_policy_probs,
};
use crate::qa::{MemoryQaResult, try_answer_memory_query_with_grammar};
use crate::reasoning::{AbstractReasoner, HypothesisVerdict, is_ungrounded};
use crate::retention_gate::{SleepRetentionConfig, SleepRetentionGate, SleepRetentionReport};
use crate::rim::{
    NUM_SPECIALISTS, RIM_GATE_DIM, RimConfig, RimCueFeatures, RimSpecialistBank,
    rim_routing_slot_bias_with_mat, rim_slot_gate_matrix,
};
use crate::specialists::{
    CausalTemporalSpecialist, SpatialVisualSpecialist, SurpriseDetectorSpecialist,
    SyntacticRelationalSpecialist,
};
use crate::speech_decoder::{
    HostSpeechDecoderCache, compose_curiosity_question,
    decode_thought_to_speech_with_relations_and_grammar,
};
use crate::system1::{CompiledS1Skill, S2Demonstration, S2DemonstrationBuffer, S2ToS1Compiler};
use crate::text_multiview::TextZoom;
use crate::text_planes::{
    DEFAULT_TEXT_DETAIL_CAPACITY, PendingClarification, TextDetailBank, TextDetailEntry,
    detect_verbatim_query_kind, maybe_run_text_focus, try_parse_clarification_reply,
};
use crate::vram_memory::VramMemoryIndex;

/// Seeds per idle thinking pass (`M114`), at up to 3 latent steps each.
const MAX_THOUGHT_SEEDS: usize = 24;

type MicroAdaptSample = (ConceptId, Vec<f32>, Vec<f32>);

#[derive(Debug, Clone)]
struct HostStepFastPath {
    device: Device,
    model: WorkspaceModel,
    rim_pool: DynamicRimPool,
    policy: ActiveInferencePolicy,
    stasis_gate: Option<crate::jepa_geom::StasisGateModule>,
    rim_slot_gate_mat: Tensor<2>,
    slots: Tensor<2>,
    rim_states: Tensor<2>,
}

/// In-memory snapshot of mutable cognitive state used to roll back [`CognitiveEngine`] cleanly
/// between evaluation suites or benchmark stories so eval probes never contaminate memory (`M38`).
pub struct EngineEvalSnapshot {
    memory: AssociativeMemory,
    vram_index: VramMemoryIndex,
    epoch: u64,
    idle_streak: u64,
    affect: neuroaxis_core::AffectModule,
    frame_learner: SyntacticFrameLearner,
    last_step_clock_secs: f64,
    acoustic_detail_bank: AcousticDetailBank,
    language_learner: LanguageSelfLearner,
    s2_demos: S2DemonstrationBuffer,
    online_micro_adapt_updates: u64,
    s1_nmi_handled: u64,
    text_detail_bank: TextDetailBank,
    text_focus_activations: u64,
    pending_clarification: Option<PendingClarification>,
    last_qa_result: Option<crate::qa::MemoryQaResult>,
    last_relational_derivations: Vec<neuroaxis_core::RelationalDerivation>,
    grammar_rules: GrammarRuleStore,
    deep_sleep_cycles: u64,
    distilled_rules_count: usize,
    self_model: neuroaxis_core::SelfModel,
    sleep_cycles: u64,
    preferred_lang: LanguageTag,
    manual_clock_secs: Option<f64>,
    last_user_unix_secs: u64,
    last_novel_unix_secs: u64,
    last_sleep_unix_secs: u64,
    subjective_time_density: f32,
    last_think_steps: usize,
    last_retention_report: Option<SleepRetentionReport>,
    rim_activation_counts: [u64; NUM_SPECIALISTS],
    online_immersion_buffer: HashMap<LanguageTag, Vec<String>>,
    last_thought_episode: Option<u64>,
    last_thought_trajectory: Option<crate::discourse_planner::ThoughtTrajectorySummary>,
    concept_runtime: crate::concept_runtime::ConceptRuntimeState,
    visual_reasoner: crate::visual_mind::LiveVisualConceptReasoner,
    physics_world: crate::visual_mind::LivePhysicsWorldState,
    recent_active_abstractions: Vec<(ConceptId, u64)>,
    last_jepa1_reflex: Option<crate::concept_runtime::ReflexAttemptResult>,
    last_jepa1_fallback: Option<(ConceptId, Result<neuroaxis_core::ConceptValue, String>)>,
    discourse_memory: DiscourseMemory,
    pending_hazard_contact: f32,
    pending_goal_progress: f32,
    pending_empowerment: f32,
}

impl Clone for EngineEvalSnapshot {
    fn clone(&self) -> Self {
        let memory = self.memory.clone();
        let vram_index = self.vram_index.clone_for_memory(&memory);
        Self {
            memory,
            vram_index,
            epoch: self.epoch,
            idle_streak: self.idle_streak,
            affect: self.affect.clone(),
            frame_learner: self.frame_learner.clone(),
            last_step_clock_secs: self.last_step_clock_secs,
            acoustic_detail_bank: self.acoustic_detail_bank.clone(),
            language_learner: self.language_learner.clone(),
            s2_demos: self.s2_demos.clone(),
            online_micro_adapt_updates: self.online_micro_adapt_updates,
            s1_nmi_handled: self.s1_nmi_handled,
            text_detail_bank: self.text_detail_bank.clone(),
            text_focus_activations: self.text_focus_activations,
            pending_clarification: self.pending_clarification.clone(),
            last_qa_result: self.last_qa_result.clone(),
            last_relational_derivations: self.last_relational_derivations.clone(),
            grammar_rules: self.grammar_rules.clone(),
            deep_sleep_cycles: self.deep_sleep_cycles,
            distilled_rules_count: self.distilled_rules_count,
            self_model: self.self_model.clone(),
            sleep_cycles: self.sleep_cycles,
            preferred_lang: self.preferred_lang.clone(),
            manual_clock_secs: self.manual_clock_secs,
            last_user_unix_secs: self.last_user_unix_secs,
            last_novel_unix_secs: self.last_novel_unix_secs,
            last_sleep_unix_secs: self.last_sleep_unix_secs,
            subjective_time_density: self.subjective_time_density,
            last_think_steps: self.last_think_steps,
            last_retention_report: self.last_retention_report.clone(),
            rim_activation_counts: self.rim_activation_counts,
            online_immersion_buffer: self.online_immersion_buffer.clone(),
            last_thought_episode: self.last_thought_episode,
            last_thought_trajectory: self.last_thought_trajectory,
            concept_runtime: self.concept_runtime.clone(),
            visual_reasoner: self.visual_reasoner.clone(),
            physics_world: self.physics_world.clone(),
            recent_active_abstractions: self.recent_active_abstractions.clone(),
            last_jepa1_reflex: self.last_jepa1_reflex.clone(),
            last_jepa1_fallback: self.last_jepa1_fallback.clone(),
            discourse_memory: self.discourse_memory.clone(),
            pending_hazard_contact: self.pending_hazard_contact,
            pending_goal_progress: self.pending_goal_progress,
            pending_empowerment: self.pending_empowerment,
        }
    }
}

/// Output of an adaptive multi-hop internal JEPA reasoning rollout (`StepJEPA` / `Metro-WM`).
#[derive(Debug, Clone, PartialEq)]
pub struct LatentReasoningTrace {
    pub seed: ConceptId,
    pub visited_concepts: Vec<ConceptId>,
    pub reasoning_chain: Vec<(ConceptId, SemanticRelationKind, ConceptId)>,
    pub hop_cosines: Vec<f32>,
    pub halted_early: bool,
}

/// What one pass of silent thinking changed (`M114`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThoughtLearningReport {
    /// New hypotheses, including the graduated ones.
    pub staged: usize,
    /// Hypotheses their premises entail, confirmed on the spot.
    pub graduated: usize,
    /// Dead ends: concepts nothing is known about.
    pub gaps: Vec<(ConceptId, String)>,
    /// Previously open gaps that are now answered or forgotten.
    pub closed_gaps: Vec<ConceptId>,
}

/// Summary of a bounded, quarantined `M114` mental rehearsal pass (`P1-B`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RehearsalReport {
    pub rollouts_run: usize,
    pub skills_rehearsed: usize,
    /// Always `0`: mental rehearsal must never mutate episodic memory, concepts, or semantic edges.
    pub memory_mutations: usize,
}

/// Continuous epoch-driven cognitive engine pairing a `burn` Global Workspace
/// with competitive RIM specialists (base + sleep-spawned dynamic pool) and a live Hebbian
/// + Modern Hopfield memory in VRAM.
pub struct CognitiveEngine {
    model: WorkspaceModel,
    rim_pool: DynamicRimPool,
    rim_states: Tensor<2>,
    rim_activation_counts: [u64; NUM_SPECIALISTS],
    rim_write_scale: f32,
    rim_slot_gate_mat: Tensor<2>,
    policy: ActiveInferencePolicy,
    speech_decoder: Option<HostSpeechDecoderCache>,
    output_router: Option<HostOutputRouterCache>,
    perceptual_adapters: PerceptualAdapterBank,
    fusion_hygiene: Option<HostFusionHygieneCache>,
    plasticity: SleepPlasticityEngine,
    retention_gate: SleepRetentionGate,
    last_retention_report: Option<SleepRetentionReport>,
    frame_learner: SyntacticFrameLearner,
    memory: AssociativeMemory,
    vram_index: VramMemoryIndex,
    sleep_config: SleepConfig,
    idle_streak: u64,
    sleep_cycles: u64,
    cached_workspace_summary: Vec<f32>,
    cached_prev_pred: Vec<f32>,
    cached_prev_pred_branches: Vec<Vec<f32>>,
    cached_context_state: Vec<f32>,
    cached_prev_sensory: Vec<f32>,
    cached_slots_flat: Vec<f32>,
    last_slot_energies: Vec<f32>,
    config: WorkspaceConfig,
    slots: Tensor<2>,
    working_activations: HashMap<ConceptId, f32>,
    uncertain_encounters: HashMap<ConceptId, u32>,
    /// Epoch of the newest episode already thought about, so idling does not repeat the work.
    last_thought_episode: Option<u64>,
    last_question_epoch: HashMap<ConceptId, u64>,
    discourse_memory: DiscourseMemory,
    dialogue_m97_enabled: bool,
    wernicke: Option<crate::wernicke::WernickeHead>,
    discourse_director: Option<std::sync::Arc<crate::discourse_director::DiscourseDirector>>,
    mental_sketchpad: crate::multimodal_monitor::MentalSketchpad,
    think_more_sketch_renderer: Option<
        std::sync::Arc<std::sync::Mutex<crate::discourse_director::ThinkMoreSketchRenderer>>,
    >,
    last_thought_trajectory: Option<crate::discourse_planner::ThoughtTrajectorySummary>,
    construction_bank: EpisodicConstructionBank,
    conversational_consolidation_config: ConversationalConsolidationConfig,
    style_recast_state: crate::style_consolidation::StyleRecastState,
    preferred_lang: LanguageTag,
    corpus_study_mode: bool,
    last_stimulus_source: Option<RelationSource>,
    pending_action_cond: Option<[f32; ACTION_COND_DIM]>,
    time_pipeline: TimeInputPipeline,
    working_decay_tau_secs: f32,
    nominal_tick_secs: f32,
    episodic_recency_tau_secs: f32,
    real_time_subsecond_dt: bool,
    manual_clock_secs: Option<f64>,
    last_step_clock_secs: f64,
    last_step_instant: Option<std::time::Instant>,
    pending_restart_gap_secs: Option<f32>,
    last_restart_gap_secs: f32,
    last_user_unix_secs: u64,
    last_novel_unix_secs: u64,
    last_sleep_unix_secs: u64,
    subjective_time_density: f32,
    last_time_frame: Option<SensoryFrame>,
    affect: neuroaxis_core::AffectModule,
    pending_hazard_contact: f32,
    pending_goal_progress: f32,
    pending_empowerment: f32,
    resource_pressure_ema: f32,
    /// M81 (`D-065`, `R-186`, `R-187`, `R-215`): opt-in (default OFF) one-way affect -> meta-param broadcast.
    affect_meta_params_enabled: bool,
    affect_meta: affect_meta::AffectMetaModulator,
    acoustic_detail_bank: AcousticDetailBank,
    language_learner: LanguageSelfLearner,
    s2_demos: S2DemonstrationBuffer,
    online_micro_adapt_enabled: bool,
    online_micro_adapt_updates: u64,
    last_micro_adapt_epoch: HashMap<ModalityId, u64>,
    pending_micro_adapt_pairs: HashMap<ModalityId, Vec<MicroAdaptSample>>,
    s1_nmi_handled: u64,
    contextual_text: Option<ContextualTextEncoder>,
    sense_head: Option<SenseHead>,
    /// `JEPA-2` dispersion of the previous tick; high values make Plane 2 re-inspect text (`M118`).
    last_epistemic_dispersion: f32,
    stasis_gate: Option<crate::jepa_geom::StasisGateModule>,
    plausibility_scorer: Option<PlausibilityScorer>,
    text_detail_bank: TextDetailBank,
    text_focus_activations: u64,
    pending_clarification: Option<PendingClarification>,
    last_qa_result: Option<crate::qa::MemoryQaResult>,
    last_relational_derivations: Vec<neuroaxis_core::RelationalDerivation>,
    grammar_rules: GrammarRuleStore,
    deep_sleep_cycles: u64,
    distilled_rules_count: usize,
    execution_mode: neuroaxis_core::ExecutionMode,
    deliberative_max_think_steps: usize,
    deliberative_dispersion_threshold: f32,
    last_think_steps: usize,
    rim_write_residual_scale: f32,
    host_fast_path: Option<HostStepFastPath>,
    online_immersion_buffer: HashMap<LanguageTag, Vec<String>>,
    self_model: neuroaxis_core::SelfModel,
    concept_runtime: crate::concept_runtime::ConceptRuntimeState,
    visual_reasoner: crate::visual_mind::LiveVisualConceptReasoner,
    physics_world: crate::visual_mind::LivePhysicsWorldState,
    /// Recently executed/simulated invented abstraction `ConceptId`s for Wake->Sleep naming (`M137`).
    recent_active_abstractions: Vec<(ConceptId, u64)>,
    /// Outcome of the latest live auto-dispatched `JEPA-1` reflex attempt on embodied ticks (`M137`).
    last_jepa1_reflex: Option<crate::concept_runtime::ReflexAttemptResult>,
    /// Outcome of executing a `ConceptProgram` fallback branch after live NMI de-automatization (`M140-4`).
    last_jepa1_fallback: Option<(ConceptId, Result<neuroaxis_core::ConceptValue, String>)>,
    epoch: u64,
    device: Device,
}

/// Parses natural live-chat bilingual teaching utterances (`M106b`) without requiring `/lang`:
/// - `"In French, 'chat' means cat."` -> `("fr", "chat", "cat")`
/// - `"Em francês, 'chat' significa gato."` -> `("fr", "chat", "gato")`
fn parse_bilingual_translation_teach(text: &str) -> Option<(String, String, String)> {
    let trimmed = text.trim().trim_end_matches(['.', '!', ';']);
    let low = trimmed.to_lowercase();
    let (after_prep, verb_markers): (&str, &[&str]) = if let Some(rest) = low.strip_prefix("in ") {
        (rest, &[" means ", " translates to ", " = "])
    } else {
        let rest = low.strip_prefix("em ")?;
        (rest, &[" significa ", " traduz para ", " = "])
    };
    let (lang_part, body) = if let Some(comma) = after_prep.find(',') {
        (&after_prep[..comma], after_prep[comma + 1..].trim())
    } else {
        let sp = after_prep.find(char::is_whitespace)?;
        (&after_prep[..sp], after_prep[sp + 1..].trim())
    };
    let lang_code = match lang_part.trim() {
        "fr" | "french" | "francês" | "frances" => "fr",
        "it" | "italian" | "italiano" => "it",
        "ja" | "japanese" | "japonês" | "japones" => "ja",
        "es" | "spanish" | "espanhol" => "es",
        "de" | "german" | "alemão" | "alemao" => "de",
        "nl" | "dutch" | "holandês" | "holandes" => "nl",
        "ru" | "russian" | "russo" => "ru",
        "zh" | "chinese" | "chinês" | "chines" => "zh",
        "ko" | "korean" | "coreano" => "ko",
        "ar" | "arabic" | "árabe" | "arabe" => "ar",
        "pt" | "portuguese" | "português" | "portugues" => "pt",
        "en" | "english" | "inglês" | "ingles" => "en",
        _ => return None,
    };
    let strip_q = |s: &str| -> String {
        s.trim()
            .trim_matches(|c: char| matches!(c, '\'' | '"' | '“' | '”' | '‘' | '’' | '`'))
            .trim()
            .to_string()
    };
    for vm in verb_markers {
        if let Some(pos) = body.find(vm) {
            let foreign = strip_q(&body[..pos]);
            let anchor = strip_q(&body[pos + vm.len()..]);
            if !foreign.is_empty()
                && !anchor.is_empty()
                && !foreign.contains('?')
                && !anchor.contains('?')
            {
                return Some((lang_code.to_string(), foreign, anchor));
            }
        }
    }
    None
}

impl CognitiveEngine {
    /// Feeds a normalized compute-interoception pressure sample in `[0.0, 1.0]` (`M68`).
    pub fn set_resource_pressure(&mut self, pressure: f32) {
        let clamped = if pressure.is_finite() {
            pressure.clamp(0.0, 1.0)
        } else {
            0.0
        };
        const ALPHA: f32 = 0.25;
        self.resource_pressure_ema =
            (self.resource_pressure_ema + ALPHA * (clamped - self.resource_pressure_ema))
                .clamp(0.0, 1.0);
    }

    /// Returns the smoothed compute-interoception resource pressure in `[0.0, 1.0]` (`M68`).
    pub fn resource_pressure(&self) -> f32 {
        self.resource_pressure_ema
    }

    /// Toggles opt-in one-way affect -> meta-parameter modulation (`M81`, `D-065`; default `false`).
    /// Policies, specialists, planners, and `AffectModule` itself can never read `MetaParams`.
    pub fn set_affect_meta_params_enabled(&mut self, enabled: bool) {
        self.affect_meta_params_enabled = enabled;
    }

    /// Returns whether opt-in `M81` affect meta-parameter modulation is enabled (default `false`).
    pub fn affect_meta_params_enabled(&self) -> bool {
        self.affect_meta_params_enabled
    }

    /// Creates a new cognitive engine on `device` (converted to inference mode without autodiff
    /// so continuous loops of thousands of epochs consume constant memory).
    pub fn new(
        model: WorkspaceModel,
        mut memory: AssociativeMemory,
        config: WorkspaceConfig,
        device: Device,
    ) -> Self {
        let infer_device = device.without_autodiff();
        let valid_model = model.valid().to_device(&infer_device);
        let rim_bank = RimSpecialistBank::new(&RimConfig::for_dim(config.dim), &infer_device);
        let rim_pool = DynamicRimPool::new(rim_bank, NeurogenesisConfig::default());
        let rim_states = Tensor::<2>::zeros([NUM_SPECIALISTS, config.dim], &infer_device);
        let grammar_rules = GrammarRuleStore::with_seeded_en_pt_defaults();
        memory.register_cross_lingual_suffix_bridges(grammar_rules.cross_lingual_suffix_bridges());
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(config.dim), &infer_device);
        let slots = Tensor::<2>::zeros([config.num_slots, config.dim], &infer_device);
        let max_eps = 2048usize.max(memory.episode_count());
        let vram_index = VramMemoryIndex::new_from_memory(&memory, max_eps, infer_device.clone());
        let num_slots = config.num_slots;
        let k_slots = num_slots.max(1);
        let rim_slot_gate_mat = Tensor::<2>::from_data(
            TensorData::new(rim_slot_gate_matrix(k_slots), [RIM_GATE_DIM, k_slots]),
            &infer_device,
        );
        let perceptual_adapters = PerceptualAdapterBank::new();
        let plasticity = SleepPlasticityEngine::new(config.dim, SleepPlasticityConfig::default());
        let retention_gate = SleepRetentionGate::new(SleepRetentionConfig::default());
        let initial_epoch = memory
            .episodes()
            .iter()
            .map(|e| e.origin_epoch)
            .max()
            .unwrap_or(0)
            .max(memory.last_observed_epoch());
        let now_unix = current_unix_secs();
        let prev_obs = memory.last_observed_unix_secs();
        let initial_gap = if prev_obs > 0 && now_unix > prev_obs {
            Some((now_unix - prev_obs) as f32)
        } else {
            None
        };

        Self {
            model: valid_model,
            rim_pool,
            rim_states,
            rim_activation_counts: [0; NUM_SPECIALISTS],
            rim_write_scale: 1.0,
            rim_slot_gate_mat,
            policy,
            speech_decoder: None,
            output_router: None,
            perceptual_adapters,
            fusion_hygiene: None,
            plasticity,
            retention_gate,
            last_retention_report: None,
            frame_learner: SyntacticFrameLearner::new(),
            memory,
            vram_index,
            sleep_config: SleepConfig::default(),
            idle_streak: 0,
            sleep_cycles: 0,
            cached_workspace_summary: vec![0.0; config.dim],
            cached_prev_pred: vec![0.0; config.dim],
            cached_prev_pred_branches: Vec::new(),
            cached_context_state: vec![0.0; config.dim],
            cached_prev_sensory: vec![0.0; config.dim],
            cached_slots_flat: vec![0.0; num_slots.max(1) * config.dim],
            last_slot_energies: vec![0.0; num_slots],
            config,
            slots,
            working_activations: HashMap::new(),
            uncertain_encounters: HashMap::new(),
            last_thought_episode: None,
            last_question_epoch: HashMap::new(),
            discourse_memory: DiscourseMemory::default(),
            dialogue_m97_enabled: true,
            wernicke: None,
            discourse_director: None,
            mental_sketchpad: crate::multimodal_monitor::MentalSketchpad::default(),
            think_more_sketch_renderer: None,
            last_thought_trajectory: None,
            construction_bank: {
                let mut bank = EpisodicConstructionBank::default_multilingual();
                bank.load_default_eval_exclusions();
                bank
            },
            conversational_consolidation_config: ConversationalConsolidationConfig::default(),
            style_recast_state: crate::style_consolidation::StyleRecastState::default(),
            preferred_lang: LanguageTag::en(),
            corpus_study_mode: false,
            last_stimulus_source: None,
            pending_action_cond: None,
            time_pipeline: TimeInputPipeline::new(),
            working_decay_tau_secs: 3.043_86,
            nominal_tick_secs: 1.0,
            episodic_recency_tau_secs: 3600.0,
            real_time_subsecond_dt: false,
            manual_clock_secs: None,
            last_step_clock_secs: now_unix as f64,
            last_step_instant: None,
            pending_restart_gap_secs: initial_gap,
            last_restart_gap_secs: initial_gap.unwrap_or(0.0),
            last_user_unix_secs: now_unix,
            last_novel_unix_secs: now_unix,
            last_sleep_unix_secs: now_unix,
            subjective_time_density: 0.0,
            last_time_frame: None,
            affect: neuroaxis_core::AffectModule::default(),
            self_model: neuroaxis_core::SelfModel::default(),
            concept_runtime: crate::concept_runtime::ConceptRuntimeState::default(),
            pending_hazard_contact: 0.0,
            pending_goal_progress: 0.0,
            pending_empowerment: 0.5,
            resource_pressure_ema: 0.0,
            affect_meta_params_enabled: false,
            affect_meta: affect_meta::AffectMetaModulator::default(),
            acoustic_detail_bank: AcousticDetailBank::new(DEFAULT_ACOUSTIC_DETAIL_CAPACITY),
            language_learner: LanguageSelfLearner::default(),
            s2_demos: S2DemonstrationBuffer::new(256),
            online_micro_adapt_enabled: true,
            online_micro_adapt_updates: 0,
            last_micro_adapt_epoch: HashMap::new(),
            pending_micro_adapt_pairs: HashMap::new(),
            s1_nmi_handled: 0,
            contextual_text: None,
            sense_head: None,
            last_epistemic_dispersion: 0.0,
            stasis_gate: None,
            plausibility_scorer: None,
            text_detail_bank: TextDetailBank::new(DEFAULT_TEXT_DETAIL_CAPACITY),
            text_focus_activations: 0,
            pending_clarification: None,
            last_qa_result: None,
            last_relational_derivations: Vec::new(),
            grammar_rules,
            deep_sleep_cycles: 0,
            distilled_rules_count: 0,
            execution_mode: neuroaxis_core::ExecutionMode::EmbodiedRealtime,
            deliberative_max_think_steps: 4,
            deliberative_dispersion_threshold: 0.18,
            last_think_steps: 1,
            rim_write_residual_scale: 0.0,
            host_fast_path: None,
            online_immersion_buffer: HashMap::new(),
            visual_reasoner: crate::visual_mind::LiveVisualConceptReasoner::default(),
            physics_world: crate::visual_mind::LivePhysicsWorldState::default(),
            recent_active_abstractions: Vec::new(),
            last_jepa1_reflex: None,
            last_jepa1_fallback: None,
            epoch: initial_epoch,
            device: infer_device,
        }
    }

    fn build_host_fast_path(&self) -> HostStepFastPath {
        let cpu = Device::flex().without_autodiff();
        let k_slots = self.config.num_slots.max(1);
        let rim_slot_gate_mat = Tensor::<2>::from_data(
            TensorData::new(rim_slot_gate_matrix(k_slots), [RIM_GATE_DIM, k_slots]),
            &cpu,
        );
        HostStepFastPath {
            model: self.model.clone().valid().to_device(&cpu),
            rim_pool: self.rim_pool.clone_for_inference_device(&cpu),
            policy: self.policy.clone().valid().to_device(&cpu),
            stasis_gate: self
                .stasis_gate
                .as_ref()
                .map(|sg| sg.clone().valid().to_device(&cpu)),
            rim_slot_gate_mat,
            slots: self.slots.clone().to_device(&cpu),
            rim_states: self.rim_states.clone().to_device(&cpu),
            device: cpu,
        }
    }

    fn sync_host_state_back_to_device(&mut self) {
        if let Some(ref hfp) = self.host_fast_path {
            self.slots = hfp.slots.clone().to_device(&self.device);
            self.rim_states = hfp.rim_states.clone().to_device(&self.device);
        }
    }

    fn refresh_host_fast_path_if_enabled(&mut self) {
        if self.host_fast_path.is_some() {
            self.host_fast_path = Some(self.build_host_fast_path());
        }
    }

    /// Returns the most recent homeostatic [`AffectSnapshot`](neuroaxis_core::AffectSnapshot) (`M32`).
    pub fn affect_snapshot(&self) -> neuroaxis_core::AffectSnapshot {
        self.affect.last_snapshot()
    }

    /// Returns the read-only Markovian [`AffectState`](neuroaxis_core::AffectState) (`M32`).
    pub fn affect_state(&self) -> &neuroaxis_core::AffectState {
        self.affect.state()
    }

    /// Reports objective external body/environment affect cues for the next cognitive epoch
    /// (consumed once inside [`CognitiveEngine::step`]; `AffectModule` itself remains causally isolated).
    pub fn report_affect_external(
        &mut self,
        hazard_contact: f32,
        goal_progress: f32,
        empowerment_proxy: f32,
    ) {
        if hazard_contact.is_finite() {
            self.pending_hazard_contact =
                self.pending_hazard_contact.max(hazard_contact.clamp(0.0, 1.0));
        }
        if goal_progress.is_finite() {
            self.pending_goal_progress = goal_progress.clamp(-1.0, 1.0);
        }
        if empowerment_proxy.is_finite() {
            self.pending_empowerment = empowerment_proxy.clamp(0.0, 1.0);
        }
    }

    /// Returns the detached Plane-3 [`AcousticDetailBank`] (`M31`/`M40`).
    pub fn acoustic_detail_bank(&self) -> &AcousticDetailBank {
        &self.acoustic_detail_bank
    }

    /// Synchronizes any dirty memory rows into the GPU VRAM index.
    pub fn sync_vram_modified_rows(&mut self) {
        self.vram_index.sync_modified_rows(&mut self.memory);
    }

    /// Mutable reference to the detached Plane-3 [`AcousticDetailBank`].
    pub fn acoustic_detail_bank_mut(&mut self) -> &mut AcousticDetailBank {
        &mut self.acoustic_detail_bank
    }

    /// Records a Plane-3 [`AcousticDetailEntry`] into the engine's detached acoustic detail bank.
    pub fn record_acoustic_detail(&mut self, entry: AcousticDetailEntry) -> bool {
        self.acoustic_detail_bank.insert(entry)
    }

    /// Returns the live language-agnostic [`LanguageSelfLearner`] (`M34`/`M40`).
    pub fn language_learner(&self) -> &LanguageSelfLearner {
        &self.language_learner
    }

    /// Mutable reference to the live [`LanguageSelfLearner`].
    pub fn language_learner_mut(&mut self) -> &mut LanguageSelfLearner {
        &mut self.language_learner
    }

    /// Returns buffered System-2 demonstrations awaiting sleep-time S2→S1 compilation.
    pub fn s2_demos(&self) -> &S2DemonstrationBuffer {
        &self.s2_demos
    }

    /// Records a real System-2 observation/action demonstration for offline S2→S1 distillation.
    pub fn record_s2_demonstration(
        &mut self,
        obs: S1Observation,
        primitive_idx: usize,
        axes: [f32; 3],
    ) {
        self.s2_demos.push(S2Demonstration {
            obs,
            primitive_idx: primitive_idx.min(4),
            axes,
        });
    }

    /// Handles a live Non-Maskable Interrupt ([`NmiSignal`]) emitted by System 1 (`M33`/`M40`),
    /// routing safety/pain urgency into `AffectModule` and recording a corrective S2 demonstration.
    pub fn handle_s1_nmi(&mut self, nmi: &NmiSignal) {
        self.s1_nmi_handled = self.s1_nmi_handled.saturating_add(1);
        match nmi.reason {
            NmiReason::PainSpike | NmiReason::SafetyOverrideSustained => {
                self.report_affect_external(0.55, -0.25, 0.35);
            }
            NmiReason::OverloadPain => {
                self.report_affect_external(0.0, 0.0, 0.40);
            }
            NmiReason::HighPolicyEntropy
            | NmiReason::PredictionSurpriseSpike
            | NmiReason::CaptureErrorGuard
            | NmiReason::Jepa1ForwardErrorSpike => {
                self.report_affect_external(0.10, 0.0, 0.45);
            }
        }
        // Record a corrective conservative S2 demonstration (Hold/Rest) so sleep refines S1.
        let mut obs = S1Observation {
            affect_pain: nmi.severity.clamp(0.0, 1.0),
            timestamp_ms: nmi.tick,
            ..S1Observation::default()
        };
        obs.sensor_channels[0] = nmi.severity.clamp(0.0, 1.0);
        self.record_s2_demonstration(obs, 4, [0.0, 0.0, 0.0]);
    }

    /// Compiles a read-only System-1 skill from buffered S2 demonstrations if mastery passes (`M40`).
    pub fn compile_s1_skill_if_ready(
        &self,
        skill_id: SkillId,
        min_demos: usize,
        min_agreement: f32,
    ) -> Result<Option<CompiledS1Skill>, WorkspaceError> {
        if self.s2_demos.len() < min_demos.max(8) {
            return Ok(None);
        }
        let (skill_opt, _rep) = S2ToS1Compiler::compile_skill(
            skill_id,
            self.s2_demos.as_slice(),
            min_agreement,
            32,
            0.03,
            self.epoch,
        )?;
        Ok(skill_opt)
    }

    /// Enables or disables bounded wake-time online perceptual adapter micro-adaptation (`M40`).
    pub fn set_online_micro_adapt(&mut self, enabled: bool) {
        self.online_micro_adapt_enabled = enabled;
    }

    /// Total committed wake-time online perceptual adapter micro-adaptation passes (`M40`).
    pub fn online_micro_adapt_updates(&self) -> u64 {
        self.online_micro_adapt_updates
    }

    /// Total live System-1 Non-Maskable Interrupts handled by System 2 (`M40`).
    pub fn s1_nmi_handled_count(&self) -> u64 {
        self.s1_nmi_handled
    }

    /// Attaches a live Plane-1 [`ContextualTextEncoder`] (`M41`) onto this engine.
    pub fn with_contextual_text_encoder(mut self, encoder: ContextualTextEncoder) -> Self {
        let valid_enc = encoder.valid().to_device(&self.device);
        self.contextual_text = Some(valid_enc);
        self
    }

    /// Installs or replaces the live Plane-1 [`ContextualTextEncoder`] in place (`M41`).
    pub fn set_contextual_text_encoder(&mut self, encoder: Option<ContextualTextEncoder>) {
        self.contextual_text = encoder.map(|e| e.valid().to_device(&self.device));
    }

    pub fn has_contextual_text_encoder(&self) -> bool {
        self.contextual_text.is_some()
    }

    pub fn contextual_text_encoder(&self) -> Option<&ContextualTextEncoder> {
        self.contextual_text.as_ref()
    }

    /// Attaches the `64d` late-interaction [`SenseHead`] (`M118`), used with the contextual encoder.
    pub fn with_sense_head(mut self, head: SenseHead) -> Self {
        self.sense_head = Some(head.valid().to_device(&self.device));
        self
    }

    /// Whether the [`neuroaxis_core::SelfModel`] gate would re-check a read, given the previous
    /// tick's `JEPA-2` dispersion (triggers at `disp >= 0.60`).
    fn text_read_is_uncertain(&self) -> bool {
        let gate = self.self_model.evaluate_decision_gate(
            1.0,
            self.last_epistemic_dispersion,
            0.0,
            None,
        );
        gate.action != neuroaxis_core::KnowDoAbstain::Answer
    }

    /// Attaches an additive causal-geometric [`StasisGateModule`] (`M59`, `stasis_gate_512d.bpk`).
    pub fn with_stasis_gate(mut self, gate: crate::jepa_geom::StasisGateModule) -> Self {
        self.stasis_gate = Some(gate.valid().to_device(&self.device));
        self.refresh_host_fast_path_if_enabled();
        self
    }

    pub fn has_stasis_gate(&self) -> bool {
        self.stasis_gate.is_some()
    }

    /// Attaches a trained commonsense [`PlausibilityScorer`] (`M53a`, `plausibility_512d.bpk`).
    pub fn with_plausibility_scorer(mut self, scorer: PlausibilityScorer) -> Self {
        self.plausibility_scorer = Some(scorer.valid().to_device(&self.device));
        self
    }

    pub fn has_plausibility_scorer(&self) -> bool {
        self.plausibility_scorer.is_some()
    }

    pub fn plausibility_scorer(&self) -> Option<&PlausibilityScorer> {
        self.plausibility_scorer.as_ref()
    }

    /// Scores how plausible `choice` is as a consequence of `premise` in `[-1.0, 1.0]`.
    pub fn score_plausibility(&self, premise: &str, choice: &str) -> Option<f32> {
        let scorer = self.plausibility_scorer.as_ref()?;
        let enc = self.contextual_text.as_ref()?;
        let combined = format!("{} {}", premise.trim(), choice.trim());
        let lang = &self.preferred_lang;
        let vecs = enc
            .encode_sentences_with_lookup(
                &[premise.to_string(), choice.to_string(), combined],
                |w| {
                    self.memory
                        .resolve_lexeme(lang, w)
                        .first()
                        .and_then(|&(c, _)| self.memory.concept_embedding(self.memory.canonical_id(c)))
                },
                &self.device,
            )
            .ok()?;
        if vecs.len() < 3 {
            return None;
        }
        scorer
            .score_pairs_batch(
                &vecs[0..1],
                &vecs[1..2],
                &vecs[2..3],
                &self.device,
            )
            .ok()
            .and_then(|v| v.into_iter().next())
    }

    /// Returns the detached Plane-3 verbatim [`TextDetailBank`] (`M41`).
    pub fn text_detail_bank(&self) -> &TextDetailBank {
        &self.text_detail_bank
    }

    /// Mutable access to Plane-3 [`TextDetailBank`].
    pub fn text_detail_bank_mut(&mut self) -> &mut TextDetailBank {
        &mut self.text_detail_bank
    }

    /// Total selective Plane-2 syntactic focus activations (`M41`).
    pub fn text_focus_activations(&self) -> u64 {
        self.text_focus_activations
    }

    /// Replaces the live declarative [`GrammarRuleStore`] (`M65b`).
    pub fn with_grammar_rules(mut self, grammar_rules: GrammarRuleStore) -> Self {
        self.memory
            .register_cross_lingual_suffix_bridges(grammar_rules.cross_lingual_suffix_bridges());
        self.grammar_rules = grammar_rules;
        self
    }

    /// Creates a blank-slate [`CognitiveEngine`] with zero hardcoded grammar rules (`GrammarRuleStore::new_empty`).
    pub fn new_blank_grammar(
        model: WorkspaceModel,
        memory: AssociativeMemory,
        config: WorkspaceConfig,
        device: Device,
    ) -> Self {
        Self::new(model, memory, config, device).with_grammar_rules(GrammarRuleStore::new_empty())
    }

    /// Returns the live System-2 declarative [`GrammarRuleStore`] (`M42`).
    pub fn grammar_rules(&self) -> &GrammarRuleStore {
        &self.grammar_rules
    }

    /// Mutable access to the live System-2 [`GrammarRuleStore`] (`M42`).
    pub fn grammar_rules_mut(&mut self) -> &mut GrammarRuleStore {
        &mut self.grammar_rules
    }

    /// Total extensive-sleep distillation cycles completed (`M42`).
    pub fn deep_sleep_cycles(&self) -> u64 {
        self.deep_sleep_cycles
    }

    /// Total rules materialized into Plane-1 encoders/decoders via extensive sleep (`M42`).
    pub fn distilled_rules_count(&self) -> usize {
        self.distilled_rules_count
    }

    /// Runs an extensive-sleep distillation cycle (`M42`) materializing entrenched System-2
    /// grammar rules and belief revisions into the attached Plane-1 [`ContextualTextEncoder`]
    /// and a neural [`SpeechDecoderModule`], guarded by `>= 50%` grounded replay, SDC, and
    /// automatic rollback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_extensive_sleep_distillation(
        &mut self,
        dec: crate::speech_decoder::SpeechDecoderModule,
        role_examples: &[RoleDistillExample],
        grounded_anchors: &[GroundedAnchorSample],
        speech_distill_samples: &[SpeechDistillSample],
        speech_base_replay: &[SpeechDistillSample],
        cfg: &DeepSleepConfig,
    ) -> Result<(crate::speech_decoder::SpeechDecoderModule, DeepSleepReport), WorkspaceError> {
        let Some(enc) = self.contextual_text.take() else {
            return Err(WorkspaceError::InvalidConfig(
                "run_extensive_sleep_distillation requires an attached ContextualTextEncoder"
                    .to_string(),
            ));
        };
        let (new_enc, new_dec, rep) = DeepSleepDistiller::run_deep_sleep_cycle(
            enc,
            dec,
            &mut self.grammar_rules,
            role_examples,
            grounded_anchors,
            speech_distill_samples,
            speech_base_replay,
            &mut self.memory,
            &mut self.text_detail_bank,
            cfg,
            self.epoch,
            &self.device,
        )?;
        self.contextual_text = Some(new_enc);
        if !rep.rolled_back {
            self.deep_sleep_cycles = self.deep_sleep_cycles.saturating_add(1);
            self.distilled_rules_count = self
                .distilled_rules_count
                .saturating_add(rep.ready_rules);
            self.vram_index.sync_modified_rows(&mut self.memory);
        }
        Ok((new_dec, rep))
    }

    /// Current pending multi-turn clarification target (set when `AskQuestion` fires, `M41`).
    pub fn pending_clarification(&self) -> Option<&PendingClarification> {
        self.pending_clarification.as_ref()
    }

    /// Active Inference tool/command action primitive (`M43`): computes Expected Free Energy
    /// against `SandboxedCommandExecutor` and current affect state (`pain`, `overload_pain`),
    /// safely invoking allowlisted commands while blocking unsafe or overload invocations.
    pub fn decide_and_invoke_tool(
        &mut self,
        req: &crate::reasoning::AgentCommandRequest,
        expected_info_gain: f32,
    ) -> (CognitiveAction, Option<crate::reasoning::AgentCommandResult>) {
        let aff = self.affect.last_snapshot();
        let exec = crate::reasoning::SandboxedCommandExecutor::default();
        crate::reasoning::ActiveInferenceToolSelector::decide_and_execute(
            &exec,
            req,
            expected_info_gain,
            aff.pain,
            aff.overload_pain,
        )
    }

    /// Autonomously resolves an `AskQuestion` / `EpistemicGap` subgoal using local dictionary/memory
    /// definitions and local corpus passages (`M43`), syncing any updated concept rows to VRAM.
    pub fn resolve_curiosity_gap_autonomously(
        &mut self,
        goal_stack: &mut crate::reasoning::S2GoalStack,
        target: ConceptId,
        surface: &str,
        local_corpus: &[&str],
    ) -> crate::reasoning::AutonomousGapResolution {
        let lang = self.preferred_lang.clone();
        let res = goal_stack.resolve_epistemic_gap_locally(
            &mut self.memory,
            target,
            surface,
            &lang,
            local_corpus,
            self.epoch,
        );
        if res.resolved {
            self.vram_index.sync_modified_rows(&mut self.memory);
            if self
                .pending_clarification
                .as_ref()
                .is_some_and(|p| p.concept_id == res.target)
            {
                self.pending_clarification = None;
            }
        }
        res
    }

    /// Hot-swaps an external encoder for `modality` without core retraining (`M31`/`M40`):
    /// fits a closed-form [`AlignedEncoderBridge`], runs [`semantic_drift_compensation`] on stored
    /// modality prototypes, installs the zero-residual bridge into [`PerceptualAdapterBank`],
    /// re-keys [`AcousticDetailBank`] when swapping audio, and syncs dirty rows to VRAM.
    pub fn hot_swap_encoder(
        &mut self,
        modality: ModalityId,
        anchors: &[AnchorPair],
        spectral_rank: Option<usize>,
    ) -> Result<(AlignedEncoderBridge, usize), WorkspaceError> {
        let bridge = AlignedEncoderBridge::fit_procrustes(
            modality.clone(),
            modality.clone(),
            anchors,
            true,
            spectral_rank,
        )?;
        let old_new_anchors: Vec<(Vec<f32>, Vec<f32>)> = anchors
            .iter()
            .filter_map(|a| {
                let projected = bridge.project(&a.source_vec).ok()?;
                Some((a.target_hub_vec.clone(), projected))
            })
            .collect();
        let sdc = semantic_drift_compensation(&mut self.memory, &modality, &old_new_anchors, 0.35)?;
        self.perceptual_adapters
            .install_aligned_bridge(&modality, &bridge, &self.device)?;
        if modality == ModalityId::audio() {
            let bridge_ref = &bridge;
            let dim = self.config.dim;
            let two_sigma_sq = 2.0f64 * 0.35 * 0.35;
            let deltas: Vec<Vec<f32>> = old_new_anchors
                .iter()
                .filter(|(o, n)| o.len() == dim && n.len() == dim)
                .map(|(o, n)| o.iter().zip(n.iter()).map(|(&a, &b)| b - a).collect())
                .collect();
            self.acoustic_detail_bank.rekey_all(|old_key| {
                if old_key.len() == bridge_ref.in_dim {
                    bridge_ref
                        .project(old_key)
                        .unwrap_or_else(|_| old_key.to_vec())
                } else if old_key.len() == dim && !deltas.is_empty() {
                    let mut shift = vec![0.0f64; dim];
                    let mut w_sum = 0.0f64;
                    for ((old_a, _), delta) in old_new_anchors.iter().zip(deltas.iter()) {
                        let dist_sq: f64 = old_key
                            .iter()
                            .zip(old_a.iter())
                            .map(|(&x, &y)| {
                                let d = f64::from(x - y);
                                d * d
                            })
                            .sum();
                        let w = (-dist_sq / two_sigma_sq).exp();
                        w_sum += w;
                        for (s, &dv) in shift.iter_mut().zip(delta.iter()) {
                            *s += w * f64::from(dv);
                        }
                    }
                    if w_sum > 1e-12 {
                        let moved: Vec<f32> = old_key
                            .iter()
                            .zip(shift.iter())
                            .map(|(&v, &s)| v + (s / w_sum) as f32)
                            .collect();
                        l2_normalize(&moved)
                    } else {
                        old_key.to_vec()
                    }
                } else {
                    old_key.to_vec()
                }
            });
        }
        self.vram_index.sync_modified_rows(&mut self.memory);
        Ok((bridge, sdc.prototypes_updated))
    }

    /// Enables or disables the optional zero-stall `B=1` host CPU fast-path (`Device::flex()`)
    /// for wake workspace/RIM/policy inference while keeping `VramMemoryIndex` GEMMs and
    /// sleep autodiff on `self.device`.
    pub fn with_host_fast_path(mut self, enabled: bool) -> Self {
        self.set_host_fast_path(enabled);
        self
    }

    /// Toggles the optional zero-stall `B=1` host CPU fast-path live, migrating `slots` and
    /// `rim_states` seamlessly with `< 1e-4` numerical continuity.
    pub fn set_host_fast_path(&mut self, enabled: bool) {
        if enabled {
            if self.host_fast_path.is_none() {
                self.host_fast_path = Some(self.build_host_fast_path());
            }
        } else if self.host_fast_path.is_some() {
            self.sync_host_state_back_to_device();
            self.host_fast_path = None;
        }
    }

    /// Returns `true` when `B=1` wake workspace/RIM/policy steps execute on the host CPU mirror.
    pub fn host_fast_path_enabled(&self) -> bool {
        self.host_fast_path.is_some()
    }

    /// Dry-run parity check comparing one `B=1` RIM + WorkspaceModel + ActiveInferencePolicy step on
    /// `self.device` vs the host CPU fast-path mirror, returning max absolute element-wise delta.
    pub fn measure_host_fast_path_max_diff(&self) -> Result<f32, WorkspaceError> {
        let dim = self.config.dim;
        let k_slots = self.config.num_slots.max(1);
        let slots_len = k_slots * dim;
        let total_rims = self.rim_pool.total_specialists();
        let sen_probe = neuroaxis_core::deterministic_unit_vec(101, dim);
        let mem_probe = neuroaxis_core::deterministic_unit_vec(202, dim);
        let ctx_probe = neuroaxis_core::deterministic_unit_vec(303, dim);
        let sp0 = neuroaxis_core::deterministic_unit_vec(401, dim);
        let sp1 = neuroaxis_core::deterministic_unit_vec(402, dim);
        let sp2 = neuroaxis_core::deterministic_unit_vec(403, dim);
        let sp3 = neuroaxis_core::deterministic_unit_vec(404, dim);
        let ent0 = neuroaxis_core::deterministic_unit_vec(501, dim);
        let ent1 = neuroaxis_core::deterministic_unit_vec(502, dim);
        let cues = RimCueFeatures {
            has_text: 1.0,
            has_visual: 1.0,
            is_multimodal: 1.0,
            is_idle: 0.0,
            unknown_ratio: 0.1,
            surprise_norm: 0.4,
            memory_activity: 0.65,
            context_persistence: 0.5,
        };
        let policy_cues = PolicyCueFeatures {
            is_idle: 0.0,
            has_text: 1.0,
            has_visual: 1.0,
            unknown_ratio: 0.1,
            surprise_norm: 0.4,
            top_active_strength: 0.8,
            top_recall_strength: 0.65,
            idle_streak_norm: 0.0,
        };
        let act_vec = [0.25f32; ACTION_COND_DIM];
        let dt_vec = encode_dt_features(2.0);

        let dev_slots = if let Some(ref hfp) = self.host_fast_path {
            hfp.slots.clone().to_device(&self.device)
        } else {
            self.slots.clone()
        };
        let dev_rim_states = if let Some(ref hfp) = self.host_fast_path {
            hfp.rim_states.clone().to_device(&self.device)
        } else {
            self.rim_states.clone()
        };

        let run_probe = |dev: &Device,
                         mdl: &WorkspaceModel,
                         rim: &DynamicRimPool,
                         pol: &ActiveInferencePolicy,
                         gate_mat: &Tensor<2>,
                         slots_t: &Tensor<2>,
                         rim_st: &Tensor<2>|
         -> Result<Vec<f32>, WorkspaceError> {
            let mut host = Vec::with_capacity(9 * dim);
            host.extend_from_slice(&sen_probe);
            host.extend_from_slice(&mem_probe);
            host.extend_from_slice(&ctx_probe);
            host.extend_from_slice(&sp0);
            host.extend_from_slice(&sp1);
            host.extend_from_slice(&sp2);
            host.extend_from_slice(&sp3);
            host.extend_from_slice(&ent0);
            host.extend_from_slice(&ent1);
            let packed = Tensor::<2>::from_data(TensorData::new(host, [9, dim]), dev);
            let s_t = packed.clone().slice([0..1, 0..dim]);
            let m_t = packed.clone().slice([1..2, 0..dim]);
            let c_t = packed.clone().slice([2..3, 0..dim]);
            let sp = [
                packed.clone().slice([3..4, 0..dim]),
                packed.clone().slice([4..5, 0..dim]),
                packed.clone().slice([5..6, 0..dim]),
                packed.clone().slice([6..7, 0..dim]),
            ];
            let ents_t = packed.slice([7..9, 0..dim]).unsqueeze_dim::<3>(0);

            let (_n_rim, _w_write, sparse_w) =
                rim.forward_step_single(rim_st.clone(), s_t, m_t.clone(), c_t, &sp, cues);
            let rim_scale = self.rim_write_scale.clamp(0.0, 2.0);
            let slot_bias = if rim_scale <= 1e-6 {
                None
            } else {
                Some(rim_routing_slot_bias_with_mat(&sparse_w, gate_mat, rim_scale))
            };
            let act_t = Some(Tensor::<2>::from_data(
                TensorData::new(act_vec.to_vec(), [1, ACTION_COND_DIM]),
                dev,
            ));
            let dt_t = Some(Tensor::<2>::from_data(
                TensorData::new(dt_vec.to_vec(), [1, DT_COND_DIM]),
                dev,
            ));
            let (next_slots, next_pred, next_ctx, disp_t) = mdl.forward_step_single_entities(
                slots_t.clone(),
                ents_t,
                None,
                m_t,
                act_t,
                dt_t,
                slot_bias,
            );
            let cue_t = Tensor::<2>::from_data(
                TensorData::new(policy_cues.to_vec().to_vec(), [1, POLICY_CUE_DIM]),
                dev,
            );
            let g_t = Tensor::<2>::from_data(
                TensorData::new(
                    policy_cues.expected_free_energy().to_vec(),
                    [1, NUM_POLICY_ACTIONS],
                ),
                dev,
            );
            let (probs_t, _val_t, fe_t) =
                pol.forward_step(next_slots.clone().mean_dim(0), next_ctx.clone(), cue_t, g_t);
            let combined = Tensor::cat(
                vec![
                    next_slots.reshape([slots_len]),
                    next_pred.reshape([dim]),
                    next_ctx.reshape([dim]),
                    sparse_w.reshape([total_rims]),
                    probs_t.reshape([NUM_POLICY_ACTIONS]),
                    fe_t.reshape([1]),
                    disp_t.reshape([1]),
                ],
                0,
            );
            combined
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
        };

        let dev_vals = run_probe(
            &self.device,
            &self.model,
            &self.rim_pool,
            &self.policy,
            &self.rim_slot_gate_mat,
            &dev_slots,
            &dev_rim_states,
        )?;
        let owned_cpu;
        let hfp = match self.host_fast_path {
            Some(ref existing) => existing,
            None => {
                owned_cpu = self.build_host_fast_path();
                &owned_cpu
            }
        };
        let cpu_vals = run_probe(
            &hfp.device,
            &hfp.model,
            &hfp.rim_pool,
            &hfp.policy,
            &hfp.rim_slot_gate_mat,
            &hfp.slots,
            &hfp.rim_states,
        )?;

        let max_diff = dev_vals
            .iter()
            .zip(cpu_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        Ok(max_diff)
    }

    /// Replaces the default base RIM specialist bank (converting weights to inference mode).
    pub fn with_rim_bank(mut self, rim_bank: RimSpecialistBank) -> Self {
        self.rim_pool
            .set_base(rim_bank.valid().to_device(&self.device));
        self.sync_rim_states_shape();
        self
    }

    /// Overrides the sleep neurogenesis and pruning configuration.
    pub fn with_neurogenesis_config(mut self, cfg: NeurogenesisConfig) -> Self {
        self.rim_pool.set_config(cfg);
        self
    }

    /// Ensures `rim_states` row count matches `self.rim_pool.total_specialists()`.
    pub fn sync_rim_states_shape(&mut self) {
        self.sync_host_state_back_to_device();
        let target_rows = self.rim_pool.total_specialists();
        let cur_rows = self.rim_states.dims()[0];
        let dim = self.config.dim;
        if cur_rows < target_rows {
            let extra = Tensor::<2>::zeros([target_rows - cur_rows, dim], &self.device);
            self.rim_states = Tensor::cat(vec![self.rim_states.clone(), extra], 0);
        } else if cur_rows > target_rows && target_rows > 0 {
            self.rim_states = self.rim_states.clone().slice([0..target_rows, 0..dim]);
        }
        self.refresh_host_fast_path_if_enabled();
    }

    /// Immutable access to the dynamic RIM pool (base 4 + spawned specialists).
    pub fn rim_pool(&self) -> &DynamicRimPool {
        &self.rim_pool
    }

    /// Mutable access to the dynamic RIM pool.
    pub fn rim_pool_mut(&mut self) -> &mut DynamicRimPool {
        &mut self.rim_pool
    }

    /// Count of currently active dynamically spawned RIM specialists.
    pub fn dynamic_specialist_count(&self) -> usize {
        self.rim_pool.dynamic_count()
    }

    /// Summaries of all active dynamically spawned RIM specialists.
    pub fn dynamic_specialist_summaries(&self) -> Vec<DynamicSpecialistSummary> {
        self.rim_pool.summaries()
    }

    /// Replaces the default Active Inference policy head (converting weights to inference mode).
    pub fn with_policy(mut self, policy: ActiveInferencePolicy) -> Self {
        self.policy = policy.valid().to_device(&self.device);
        self.refresh_host_fast_path_if_enabled();
        self
    }

    /// Immutable access to the Active Inference policy head.
    pub fn policy(&self) -> &ActiveInferencePolicy {
        &self.policy
    }

    /// Replaces the live Active Inference policy head cleanly (converted to inference mode).
    pub fn replace_policy(&mut self, policy: ActiveInferencePolicy) {
        self.sync_host_state_back_to_device();
        self.policy = policy.valid().to_device(&self.device);
        self.refresh_host_fast_path_if_enabled();
    }

    /// Attaches a zero-stall neural Speech Decoder ("Broca's Area") cache for output synthesis.
    pub fn with_speech_decoder(mut self, decoder: HostSpeechDecoderCache) -> Self {
        self.speech_decoder = Some(decoder);
        self
    }

    /// Installs or clears the optional neural Speech Decoder cache live.
    pub fn set_speech_decoder(&mut self, decoder: Option<HostSpeechDecoderCache>) {
        self.speech_decoder = decoder;
    }

    /// Returns `true` when a trained neural Speech Decoder is attached to this engine.
    pub fn has_speech_decoder(&self) -> bool {
        self.speech_decoder.is_some()
    }

    /// Attaches a zero-stall sparse [`HostOutputRouterCache`] for multi-decoder channel gating (`M22`).
    pub fn with_output_router(mut self, router: HostOutputRouterCache) -> Self {
        self.output_router = Some(router);
        self
    }

    /// Installs or clears the optional [`HostOutputRouterCache`] live.
    pub fn set_output_router(&mut self, router: Option<HostOutputRouterCache>) {
        self.output_router = router;
    }

    /// Returns `true` when a trained [`HostOutputRouterCache`] is attached to this engine.
    pub fn has_output_router(&self) -> bool {
        self.output_router.is_some()
    }

    /// Immutable access to the attached [`HostOutputRouterCache`], if present.
    pub fn output_router(&self) -> Option<&HostOutputRouterCache> {
        self.output_router.as_ref()
    }

    /// Immutable access to the recurrent Global Workspace + JEPA world model.
    pub fn model(&self) -> &WorkspaceModel {
        &self.model
    }

    /// Replaces the live Global Workspace + JEPA world model cleanly (converted to inference mode),
    /// dynamically resizing workspace slot buffers and RIM slot-gate matrices if `num_slots` changed
    /// (e.g. `Compact 8 slots <-> CoreV3 16 slots`, `M55`).
    pub fn replace_workspace_model(&mut self, model: WorkspaceModel) {
        self.sync_host_state_back_to_device();
        let new_slots = model.num_slots().max(1);
        let new_profile = model.profile();
        self.model = model.valid().to_device(&self.device);
        if new_slots != self.config.num_slots || new_profile != self.config.profile {
            self.config.num_slots = new_slots;
            self.config.profile = new_profile;
            self.slots = Tensor::<2>::zeros([new_slots, self.config.dim], &self.device);
            self.cached_slots_flat = vec![0.0f32; new_slots * self.config.dim];
            self.rim_slot_gate_mat = Tensor::<2>::from_data(
                TensorData::new(rim_slot_gate_matrix(new_slots), [RIM_GATE_DIM, new_slots]),
                &self.device,
            );
        }
        self.refresh_host_fast_path_if_enabled();
    }

    /// Sets the `JEPA-2` execution mode (`EmbodiedRealtime` `T=1` vs `Deliberative` adaptive `T=1..6`).
    pub fn set_execution_mode(&mut self, mode: neuroaxis_core::ExecutionMode) {
        self.execution_mode = mode;
    }

    /// Active `JEPA-2` execution mode.
    pub fn execution_mode(&self) -> neuroaxis_core::ExecutionMode {
        self.execution_mode
    }

    /// Number of recurrent thinking iterations executed on the most recent `JEPA-2` step.
    pub fn last_think_steps(&self) -> usize {
        self.last_think_steps
    }

    /// Sets the residual injection scale for dynamic RIM `workspace_write` (`D-003` ablation).
    pub fn set_rim_write_residual_scale(&mut self, scale: f32) {
        self.rim_write_residual_scale = scale.clamp(0.0, 1.0);
    }

    /// Current residual injection scale for dynamic RIM `workspace_write`.
    pub fn rim_write_residual_scale(&self) -> f32 {
        self.rim_write_residual_scale
    }

    /// Active Global Workspace dimension & slot configuration.
    pub fn workspace_config(&self) -> &WorkspaceConfig {
        &self.config
    }

    /// Overrides offline sleep neural plasticity hyperparameters.
    pub fn with_sleep_plasticity_config(mut self, cfg: SleepPlasticityConfig) -> Self {
        self.plasticity.set_config(cfg);
        self
    }

    /// Attaches explicit user feedback (`preferred` action and/or scalar `reward` in `[-1, 1]`)
    /// to the most recent policy decision for offline mixed-replay consolidation during sleep.
    pub fn record_policy_feedback(
        &mut self,
        preferred: Option<PolicyActionKind>,
        reward: f32,
    ) -> bool {
        self.plasticity.record_policy_feedback(preferred, reward)
    }

    /// Queues an explicit `[ACTION_COND_DIM]` action-conditioning vector for the next non-idle step.
    pub fn set_next_action_cond(&mut self, action_cond: Option<[f32; ACTION_COND_DIM]>) {
        self.pending_action_cond = action_cond;
    }

    /// Records the latest executed [`MotorCommand`] so the next non-idle workspace step predicts
    /// action-conditioned futures via `action_proj` and feeds `WorldEpisode::action_conds` in sleep.
    pub fn record_motor_command(&mut self, cmd: &MotorCommand) {
        self.pending_action_cond = Some(encode_motor_action_cond(cmd));
    }

    /// Returns any pending `[ACTION_COND_DIM]` vector queued for the next workspace step.
    pub fn pending_action_cond(&self) -> Option<[f32; ACTION_COND_DIM]> {
        self.pending_action_cond
    }

    /// Overrides the continuous working-activation decay time constant $\tau$ in seconds
    /// (`e^{-\Delta t / \tau}`; default `3.04386s` matching `0.72` decay at `dt = 1s`).
    pub fn with_working_decay_tau_secs(mut self, tau_secs: f32) -> Self {
        if tau_secs.is_finite() {
            self.working_decay_tau_secs = tau_secs.max(0.05);
        }
        self
    }

    /// Overrides nominal tick duration in seconds (baseline horizon for `dt_proj`).
    pub fn with_nominal_tick_secs(mut self, nominal_secs: f32) -> Self {
        if nominal_secs.is_finite() {
            self.nominal_tick_secs = nominal_secs.max(0.01);
        }
        self
    }

    /// Overrides the Hopfield episodic recency bias time constant $\tau$ in seconds.
    pub fn with_episodic_recency_tau_secs(mut self, tau_secs: f32) -> Self {
        if tau_secs.is_finite() {
            self.episodic_recency_tau_secs = tau_secs.max(1.0);
        }
        self
    }

    /// Enables or disables true sub-second wall-clock `dt` resolution on live un-clocked
    /// `step()` calls (`false` by default so tight synchronous test loops step at `nominal_tick_secs`,
    /// `true` inside live `CognitiveRuntime` loops).
    pub fn with_real_time_subsecond_dt(mut self, enabled: bool) -> Self {
        self.real_time_subsecond_dt = enabled;
        self
    }

    /// Toggles true sub-second wall-clock `dt` resolution live.
    pub fn set_real_time_subsecond_dt(&mut self, enabled: bool) {
        self.real_time_subsecond_dt = enabled;
    }

    /// Switches to deterministic clock mode at `unix_secs`. If invoked before `epoch == 0`,
    /// also compares against `memory.last_observed_unix_secs()` to detect a simulated restart gap.
    pub fn set_clock_unix_secs(&mut self, unix_secs: u64) {
        self.manual_clock_secs = Some(unix_secs as f64);
        self.last_step_instant = None;
        if self.epoch == 0 {
            let prev = self.memory.last_observed_unix_secs();
            if prev > 0 && unix_secs > prev {
                let gap = (unix_secs - prev) as f32;
                self.pending_restart_gap_secs = Some(gap);
                self.last_restart_gap_secs = gap;
                self.last_step_clock_secs = prev as f64;
                self.last_user_unix_secs = prev;
                self.last_novel_unix_secs = prev;
                self.last_sleep_unix_secs = prev;
            } else {
                self.pending_restart_gap_secs = None;
                self.last_restart_gap_secs = 0.0;
                self.last_step_clock_secs = unix_secs as f64;
                self.last_user_unix_secs = unix_secs;
                self.last_novel_unix_secs = unix_secs;
                self.last_sleep_unix_secs = unix_secs;
            }
        }
    }

    /// Advances the deterministic virtual clock forward by `dt_secs` seconds.
    pub fn advance_clock_secs(&mut self, dt_secs: f64) {
        let base = self.manual_clock_secs.unwrap_or(self.last_step_clock_secs);
        let delta = if dt_secs.is_finite() { dt_secs.max(0.0) } else { 0.0 };
        self.manual_clock_secs = Some(base + delta);
    }

    /// Active Unix timestamp (seconds) from either the injected test clock or wall clock.
    pub fn current_clock_unix_secs(&self) -> u64 {
        match self.manual_clock_secs {
            Some(ts) => ts.max(0.0).round() as u64,
            None => current_unix_secs(),
        }
    }

    /// Duration in seconds of the most recently detected offline restart pause (`0.0` if none).
    pub fn last_restart_gap_secs(&self) -> f32 {
        self.last_restart_gap_secs
    }

    /// Smoothed subjective cognitive time density `(surprise + dispersion + novelty) / dt`.
    pub fn subjective_time_density(&self) -> f32 {
        self.subjective_time_density
    }

    /// Most recent `ModalityId::time()` sensory frame generated by the perceptual clock.
    pub fn last_time_frame(&self) -> Option<&SensoryFrame> {
        self.last_time_frame.as_ref()
    }

    /// Returns a zero-stall CPU cache of `WorkspaceModel`'s trained asymmetric `progress_head` (`M25a`).
    pub fn progress_cache(&self) -> Result<crate::model::HostProgressHeadCache, WorkspaceError> {
        let model = self
            .host_fast_path
            .as_ref()
            .map(|h| &h.model)
            .unwrap_or(&self.model);
        model.host_progress_cache()
    }

    /// Forecasts latent state `[dim]` and K-branch epistemic dispersion at `horizon_secs` seconds
    /// ahead using Core v2's `dt_proj` horizon conditioning without mutating live workspace slots.
    pub fn predict_at_horizon_secs(
        &self,
        horizon_secs: f32,
    ) -> Result<(Vec<f32>, f32), WorkspaceError> {
        let safe_horizon = if horizon_secs.is_finite() {
            horizon_secs.max(self.nominal_tick_secs)
        } else {
            self.nominal_tick_secs
        };
        let dt_ratio = (safe_horizon / self.nominal_tick_secs.max(1e-3)).clamp(1.0, 1e6);
        let (pred_next_t, disp_t) = if let Some(ref hfp) = self.host_fast_path {
            let dt_cond_h = if dt_ratio > 1.05 {
                let feats = encode_dt_features(dt_ratio);
                Some(Tensor::<2>::from_data(
                    TensorData::new(feats.to_vec(), [1, DT_COND_DIM]),
                    &hfp.device,
                ))
            } else {
                None
            };
            let slots_3d = hfp.slots.clone().unsqueeze_dim::<3>(0);
            let (pn, _, _, _, d) = hfp.model.predict_branches_at_horizon(&slots_3d, dt_cond_h);
            (pn, d)
        } else {
            let dt_cond_t = if dt_ratio > 1.05 {
                let feats = encode_dt_features(dt_ratio);
                Some(Tensor::<2>::from_data(
                    TensorData::new(feats.to_vec(), [1, DT_COND_DIM]),
                    &self.device,
                ))
            } else {
                None
            };
            let slots_3d = self.slots.clone().unsqueeze_dim::<3>(0);
            let (pn, _, _, _, d) = self.model.predict_branches_at_horizon(&slots_3d, dt_cond_t);
            (pn, d)
        };
        let dim = self.config.dim;
        let packed = Tensor::cat(vec![pred_next_t.reshape([dim]), disp_t.reshape([1])], 0);
        let vals = packed
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let pred = vals
            .get(..dim)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| vec![0.0; dim]);
        let disp = vals
            .get(dim)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 2.0);
        Ok((pred, disp))
    }

    /// Returns sleep plasticity statistics and buffered sample counts.
    pub fn plasticity_stats(&self) -> NeuralPlasticityStats {
        self.plasticity.stats()
    }

    /// Total completed sleep neural consolidation updates across JEPA + Policy.
    pub fn neural_plasticity_updates(&self) -> u64 {
        let s = self.plasticity.stats();
        s.jepa_updates.saturating_add(s.policy_updates)
    }

    /// Immutable access to the per-modality perceptual adapter bank (`modality -> dim`).
    pub fn perceptual_adapters(&self) -> &PerceptualAdapterBank {
        &self.perceptual_adapters
    }

    /// Mutable access to the per-modality perceptual adapter bank.
    pub fn perceptual_adapters_mut(&mut self) -> &mut PerceptualAdapterBank {
        &mut self.perceptual_adapters
    }

    /// Total sleep consolidation updates completed across all perceptual adapters.
    pub fn perceptual_adapter_updates(&self) -> u64 {
        self.perceptual_adapters.total_updates()
    }

    /// Attaches an optional M119 [`HostFusionHygieneCache`] for `RMSNorm + α_k` boundary
    /// normalization and `z_shared`/`z_private` fusion.
    pub fn set_fusion_hygiene(&mut self, cache: Option<HostFusionHygieneCache>) {
        self.fusion_hygiene = cache;
    }

    /// Builder variant of [`Self::set_fusion_hygiene`].
    pub fn with_fusion_hygiene(mut self, cache: HostFusionHygieneCache) -> Self {
        self.fusion_hygiene = Some(cache);
        self
    }

    /// Immutable access to the active M119 [`HostFusionHygieneCache`], if loaded.
    pub fn fusion_hygiene(&self) -> Option<&HostFusionHygieneCache> {
        self.fusion_hygiene.as_ref()
    }

    /// Attaches a pre-trained [`SyntacticFrameLearner`] for multilingual zero-shot induction.
    pub fn with_frame_learner(mut self, learner: SyntacticFrameLearner) -> Self {
        self.frame_learner = learner;
        self
    }

    /// Active preferred surface language.
    pub fn preferred_lang(&self) -> &LanguageTag {
        &self.preferred_lang
    }

    /// Updates the preferred response and recall language (`"en"`, `"pt"`, etc.).
    pub fn set_preferred_lang(&mut self, lang: LanguageTag) {
        self.preferred_lang = lang;
    }

    /// Per-slot L2 energies observed at the end of the latest epoch.
    pub fn last_slot_energies(&self) -> &[f32] {
        &self.last_slot_energies
    }

    /// Captures a clean in-memory snapshot of mutable memory, epoch, affect, and frame learner
    /// state so benchmark suites or stories can be rolled back with zero cross-contamination (`M38`).
    pub fn snapshot_for_eval(&self) -> EngineEvalSnapshot {
        let memory = self.memory.clone();
        let vram_index = self.vram_index.clone_for_memory(&memory);
        EngineEvalSnapshot {
            memory,
            vram_index,
            epoch: self.epoch,
            idle_streak: self.idle_streak,
            affect: self.affect.clone(),
            frame_learner: self.frame_learner.clone(),
            last_step_clock_secs: self.last_step_clock_secs,
            acoustic_detail_bank: self.acoustic_detail_bank.clone(),
            language_learner: self.language_learner.clone(),
            s2_demos: self.s2_demos.clone(),
            online_micro_adapt_updates: self.online_micro_adapt_updates,
            s1_nmi_handled: self.s1_nmi_handled,
            text_detail_bank: self.text_detail_bank.clone(),
            text_focus_activations: self.text_focus_activations,
            pending_clarification: self.pending_clarification.clone(),
            last_qa_result: self.last_qa_result.clone(),
            last_relational_derivations: self.last_relational_derivations.clone(),
            grammar_rules: self.grammar_rules.clone(),
            deep_sleep_cycles: self.deep_sleep_cycles,
            distilled_rules_count: self.distilled_rules_count,
            self_model: self.self_model.clone(),
            sleep_cycles: self.sleep_cycles,
            preferred_lang: self.preferred_lang.clone(),
            manual_clock_secs: self.manual_clock_secs,
            last_user_unix_secs: self.last_user_unix_secs,
            last_novel_unix_secs: self.last_novel_unix_secs,
            last_sleep_unix_secs: self.last_sleep_unix_secs,
            subjective_time_density: self.subjective_time_density,
            last_think_steps: self.last_think_steps,
            last_retention_report: self.last_retention_report.clone(),
            rim_activation_counts: self.rim_activation_counts,
            online_immersion_buffer: self.online_immersion_buffer.clone(),
            last_thought_episode: self.last_thought_episode,
            last_thought_trajectory: self.last_thought_trajectory,
            concept_runtime: self.concept_runtime.clone(),
            visual_reasoner: self.visual_reasoner.clone(),
            physics_world: self.physics_world.clone(),
            recent_active_abstractions: self.recent_active_abstractions.clone(),
            last_jepa1_reflex: self.last_jepa1_reflex.clone(),
            last_jepa1_fallback: self.last_jepa1_fallback.clone(),
            discourse_memory: self.discourse_memory.clone(),
            pending_hazard_contact: self.pending_hazard_contact,
            pending_goal_progress: self.pending_goal_progress,
            pending_empowerment: self.pending_empowerment,
        }
    }

    /// Returns a read-only reference to the explicit metacognitive [`neuroaxis_core::SelfModel`] (`M62`).
    pub fn self_model(&self) -> &neuroaxis_core::SelfModel {
        &self.self_model
    }

    /// Returns a mutable reference to the explicit metacognitive [`neuroaxis_core::SelfModel`] (`M62`).
    pub fn self_model_mut(&mut self) -> &mut neuroaxis_core::SelfModel {
        &mut self.self_model
    }

    /// Ingests an epistemic/Theory-of-Mind utterance into `memory.epistemic_state_mut()` (`M62`).
    pub fn ingest_epistemic_utterance(&mut self, lang: &LanguageTag, text: &str) -> bool {
        crate::tom::ingest_epistemic_sentence(&mut self.memory, lang, text, self.epoch)
    }

    /// Attributes spoken testimony to a Plane-3 voice prototype (minting a **nameless**
    /// `ConceptId` if novel, rejecting self-voice echoes, and abstaining on sub-second clips)
    /// and forwards accepted claims into `EpistemicWorldState::observe_testimony` (`M79`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_spoken_testimony(
        &mut self,
        speaker_embedding: &[f32],
        voiced_secs: f32,
        active_tts_playback: bool,
        listener: Option<ConceptId>,
        subject: ConceptId,
        relation: SemanticRelationKind,
        claimed_target: ConceptId,
    ) -> neuroaxis_memory::SpeakerMatchResult {
        let epoch = self.epoch;
        let res = self.memory.identify_or_mint_speaker(
            speaker_embedding,
            voiced_secs,
            epoch,
            active_tts_playback,
        );
        match res {
            neuroaxis_memory::SpeakerMatchResult::Matched { concept_id, .. }
            | neuroaxis_memory::SpeakerMatchResult::Minted { concept_id, .. } => {
                self.memory.epistemic_state_mut().observe_testimony(
                    concept_id,
                    listener,
                    subject,
                    relation,
                    claimed_target,
                    epoch,
                    false,
                );
            }
            neuroaxis_memory::SpeakerMatchResult::SelfVoiceEcho { .. }
            | neuroaxis_memory::SpeakerMatchResult::AbstainedShortUtterance { .. } => {}
        }
        res
    }

    /// Extracts pure-DSP heard prosody (`M80`, `AUDIO-2`), normalizes it against the speaker's
    /// Welford baseline when `speaker_id` is known, and stores it strictly in ToM
    /// (`EpistemicWorldState::speaker_prosody`). **Never** writes to `AffectModule` (invariant 4).
    pub fn observe_heard_prosody(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        speaker_id: Option<ConceptId>,
    ) -> neuroaxis_memory::ProsodyObservation {
        let raw = crate::prosody::extract_raw_prosody(samples, sample_rate);
        let obs = match speaker_id {
            Some(sid) => {
                let baseline_snapshot = self
                    .memory
                    .speaker_memory()
                    .get(sid)
                    .map(|p| p.prosody_baseline.clone());
                let scored = crate::prosody::score_prosody(&raw, baseline_snapshot.as_ref());
                if raw.voiced_ratio >= 0.15 {
                    if let Some(proto) = self
                        .memory
                        .speaker_memory_mut()
                        .prototypes
                        .iter_mut()
                        .find(|p| p.concept_id == sid)
                    {
                        proto.prosody_baseline.update([
                            raw.f0_mean_st,
                            raw.f0_iqr_st,
                            raw.rms_db,
                            raw.speech_rate_hz,
                        ]);
                    }
                }
                self.memory
                    .epistemic_state_mut()
                    .observe_speaker_prosody(sid, scored, self.epoch);
                scored
            }
            None => crate::prosody::score_prosody(&raw, None),
        };
        obs
    }

    /// Identifies/mints a live speaker (`M79`) and updates their speaker-relative heard-prosody
    /// baseline strictly in ToM (`M80`), never mutating `AffectModule` (invariant 4).
    pub fn observe_spoken_audio(
        &mut self,
        speaker_embedding: &[f32],
        pcm: &[f32],
        sample_rate: u32,
        voiced_secs: f32,
    ) -> (neuroaxis_memory::SpeakerMatchResult, neuroaxis_memory::ProsodyObservation) {
        let match_res = self.memory.identify_or_mint_speaker(
            speaker_embedding,
            voiced_secs,
            self.epoch,
            false,
        );
        let sid = match match_res {
            neuroaxis_memory::SpeakerMatchResult::Matched { concept_id, .. }
            | neuroaxis_memory::SpeakerMatchResult::Minted { concept_id, .. } => Some(concept_id),
            neuroaxis_memory::SpeakerMatchResult::SelfVoiceEcho { .. }
            | neuroaxis_memory::SpeakerMatchResult::AbstainedShortUtterance { .. } => None,
        };
        let obs = self.observe_heard_prosody(pcm, sample_rate, sid);
        (match_res, obs)
    }

    /// Attempts to answer an explicit Theory of Mind or metacognitive Self-Model query (`M62`).
    pub fn answer_tom_query(
        &self,
        lang: &LanguageTag,
        text: &str,
    ) -> Option<crate::tom::TomQueryAnswer> {
        let disp = self.affect.last_snapshot().instability_pain.clamp(0.0, 1.0);
        crate::tom::try_answer_tom_query(
            &self.memory,
            &self.self_model,
            lang,
            text,
            self.epoch,
            disp,
        )
    }

    /// Returns a read-only reference to the reusable [`neuroaxis_core::ProceduralSkillLibrary`] (`M63`).
    pub fn procedural_skills(&self) -> &neuroaxis_core::ProceduralSkillLibrary {
        self.memory.procedural_skills()
    }

    /// Returns a mutable reference to the reusable [`neuroaxis_core::ProceduralSkillLibrary`] (`M63`).
    pub fn procedural_skills_mut(&mut self) -> &mut neuroaxis_core::ProceduralSkillLibrary {
        self.memory.procedural_skills_mut()
    }

    /// Solves a symbolic planning task using `512d` goal-delta neural recognition guidance
    /// (`M125-6`), automatically recording real verified multi-step traces (`len >= 2`) into the
    /// wake trace buffer for Sleep-time MDL abstraction invention (`M125-5`).
    pub fn solve_symbolic_task_guided(
        &mut self,
        initial_state: &std::collections::BTreeSet<neuroaxis_core::GroundedAtom>,
        goal_atoms: &[neuroaxis_core::GroundedAtom],
        primitive_ops: &[crate::scientist::PrimitiveOp],
        max_nodes: usize,
        top_k_skills: usize,
    ) -> crate::scientist::SymbolicPlanOutcome {
        let mut lib = std::mem::take(self.memory.procedural_skills_mut());
        let eta = lib.deliberation_cost_eta;
        let outcome = crate::scientist::plan_symbolic_task_guided(
            initial_state,
            goal_atoms,
            primitive_ops,
            Some(&mut lib),
            &self.memory,
            max_nodes,
            eta,
            top_k_skills,
            self.epoch,
        );
        *self.memory.procedural_skills_mut() = lib;
        if outcome.solved && outcome.actions.len() >= 2 {
            let _ = self.record_wake_plan_trace(outcome.actions.clone(), false);
        }
        for &cid in &outcome.used_skill_concepts {
            self.mark_abstraction_active(cid);
        }
        outcome
    }

    /// Read-only access to the most recent relational derivations inferred during `step_internal` (`M125-6`).
    pub fn last_relational_derivations(&self) -> &[neuroaxis_core::RelationalDerivation] {
        &self.last_relational_derivations
    }

    /// Read-only gated `WernickeHead` dialogue-act prediction helper for `ThoughtIR` planning.
    pub fn predict_dialogue_act_with_wernicke(
        &self,
        lang: &LanguageTag,
        text: &str,
    ) -> Option<DialogueAct> {
        if text.trim().is_empty() {
            return None;
        }
        let w = self.wernicke.as_ref()?;
        let prev_turns: Vec<String> = self
            .discourse_memory
            .recent_turns()
            .iter()
            .rev()
            .take(3)
            .map(|t| t.raw_text.clone())
            .collect();
        let floor = self.dialogue_confidence_floor();
        let pred = w
            .predict_turn(
                lang,
                text,
                &prev_turns,
                self.contextual_text.as_ref(),
                &self.device,
            )
            .ok()?;
        (pred.calibrated_confidence >= floor && pred.act != DialogueAct::Unknown).then_some(pred.act)
    }

    /// Records a real verified wake planning trace into the skill library's bounded buffer
    /// (`M125-5`). Rejects imagined traces (`M67` quarantine).
    pub fn record_wake_plan_trace(
        &mut self,
        trace: Vec<neuroaxis_core::GroundedActionStep>,
        is_imagination: bool,
    ) -> bool {
        self.memory
            .procedural_skills_mut()
            .record_wake_trace(trace, is_imagination)
    }

    /// Runs sleep-time MDL compression + `ConceptId` reification + trace rewriting, followed by
    /// `Minton (1990)` (`R-130`) low-utility pruning (`M125-5`), returning `(admitted, pruned)`.
    pub fn consolidate_procedural_skills_in_sleep_report(&mut self) -> (usize, usize) {
        let epoch = self.epoch;
        let (admitted, pruned) = self.memory.consolidate_procedural_skills_mdl(epoch);
        (admitted.len(), pruned)
    }

    /// Runs sleep-time MDL compression + `Minton (1990)` (`R-130`) low-utility pruning over the
    /// procedural skill library, returning the number of pruned skills.
    pub fn consolidate_procedural_skills_in_sleep(&mut self) -> usize {
        self.consolidate_procedural_skills_in_sleep_report().1
    }

    /// Runs sleep-time MDL-gated relational predicate invention (`M125-6`).
    pub fn invent_relational_abstractions_in_sleep(
        &mut self,
    ) -> Vec<neuroaxis_core::RelationalAbstraction> {
        let mut out = crate::reasoning::AbstractReasoner::invent_relational_abstractions(
            &mut self.memory,
            self.epoch,
        );
        out.extend(crate::reasoning::AbstractReasoner::invent_cross_domain_analogies(
            &mut self.memory,
            self.epoch,
        ));
        out.extend(crate::reasoning::AbstractReasoner::invent_epistemic_abstractions(
            &mut self.memory,
            Some(&self.self_model),
            self.epoch,
        ));
        out
    }

    pub fn last_jepa1_fallback(
        &self,
    ) -> Option<(ConceptId, &Result<neuroaxis_core::ConceptValue, String>)> {
        self.last_jepa1_fallback
            .as_ref()
            .map(|(cid, res)| (*cid, res))
    }

    /// Returns the outcome of the latest live auto-dispatched `JEPA-1` reflex tick (`M137`).
    pub fn last_jepa1_reflex(&self) -> Option<&crate::concept_runtime::ReflexAttemptResult> {
        self.last_jepa1_reflex.as_ref()
    }

    /// Tracks an invented abstraction as recently active so co-occurring lexical tokens can
    /// accumulate Wake->Sleep naming evidence (`M137`).
    fn mark_abstraction_active(&mut self, cid: ConceptId) {
        let canon = self.memory.canonical_id(cid);
        self.recent_active_abstractions.retain(|(c, _)| *c != canon);
        self.recent_active_abstractions.push((canon, self.epoch));
        if self.recent_active_abstractions.len() > 16 {
            let drain = self.recent_active_abstractions.len() - 16;
            self.recent_active_abstractions.drain(0..drain);
        }
    }

    /// Runs sleep-time pure-Rust Stitch-style top-down MDL compression over buffered wake
    /// `ConceptExpr` traces (`M128-2`).
    pub fn consolidate_concept_programs_in_sleep(
        &mut self,
        cfg: &neuroaxis_core::StitchConfig,
    ) -> neuroaxis_core::StitchConsolidationReport {
        let use_visual = self.visual_reasoner.is_seeded()
            && self
                .visual_reasoner
                .traces_belong_to_visual_host(self.memory.concept_programs());
        if use_visual {
            if let Some(host) = self.visual_reasoner.arena_host_mut() {
                let host_dyn: &mut dyn neuroaxis_core::ProgramHost = host;
                return self
                    .memory
                    .consolidate_concept_programs_stitch(cfg, Some(host_dyn), self.epoch);
            }
        }
        self.memory
            .consolidate_concept_programs_stitch(cfg, None, self.epoch)
    }

    pub fn visual_reasoner(&self) -> &crate::visual_mind::LiveVisualConceptReasoner {
        &self.visual_reasoner
    }

    pub fn visual_reasoner_mut(&mut self) -> &mut crate::visual_mind::LiveVisualConceptReasoner {
        &mut self.visual_reasoner
    }

    pub fn physics_world(&self) -> &crate::visual_mind::LivePhysicsWorldState {
        &self.physics_world
    }

    pub fn physics_world_mut(&mut self) -> &mut crate::visual_mind::LivePhysicsWorldState {
        &mut self.physics_world
    }

    /// Runs live `VideoTrajectoryProgramHost` Helmholtz Dream/Play `Stitch` consolidation
    /// (`is_imagination: true`, strict `M67 == 0`, zero reads of `AffectModule` internals).
    pub fn consolidate_live_video_concepts(
        &mut self,
        n_dream_scenes: usize,
        seed: u64,
    ) -> crate::video_concepts::VideoDreamReport {
        let lang = self.preferred_lang.clone();
        self.physics_world.consolidate_video_concepts_in_sleep(
            &mut self.memory,
            &lang,
            n_dream_scenes,
            seed,
            self.epoch,
        )
    }

    /// Runs the live Wake visual concept reasoner inside `CognitiveEngine` (`M135`).
    /// Strict `M67` quarantine applies whenever `is_imagination == true`.
    pub fn solve_visual_grid_task(
        &mut self,
        task_uid: u64,
        train: &[crate::concept_arc_bench::GridPair],
        test_inputs: &[crate::concept_arc_bench::Grid],
        max_nodes: usize,
        is_imagination: bool,
    ) -> crate::visual_mind::LiveVisualSolveReport {
        let lang = self.preferred_lang.clone();
        self.visual_reasoner.solve_grid_task(
            &mut self.memory,
            &lang,
            self.epoch,
            task_uid,
            train,
            test_inputs,
            max_nodes,
            5,
            is_imagination,
        )
    }

    /// Runs live Sleep visual consolidation (`HybridVisualHost` `Stitch` + optional M67-quarantined
    /// Helmholtz Dream/Play + `JEPA-2` proposer distillation) and syncs newly minted concepts (`M135`).
    pub fn consolidate_visual_mind_in_sleep(
        &mut self,
        run_dream_play: bool,
        dream_seed: u64,
    ) -> crate::visual_mind::LiveVisualSleepReport {
        let lang = self.preferred_lang.clone();
        let cfg = neuroaxis_core::StitchConfig {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 0.50,
            max_inventions_per_cycle: 10,
            max_search_expansions: 6144,
            min_body_cost: 2,
            eval_budget: neuroaxis_core::EvalBudget::default(),
        };
        let rep = self.visual_reasoner.consolidate_in_sleep(
            &mut self.memory,
            &lang,
            self.epoch,
            run_dream_play,
            dream_seed,
            &cfg,
        );
        if rep.wake_admitted > 0 || rep.dream_skills_l1 > 0 || rep.dream_skills_l2 > 0 {
            self.vram_index.sync_modified_rows(&mut self.memory);
        }
        rep
    }

    /// Loads a staged `M133b` `SlotPhysicsWorldModel` checkpoint into the live engine (`M135`).
    pub fn load_slot_physics_checkpoint(
        &mut self,
        ckpt_path: &std::path::Path,
    ) -> Result<(), WorkspaceError> {
        let infer_dev = self.device.clone().without_autodiff();
        self.physics_world.load_checkpoint(ckpt_path, &infer_dev)
    }

    /// Advances the live camera-compensated `SlotPhysicsWorldModel` by one `16×16×320` patch frame
    /// and elevates deliberative think steps when VoE surprise crosses the epistemic threshold.
    /// Does **not** read or write private `AffectModule` internals.
    pub fn step_slot_physics_patches(
        &mut self,
        patches_16x16x320: &[f32],
        cam_delta_xy: [f32; 2],
    ) -> Result<crate::visual_mind::PhysicsStepTelemetry, WorkspaceError> {
        let infer_dev = self.device.clone().without_autodiff();
        let tel = self
            .physics_world
            .step_patch_frame(patches_16x16x320, cam_delta_xy, &infer_dev)?;
        if tel.voe_epistemic_triggered {
            self.last_think_steps = self.deliberative_max_think_steps.max(2);
            self.last_epistemic_dispersion = self.last_epistemic_dispersion.max(tel.voe_score);
        }
        Ok(tel)
    }

    /// Runs Sleep 5-layer self-healing repair & cascade eviction over `concept_programs` (`M128-3`).
    pub fn repair_concept_programs_in_sleep(
        &mut self,
        cfg: &neuroaxis_core::RepairConfig,
        candidate_predicates: &[ConceptId],
        host: &mut dyn neuroaxis_core::ProgramHost,
    ) -> neuroaxis_core::RepairReport {
        self.memory
            .repair_concept_programs_in_sleep(cfg, candidate_predicates, host, self.epoch)
    }

    /// Applies an explicit `HumanDirect` correction to an invented abstraction (`M128-3` Layer 5).
    pub fn correct_abstraction(
        &mut self,
        cid: ConceptId,
        correction: neuroaxis_core::HumanProgramCorrection,
        host: Option<&mut dyn neuroaxis_core::ProgramHost>,
    ) -> Result<neuroaxis_core::HumanCorrectionReport, WorkspaceError> {
        self.memory
            .correct_abstraction(cid, correction, RelationSource::HumanDirect, host)
            .map_err(WorkspaceError::InvalidConfig)
    }

    /// Read-only access to closed-loop `JEPA-1 / JEPA-2 <-> ConceptExpr` runtime state (`M128-4`).
    pub fn concept_runtime(&self) -> &crate::concept_runtime::ConceptRuntimeState {
        &self.concept_runtime
    }

    /// Mutable access to closed-loop `JEPA-1 / JEPA-2 <-> ConceptExpr` runtime state (`M128-4`).
    pub fn concept_runtime_mut(&mut self) -> &mut crate::concept_runtime::ConceptRuntimeState {
        &mut self.concept_runtime
    }

    /// Role 1 — Propose: ranks Top-`K` `ConceptProgram`s by `512d` goal-delta cosine + utility (`M128-4`).
    pub fn propose_concept_programs(
        &self,
        goal_delta_z: &[f32],
        top_k: usize,
    ) -> Vec<(ConceptId, f32)> {
        self.concept_runtime
            .propose_top_k(self.memory.concept_programs(), goal_delta_z, top_k)
    }

    /// Role 1 — Neural Propose (`M129-3`): returns sigmoid probabilities from `JepaProgramProposer`.
    pub fn propose_concepts_neural(&self, query_512d: &[f32]) -> HashMap<ConceptId, f32> {
        self.concept_runtime
            .program_proposer
            .propose_scores(query_512d)
    }

    /// Role 2 — Simulate: strictly read-only `JEPA-2` mental rollout (`M67` quarantined, `M128-4`).
    pub fn simulate_concept_program(
        &self,
        cid: ConceptId,
        current_z: &[f32],
        hazard_prototypes: &[Vec<f32>],
        max_hazard_risk: f32,
        max_dispersion: f32,
    ) -> Result<crate::concept_runtime::ProgramSimulationOutcome, WorkspaceError> {
        let slots_3d = self.slots.clone().unsqueeze::<3>();
        let (_primary, _branches, _ctx, _coords, disp_t) =
            self.model.predict_branches_at_horizon(&slots_3d, None);
        let disp_vec = disp_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(format!("{e:?}")))?;
        let epistemic_dispersion = disp_vec.first().copied().unwrap_or(0.0);

        let (predicted_next_z, used_h_jepa_1hop) =
            if let Some(pred) = self.concept_runtime.h_jepa_predictors.get(&cid) {
                (pred.predict_next_z(current_z), true)
            } else if let Some(prog) = self.memory.concept_programs().get(cid) {
                let mut next = current_z.to_vec();
                if prog.effect_delta_vec.len() == next.len() && !next.is_empty() {
                    for (dst, &d) in next.iter_mut().zip(prog.effect_delta_vec.iter()) {
                        *dst += d;
                    }
                    next = l2_normalize(&next);
                }
                (next, false)
            } else {
                (l2_normalize(current_z), false)
            };

        let mut predicted_hazard_risk = 0.0f32;
        for hz in hazard_prototypes {
            if hz.len() == predicted_next_z.len() && !hz.is_empty() {
                let risk = cosine_similarity(&predicted_next_z, hz).max(0.0);
                predicted_hazard_risk = predicted_hazard_risk.max(risk);
            }
        }

        let (approved, rejection_reason) = if predicted_hazard_risk >= max_hazard_risk {
            (
                false,
                Some(format!(
                    "hazard_risk {:.3} >= {:.3}",
                    predicted_hazard_risk, max_hazard_risk
                )),
            )
        } else if epistemic_dispersion > max_dispersion {
            (
                false,
                Some(format!(
                    "dispersion {:.3} > {:.3}",
                    epistemic_dispersion, max_dispersion
                )),
            )
        } else {
            (true, None)
        };

        Ok(crate::concept_runtime::ProgramSimulationOutcome {
            concept_id: cid,
            approved,
            predicted_hazard_risk,
            epistemic_dispersion,
            used_h_jepa_1hop,
            predicted_next_z,
            rejection_reason,
        })
    }

    /// Role 3 — Monitor: executes a compiled read-only CPU `JEPA-1` reflex for `cid` (`M128-4`).
    /// On NMI / surprise / pain spike, de-automatizes cleanly back to System 2's explicit `ConceptProgram`.
    pub fn try_execute_jepa1_reflex(
        &mut self,
        cid: ConceptId,
        obs: &neuroaxis_core::Jepa1Observation,
        goal_z: [f32; neuroaxis_core::JEPA1_LATENT_DIM],
        external_surprise: f32,
        external_pain: f32,
    ) -> crate::concept_runtime::ReflexAttemptResult {
        let res = self.concept_runtime.try_execute_reflex(
            cid,
            obs,
            goal_z,
            external_surprise,
            external_pain,
            self.epoch,
        );
        if let crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram {
            reason,
            ..
        } = &res
        {
            self.s1_nmi_handled = self.s1_nmi_handled.saturating_add(1);
            match reason {
                NmiReason::PainSpike | NmiReason::SafetyOverrideSustained => {
                    self.report_affect_external(0.55, -0.25, 0.35);
                }
                NmiReason::OverloadPain => {
                    self.report_affect_external(0.0, 0.0, 0.40);
                }
                _ => {
                    self.report_affect_external(0.10, 0.0, 0.45);
                }
            }
        }
        res
    }

    /// Records a Wake `ConceptProgram` execution outcome + optional `JEPA-1`/`H-JEPA` training
    /// data (`M67` strictly quarantined; zero live weight mutation in `JEPA-1`!).
    pub fn record_concept_program_wake_execution(
        &mut self,
        cid: ConceptId,
        ok: bool,
        sample: neuroaxis_core::ProgramExecutionSample,
        demo: Option<crate::concept_runtime::ConceptDemoRecord>,
        h_jepa: Option<crate::concept_runtime::HJepaTransition>,
        is_imagination: bool,
    ) {
        if is_imagination {
            return;
        }
        self.mark_abstraction_active(cid);
        self.memory
            .concept_programs_mut()
            .record_program_outcome(cid, ok, sample);
        if let Some(d) = demo {
            let _ = self.concept_runtime.record_wake_demo(d, false);
        }
        if let Some(tr) = h_jepa {
            let _ = self.concept_runtime.record_h_jepa_transition(tr, false);
        }
    }

    /// Runs up to `max_rollouts` bounded, quarantined `M114` multi-step mental rehearsal rollouts (`P1-B`).
    ///
    /// Pool 1 walks confirmed, non-thought 2-hop relational chains (`a --r1--> b --r2--> c`) seeded
    /// from recent episodes and compiles structural 2-step macros via
    /// [`crate::scientist::rehearse_skill_in_imagination`].
    /// Pool 2 (fallback when Pool 1 yields fewer than `budget` candidates) composes two existing
    /// non-rehearsed [`neuroaxis_core::ProceduralSkill`]s whose `add_effects` feed the second
    /// skill's `preconditions`.
    ///
    /// On empty/unlinked memory, returns `RehearsalReport::default()` honestly without fabricating
    /// synthetic 1-step dummy ops. Guarantees zero mutations to episodic memory, concepts,
    /// synapses, or semantic relations.
    pub fn rehearse_in_imagination(&mut self, max_rollouts: usize) -> RehearsalReport {
        const CHAIN_STATE_PRED: ConceptId = ConceptId(u32::MAX - 101);
        const CHAIN_EDGE_PRED: ConceptId = ConceptId(u32::MAX - 102);
        const REL_ACTION_BASE: u32 = u32::MAX - 256;

        fn is_rehearsable_relation(kind: SemanticRelationKind) -> bool {
            matches!(
                kind,
                SemanticRelationKind::Causes
                    | SemanticRelationKind::UsedFor
                    | SemanticRelationKind::PartOf
                    | SemanticRelationKind::LocatedIn
                    | SemanticRelationKind::Hypernym
            )
        }

        fn relation_action_id(kind: SemanticRelationKind) -> ConceptId {
            let offset: u32 = match kind {
                SemanticRelationKind::Causes => 1,
                SemanticRelationKind::UsedFor => 2,
                SemanticRelationKind::PartOf => 3,
                SemanticRelationKind::LocatedIn => 4,
                SemanticRelationKind::Hypernym => 5,
                _ => 0,
            };
            ConceptId(REL_ACTION_BASE + offset)
        }

        fn at_atom(cid: ConceptId) -> neuroaxis_core::GroundedAtom {
            neuroaxis_core::GroundedAtom {
                predicate: CHAIN_STATE_PRED,
                args: vec![cid],
            }
        }

        fn edge_atom(
            kind: SemanticRelationKind,
            src: ConceptId,
            dst: ConceptId,
        ) -> neuroaxis_core::GroundedAtom {
            neuroaxis_core::GroundedAtom {
                predicate: CHAIN_EDGE_PRED,
                args: vec![relation_action_id(kind), src, dst],
            }
        }

        fn instantiate_symbolic_atom(
            atom: &neuroaxis_core::SymbolicAtom,
            bindings: &std::collections::BTreeMap<u8, ConceptId>,
            next_fresh: &mut u32,
        ) -> neuroaxis_core::GroundedAtom {
            let args = atom
                .args
                .iter()
                .map(|arg| match arg {
                    neuroaxis_core::SkillArg::Const(c) => *c,
                    neuroaxis_core::SkillArg::Var(v) => {
                        if let Some(&cid) = bindings.get(v) {
                            cid
                        } else {
                            let fresh = ConceptId(*next_fresh);
                            *next_fresh = next_fresh.saturating_add(1);
                            fresh
                        }
                    }
                })
                .collect();
            neuroaxis_core::GroundedAtom {
                predicate: atom.predicate,
                args,
            }
        }

        let budget = max_rollouts.clamp(0, 4);
        if budget == 0 {
            return RehearsalReport::default();
        }
        let ep_before = self.memory.episodes().len();
        let concepts_before = self.memory.concept_count();
        let synapses_before = self.memory.total_synapse_count();
        let relations_before = self.memory.relations().len();
        let epoch = self.epoch;

        // Collect distinct seed concepts from recent episodes (read-only).
        let mut seeds: Vec<ConceptId> = Vec::with_capacity(budget * 4);
        for ep in self.memory.episodes().iter().rev().take(budget * 8) {
            for &(cid, _) in &ep.active_concepts {
                let canon = self.memory.canonical_id(cid);
                if !seeds.contains(&canon) {
                    seeds.push(canon);
                }
            }
            if seeds.len() >= budget * 4 {
                break;
            }
        }

        // Pool 1: confirmed, non-thought 2-hop chains `a --r1--> b --r2--> c` ranked by novelty.
        let mut chains: Vec<(f32, ConceptId, SemanticRelationKind, ConceptId, SemanticRelationKind, ConceptId)> =
            Vec::new();
        let mut seen_chains: std::collections::HashSet<(ConceptId, SemanticRelationKind, ConceptId, SemanticRelationKind, ConceptId)> =
            std::collections::HashSet::new();
        for a in seeds {
            for r1 in self.memory.all_relations_for(a) {
                if !r1.is_confirmed()
                    || matches!(
                        r1.source,
                        RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
                    )
                    || !is_rehearsable_relation(r1.relation)
                {
                    continue;
                }
                let src1 = self.memory.canonical_id(r1.subject);
                let b = self.memory.canonical_id(r1.target);
                if src1 != a || b == a {
                    continue;
                }
                for r2 in self.memory.all_relations_for(b) {
                    if !r2.is_confirmed()
                        || matches!(
                            r2.source,
                            RelationSource::InnerVoice | RelationSource::ThoughtHypothesis
                        )
                        || !is_rehearsable_relation(r2.relation)
                    {
                        continue;
                    }
                    let src2 = self.memory.canonical_id(r2.subject);
                    let c = self.memory.canonical_id(r2.target);
                    if src2 != b || c == b || c == a {
                        continue;
                    }
                    if !seen_chains.insert((a, r1.relation, b, r2.relation, c)) {
                        continue;
                    }
                    let novelty = match (
                        self.memory.concept_embedding(a),
                        self.memory.concept_embedding(c),
                    ) {
                        (Some(ea), Some(ec)) if ea.len() == ec.len() && !ea.is_empty() => {
                            (1.0 - cosine_similarity(ea, ec)).clamp(0.0, 2.0)
                        }
                        _ => 0.5,
                    };
                    chains.push((novelty, a, r1.relation, b, r2.relation, c));
                    if chains.len() >= budget * 16 {
                        break;
                    }
                }
                if chains.len() >= budget * 16 {
                    break;
                }
            }
            if chains.len() >= budget * 16 {
                break;
            }
        }
        chains.sort_by(|x, y| y.0.total_cmp(&x.0));

        let mut rollouts_run = 0usize;
        let mut skills_rehearsed = 0usize;

        for (i, (_, a, r1, b, r2, c)) in chains.into_iter().take(budget).enumerate() {
            let init_atom = at_atom(a);
            let e1 = edge_atom(r1, a, b);
            let e2 = edge_atom(r2, b, c);
            let mid_atom = at_atom(b);
            let goal_atom = at_atom(c);
            let ops = [
                crate::scientist::PrimitiveOp {
                    step: neuroaxis_core::GroundedActionStep {
                        action_kind: relation_action_id(r1),
                        args: vec![a, b],
                        pre: vec![init_atom.clone(), e1.clone()],
                        add: vec![mid_atom.clone()],
                        del: Vec::new(),
                    },
                },
                crate::scientist::PrimitiveOp {
                    step: neuroaxis_core::GroundedActionStep {
                        action_kind: relation_action_id(r2),
                        args: vec![b, c],
                        pre: vec![mid_atom, e2.clone()],
                        add: vec![goal_atom.clone()],
                        del: Vec::new(),
                    },
                },
            ];
            let mut imagined_state = std::collections::BTreeSet::new();
            imagined_state.insert(init_atom);
            imagined_state.insert(e1);
            imagined_state.insert(e2);
            let before_skills = self.memory.procedural_skills().len();
            let _ = crate::scientist::rehearse_skill_in_imagination(
                self.memory.procedural_skills_mut(),
                &imagined_state,
                &[goal_atom],
                &ops,
                256,
                epoch.saturating_add(i as u64),
            );
            let after_skills = self.memory.procedural_skills().len();
            if after_skills > before_skills {
                skills_rehearsed = skills_rehearsed.saturating_add(after_skills - before_skills);
            }
            rollouts_run = rollouts_run.saturating_add(1);
        }

        // Pool 2 fallback: compose two existing real (non-rehearsed) procedural skills when
        // skill 1's `add_effects` satisfy skill 2's `preconditions`.
        if rollouts_run < budget {
            let remaining = budget - rollouts_run;
            let real_skills: Vec<neuroaxis_core::ProceduralSkill> = self
                .memory
                .procedural_skills()
                .skills
                .iter()
                .filter(|s| !s.rehearsed && !s.steps.is_empty())
                .cloned()
                .collect();
            let mut composed_candidates: Vec<(
                std::collections::BTreeSet<neuroaxis_core::GroundedAtom>,
                Vec<neuroaxis_core::GroundedAtom>,
                Vec<crate::scientist::PrimitiveOp>,
            )> = Vec::new();
            'outer: for (i, s1) in real_skills.iter().enumerate() {
                for (j, s2) in real_skills.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let links = s1.add_effects.iter().any(|eff| {
                        s2.preconditions
                            .iter()
                            .any(|pre| pre.predicate == eff.predicate && pre.args.len() == eff.args.len())
                    });
                    if !links {
                        continue;
                    }
                    let mut next_fresh = 900_000u32 + ((i * 100 + j) as u32) * 16;
                    let mut b1 = std::collections::BTreeMap::new();
                    for atom in s1.preconditions.iter().chain(s1.add_effects.iter()).chain(s1.del_effects.iter()) {
                        for arg in &atom.args {
                            if let neuroaxis_core::SkillArg::Var(v) = arg {
                                b1.entry(*v).or_insert_with(|| {
                                    let cid = ConceptId(next_fresh);
                                    next_fresh = next_fresh.saturating_add(1);
                                    cid
                                });
                            }
                        }
                    }
                    let s1_pre: Vec<_> = s1
                        .preconditions
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b1, &mut next_fresh))
                        .collect();
                    let s1_add: Vec<_> = s1
                        .add_effects
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b1, &mut next_fresh))
                        .collect();
                    let s1_del: Vec<_> = s1
                        .del_effects
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b1, &mut next_fresh))
                        .collect();
                    let mut b2 = std::collections::BTreeMap::new();
                    for pre in &s2.preconditions {
                        if let Some(eff) = s1
                            .add_effects
                            .iter()
                            .zip(s1_add.iter())
                            .find(|(e, _)| e.predicate == pre.predicate && e.args.len() == pre.args.len())
                            .map(|(_, g)| g)
                        {
                            for (p_arg, g_arg) in pre.args.iter().zip(eff.args.iter()) {
                                if let neuroaxis_core::SkillArg::Var(v) = p_arg {
                                    b2.entry(*v).or_insert(*g_arg);
                                }
                            }
                        }
                    }
                    let s2_pre: Vec<_> = s2
                        .preconditions
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b2, &mut next_fresh))
                        .collect();
                    let s2_add: Vec<_> = s2
                        .add_effects
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b2, &mut next_fresh))
                        .collect();
                    let s2_del: Vec<_> = s2
                        .del_effects
                        .iter()
                        .map(|a| instantiate_symbolic_atom(a, &b2, &mut next_fresh))
                        .collect();
                    if s1_add.is_empty() || s2_add.is_empty() {
                        continue;
                    }
                    let mut imagined_state: std::collections::BTreeSet<_> =
                        s1_pre.iter().cloned().collect();
                    for p in &s2_pre {
                        if !s1_add.contains(p) {
                            imagined_state.insert(p.clone());
                        }
                    }
                    let op1_args: Vec<ConceptId> = s1.steps[0]
                        .args
                        .iter()
                        .map(|arg| match arg {
                            neuroaxis_core::SkillArg::Const(c) => *c,
                            neuroaxis_core::SkillArg::Var(v) => {
                                b1.get(v).copied().unwrap_or(ConceptId(next_fresh))
                            }
                        })
                        .collect();
                    let op2_args: Vec<ConceptId> = s2.steps[0]
                        .args
                        .iter()
                        .map(|arg| match arg {
                            neuroaxis_core::SkillArg::Const(c) => *c,
                            neuroaxis_core::SkillArg::Var(v) => {
                                b2.get(v).copied().unwrap_or(ConceptId(next_fresh))
                            }
                        })
                        .collect();
                    let ops = vec![
                        crate::scientist::PrimitiveOp {
                            step: neuroaxis_core::GroundedActionStep {
                                action_kind: s1.steps[0].action_kind,
                                args: op1_args,
                                pre: s1_pre,
                                add: s1_add,
                                del: s1_del,
                            },
                        },
                        crate::scientist::PrimitiveOp {
                            step: neuroaxis_core::GroundedActionStep {
                                action_kind: s2.steps[0].action_kind,
                                args: op2_args,
                                pre: s2_pre,
                                add: s2_add.clone(),
                                del: s2_del,
                            },
                        },
                    ];
                    composed_candidates.push((imagined_state, s2_add, ops));
                    if composed_candidates.len() >= remaining {
                        break 'outer;
                    }
                }
            }
            for (k, (imagined_state, goals, ops)) in composed_candidates.into_iter().enumerate() {
                let before_skills = self.memory.procedural_skills().len();
                let _ = crate::scientist::rehearse_skill_in_imagination(
                    self.memory.procedural_skills_mut(),
                    &imagined_state,
                    &goals,
                    &ops,
                    256,
                    epoch.saturating_add(rollouts_run as u64 + k as u64),
                );
                let after_skills = self.memory.procedural_skills().len();
                if after_skills > before_skills {
                    skills_rehearsed =
                        skills_rehearsed.saturating_add(after_skills - before_skills);
                }
                rollouts_run = rollouts_run.saturating_add(1);
            }
        }

        let memory_mutations = self.memory.episodes().len().abs_diff(ep_before)
            + self.memory.concept_count().abs_diff(concepts_before)
            + self.memory.total_synapse_count().abs_diff(synapses_before)
            + self.memory.relations().len().abs_diff(relations_before);
        debug_assert_eq!(
            memory_mutations, 0,
            "mental rehearsal must remain quarantined from episodic/semantic memory"
        );
        RehearsalReport {
            rollouts_run,
            skills_rehearsed,
            memory_mutations,
        }
    }

    /// Restores [`CognitiveEngine`] to a prior [`EngineEvalSnapshot`], resetting transient slots,
    /// discourse memory, working activations, and VRAM indices back to the exact snapshot state.
    pub fn restore_from_eval_snapshot(&mut self, snap: EngineEvalSnapshot) {
        self.isolate_context_boundary();
        self.apply_memory_and_vram(snap.memory, snap.vram_index);
        self.epoch = snap.epoch;
        self.idle_streak = snap.idle_streak;
        self.affect = snap.affect;
        self.frame_learner = snap.frame_learner;
        self.last_step_clock_secs = snap.last_step_clock_secs;
        self.acoustic_detail_bank = snap.acoustic_detail_bank;
        self.language_learner = snap.language_learner;
        self.s2_demos = snap.s2_demos;
        self.online_micro_adapt_updates = snap.online_micro_adapt_updates;
        self.s1_nmi_handled = snap.s1_nmi_handled;
        self.text_detail_bank = snap.text_detail_bank;
        self.text_focus_activations = snap.text_focus_activations;
        self.pending_clarification = snap.pending_clarification;
        self.last_qa_result = snap.last_qa_result;
        self.last_relational_derivations = snap.last_relational_derivations;
        self.grammar_rules = snap.grammar_rules;
        self.deep_sleep_cycles = snap.deep_sleep_cycles;
        self.distilled_rules_count = snap.distilled_rules_count;
        self.self_model = snap.self_model;
        self.sleep_cycles = snap.sleep_cycles;
        self.preferred_lang = snap.preferred_lang;
        self.manual_clock_secs = snap.manual_clock_secs;
        self.last_user_unix_secs = snap.last_user_unix_secs;
        self.last_novel_unix_secs = snap.last_novel_unix_secs;
        self.last_sleep_unix_secs = snap.last_sleep_unix_secs;
        self.subjective_time_density = snap.subjective_time_density;
        self.last_think_steps = snap.last_think_steps;
        self.last_retention_report = snap.last_retention_report;
        self.rim_activation_counts = snap.rim_activation_counts;
        self.online_immersion_buffer = snap.online_immersion_buffer;
        self.last_thought_episode = snap.last_thought_episode;
        self.last_thought_trajectory = snap.last_thought_trajectory;
        self.concept_runtime = snap.concept_runtime;
        self.visual_reasoner = snap.visual_reasoner;
        self.physics_world = snap.physics_world;
        self.recent_active_abstractions = snap.recent_active_abstractions;
        self.last_jepa1_reflex = snap.last_jepa1_reflex;
        self.last_jepa1_fallback = snap.last_jepa1_fallback;
        self.discourse_memory = snap.discourse_memory;
        self.pending_hazard_contact = snap.pending_hazard_contact;
        self.pending_goal_progress = snap.pending_goal_progress;
        self.pending_empowerment = snap.pending_empowerment;
        self.pending_micro_adapt_pairs.clear();
        self.last_micro_adapt_epoch.clear();
    }

    /// Replaces `memory` (e.g. from a saved session) and rebuilds the GPU VRAM index cleanly.
    fn apply_memory_and_vram(&mut self, memory: AssociativeMemory, vram_index: VramMemoryIndex) {
        self.memory = memory;
        self.vram_index = vram_index;
        self.working_activations.clear();
        self.uncertain_encounters.clear();
        self.last_thought_episode = None;
        self.last_question_epoch.clear();
        self.discourse_memory.clear();
        self.last_stimulus_source = None;
        let now_unix = self.current_clock_unix_secs();
        let prev_obs = self.memory.last_observed_unix_secs();
        if prev_obs > 0 && now_unix > prev_obs {
            let gap = (now_unix - prev_obs) as f32;
            self.pending_restart_gap_secs = Some(gap);
            self.last_restart_gap_secs = gap;
            self.last_step_clock_secs = prev_obs as f64;
        } else {
            self.pending_restart_gap_secs = None;
            self.last_restart_gap_secs = 0.0;
        }
    }

    pub fn replace_memory_and_resync(&mut self, memory: AssociativeMemory) {
        let max_eps = 2048usize.max(memory.episode_count());
        let vram_index = VramMemoryIndex::new_from_memory(&memory, max_eps, self.device.clone());
        self.apply_memory_and_vram(memory, vram_index);
    }

    /// Clears rolling coreference state and ephemeral lexical priming when starting a new thread.
    pub fn clear_discourse_memory(&mut self) {
        self.discourse_memory.clear();
        self.memory.clear_lexical_priming();
    }

    /// Enables or disables Milestone 97 dialogue state, lexical priming, deixis, contrast repair,
    /// and uncertainty-gated clarification (used by `bench dialogue --baseline` for A/B deltas).
    pub fn set_dialogue_m97_enabled(&mut self, enabled: bool) {
        self.dialogue_m97_enabled = enabled;
    }

    /// Mounts an optional detached Neural Wernicke multi-turn dialogue-act & span head (`M98`).
    pub fn with_wernicke(mut self, wernicke: crate::wernicke::WernickeHead) -> Self {
        self.wernicke = Some(wernicke);
        self
    }

    pub fn with_discourse_director(
        mut self,
        director: crate::discourse_director::DiscourseDirector,
    ) -> Self {
        self.discourse_director = Some(std::sync::Arc::new(director));
        self
    }

    pub fn discourse_director(
        &self,
    ) -> Option<&std::sync::Arc<crate::discourse_director::DiscourseDirector>> {
        self.discourse_director.as_ref()
    }

    pub fn with_think_more_sketch_renderer(
        mut self,
        renderer: crate::discourse_director::ThinkMoreSketchRenderer,
    ) -> Self {
        self.think_more_sketch_renderer = Some(std::sync::Arc::new(std::sync::Mutex::new(renderer)));
        self
    }

    pub fn set_think_more_sketch_renderer(
        &mut self,
        renderer: Option<crate::discourse_director::ThinkMoreSketchRenderer>,
    ) {
        self.think_more_sketch_renderer =
            renderer.map(|r| std::sync::Arc::new(std::sync::Mutex::new(r)));
    }

    pub fn has_think_more_sketch_renderer(&self) -> bool {
        self.think_more_sketch_renderer.is_some()
    }

    pub(crate) fn invoke_think_more_sketch_renderer(
        &self,
        modality: crate::multimodal_monitor::SketchModality,
        slots_flat: &[f32],
        target_z: &[f32],
        seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        let arc = self.think_more_sketch_renderer.as_ref()?;
        let mut guard = arc.lock().ok()?;
        Some(guard(modality, slots_flat, target_z, seed))
    }

    pub fn last_thought_trajectory(
        &self,
    ) -> Option<crate::discourse_planner::ThoughtTrajectorySummary> {
        self.last_thought_trajectory
    }

    /// Runs a bounded (`K <= 6`), **silent and quarantined** (`is_imagination = true`, `M67`)
    /// background discourse rumination trajectory using `DiscourseDirector` (`M109`, `R-272`).
    /// Never mutates `AssociativeMemory`, `AffectModule`, or emits external speech.
    pub fn ruminate_discourse_background(
        &mut self,
        lang: &LanguageTag,
        seed_text: &str,
    ) -> Result<crate::discourse_director::DiscourseTrajectory, WorkspaceError> {
        let director = self.discourse_director.clone().ok_or_else(|| {
            WorkspaceError::Store("no DiscourseDirector loaded on CognitiveEngine".to_string())
        })?;
        let dim = director.dim();
        let z_anchor = if let Some(ref enc) = self.contextual_text {
            enc.encode_sentences(&[seed_text.to_string()], &self.device)
                .ok()
                .and_then(|v| v.into_iter().next())
                .filter(|v| v.len() == dim)
                .unwrap_or_else(|| {
                    neuroaxis_core::deterministic_unit_vec(
                        neuroaxis_core::stable_hash(format!("dmn:{seed_text}").as_bytes()),
                        dim,
                    )
                })
        } else {
            neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(format!("dmn:{seed_text}").as_bytes()),
                dim,
            )
        };
        let initial_slots = self.cached_slots_flat.clone();
        let lang_str = lang.as_str().to_string();
        let affect_snap = self.affect.last_snapshot();
        let dev = self.device.clone();

        let _ = &lang_str;
        // Read-only hippocampal lookup closure: zero mutation to memory or affect.
        let mem = &self.memory;
        let vram = &self.vram_index;
        crate::discourse_director::run_anchored_discourse_rollout(
            &director,
            &initial_slots,
            &z_anchor,
            true,
            &dev,
            |_step, z_pred| {
                let top = vram
                    .search_semantic_topk(z_pred, 1, 0.1)
                    .ok()?
                    .into_iter()
                    .next()?;
                let (cid, _sim) = top;
                let emb = mem.concept_embedding(cid)?.to_vec();
                let label = mem.label_for(cid, lang);
                let mut strict = Vec::new();
                if neuroaxis_core::is_strict_verbatim_candidate(&label) {
                    strict.push(label.clone());
                }
                let intent = neuroaxis_core::SpeakIntent {
                    target_lang: lang.clone(),
                    strict_verbatim: strict,
                    affect_tone_hint: neuroaxis_core::AffectToneHint::from_public_affect(
                        &affect_snap,
                        0.5,
                        neuroaxis_core::honest_affect_mood_label(&affect_snap),
                    ),
                    topic: Some(label),
                    ..neuroaxis_core::SpeakIntent::default()
                };
                Some((intent, emb))
            },
        )
    }

    /// Strictly read-only semantic recall around `query` (uses GPU `VramMemoryIndex` first,
    /// falling back to CPU `AssociativeMemory::recall` when the index returns no hits).
    /// Never mutates memory, episodes, synapses, or affect (`M109`).
    pub fn recall_semantic_readonly(
        &self,
        query: &[f32],
        top_k: usize,
        min_sim: f32,
    ) -> Vec<(ConceptId, f32)> {
        if query.is_empty() || top_k == 0 {
            return Vec::new();
        }
        if let Ok(hits) = self.vram_index.search_semantic_topk(query, top_k, min_sim) {
            if !hits.is_empty() {
                return hits;
            }
        }
        let (_, cpu_hits) = self.memory.recall(query, &[], &self.preferred_lang, top_k);
        cpu_hits
            .into_iter()
            .filter_map(|(cid, _, sim)| (sim >= min_sim).then_some((cid, sim)))
            .collect()
    }

    /// Returns `true` when offline bulk corpus study mode is active.
    pub fn is_corpus_study_mode(&self) -> bool {
        self.corpus_study_mode
    }

    /// Read-only access to the mounted Neural Wernicke head, if any (`M98`).
    pub fn wernicke(&self) -> Option<&crate::wernicke::WernickeHead> {
        self.wernicke.as_ref()
    }

    /// Read-only access to the selective mental sketchpad (`M113`, `R-272`).
    pub fn mental_sketchpad(&self) -> &crate::multimodal_monitor::MentalSketchpad {
        &self.mental_sketchpad
    }

    /// Mutable access to configure the selective mental sketchpad (`M113`, `R-272`).
    pub fn mental_sketchpad_mut(&mut self) -> &mut crate::multimodal_monitor::MentalSketchpad {
        &mut self.mental_sketchpad
    }

    /// Triggers a selective, cooldown-bounded, uncertainty-gated **read-only** mental sketch
    /// (`M113`, `R-272`). Never mutates `AssociativeMemory`, `EpisodicMemory`, or `JEPA` weights,
    /// and is hard-blocked when `in_latent_rollout == true`.
    #[allow(clippy::too_many_arguments)]
    pub fn trigger_read_only_mental_sketch<F>(
        &mut self,
        turn_id: u64,
        modality: crate::multimodal_monitor::SketchModality,
        uncertainty: f32,
        in_latent_rollout: bool,
        target_z: &[f32],
        render_and_score: F,
    ) -> crate::multimodal_monitor::MentalSketchOutcome
    where
        F: FnOnce() -> crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>,
    {
        self.mental_sketchpad.maybe_sketch_read_only(
            turn_id,
            self.epoch,
            uncertainty,
            in_latent_rollout,
            modality,
            target_z,
            &self.memory,
            &self.preferred_lang,
            render_and_score,
        )
    }

    /// Selects a perceptual imagination modality for System-2 deliberative sketching (`M123-7`).
    ///
    /// Hard-blocks inside latent rollouts, below the uncertainty threshold, or on zero-norm
    /// targets. When an [`HostOutputRouterCache`] is attached, respects `Silent` inhibition and
    /// routes via the router's softmax probabilities (`>= 0.20` on slot 7 for audio or slots
    /// 4/5 for visual/spatial imagination), falling back to the dominant non-text modality
    /// provenance of matching recent episodes when the router is absent or neutral.
    pub fn select_deliberative_sketch_modality(
        &self,
        uncertainty: f32,
        in_latent_rollout: bool,
        target_z: &[f32],
    ) -> Option<crate::multimodal_monitor::SketchModality> {
        use crate::multimodal_monitor::SketchModality;
        if in_latent_rollout
            || !uncertainty.is_finite()
            || uncertainty < self.mental_sketchpad.config.uncertainty_threshold
            || target_z.len() != self.config.dim
            || neuroaxis_core::l2_norm(target_z) <= 1e-6
        {
            return None;
        }

        let mut vis_score = 0.0_f32;
        let mut aud_score = 0.0_f32;
        let vis_mod = ModalityId::vision();
        let vid_mod = ModalityId::video();
        let aud_mod = ModalityId::audio();
        for ep in self.memory.episodes().iter().rev().take(64) {
            if ep.context_vec.len() != target_z.len() {
                continue;
            }
            let sim = neuroaxis_core::cosine_similarity(target_z, &ep.context_vec);
            if !sim.is_finite() || sim <= 0.15 {
                continue;
            }
            if ep.modalities.iter().any(|m| m == &vis_mod || m == &vid_mod) {
                vis_score += sim;
            }
            if ep.modalities.iter().any(|m| m == &aud_mod) {
                aud_score += sim;
            }
        }

        if let Some(router) = self.output_router.as_ref() {
            let cues = PolicyCueFeatures {
                is_idle: 0.0,
                has_text: 1.0,
                has_visual: if vis_score > 0.0 { 1.0 } else { 0.0 },
                unknown_ratio: uncertainty.clamp(0.0, 1.0),
                surprise_norm: uncertainty.clamp(0.0, 1.0),
                top_active_strength: 0.5,
                top_recall_strength: vis_score.max(aud_score).clamp(0.0, 1.0),
                idle_streak_norm: 0.0,
            };
            if let Ok(logits) = router.infer_logits(
                &self.cached_workspace_summary,
                &self.cached_context_state,
                cues,
            ) {
                let probs = crate::output_router::softmax_channels(&logits);
                let silent_p = probs[DecoderChannelKind::Silent.index()];
                if silent_p >= router.config().silent_inhibit_threshold {
                    return None;
                }
                let audio_p = probs[DecoderChannelKind::SoundImagination.index()];
                let visual_p = probs[DecoderChannelKind::VisualImagination.index()];
                const SKETCH_ROUTER_THRESHOLD: f32 = 0.20;
                if audio_p >= SKETCH_ROUTER_THRESHOLD || visual_p >= SKETCH_ROUTER_THRESHOLD {
                    return Some(if audio_p > visual_p {
                        SketchModality::Audio
                    } else {
                        SketchModality::Visual
                    });
                }
            }
        }

        if vis_score > 0.0 || aud_score > 0.0 {
            Some(if aud_score > vis_score {
                SketchModality::Audio
            } else {
                SketchModality::Visual
            })
        } else {
            None
        }
    }

    /// Deliberative System-2 entry point for read-only visual/auditory mental sketching (`M123-7`).
    /// Returns `None` when the `OutputRouter`/provenance gate selects no perceptual modality.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_deliberative_mental_sketch<F>(
        &mut self,
        turn_id: u64,
        uncertainty: f32,
        in_latent_rollout: bool,
        target_z: &[f32],
        render_and_score: F,
    ) -> Option<(
        crate::multimodal_monitor::SketchModality,
        crate::multimodal_monitor::MentalSketchOutcome,
    )>
    where
        F: FnOnce(
            crate::multimodal_monitor::SketchModality,
        ) -> crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>,
    {
        let modality =
            self.select_deliberative_sketch_modality(uncertainty, in_latent_rollout, target_z)?;
        let out = self.trigger_read_only_mental_sketch(
            turn_id,
            modality,
            uncertainty,
            in_latent_rollout,
            target_z,
            || render_and_score(modality),
        );
        Some((modality, out))
    }

    /// Compile-time read-only variant of [`Self::maybe_deliberative_mental_sketch`] (`M124-6`)
    /// using an external [`MentalSketchpad`] so subscribers holding `&CognitiveEngine` (such as
    /// `TextVocoderPipeline` during `ThinkMore`) cannot mutate `AssociativeMemory` or `WorkspaceModel`.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_deliberative_mental_sketch_readonly<F>(
        &self,
        pad: &mut crate::multimodal_monitor::MentalSketchpad,
        turn_id: u64,
        uncertainty: f32,
        in_latent_rollout: bool,
        target_z: &[f32],
        render_and_score: F,
    ) -> Option<(
        crate::multimodal_monitor::SketchModality,
        crate::multimodal_monitor::MentalSketchOutcome,
    )>
    where
        F: FnOnce(
            crate::multimodal_monitor::SketchModality,
        ) -> crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>,
    {
        let modality =
            self.select_deliberative_sketch_modality(uncertainty, in_latent_rollout, target_z)?;
        let out = pad.maybe_sketch_read_only(
            turn_id,
            self.epoch,
            uncertainty,
            in_latent_rollout,
            modality,
            target_z,
            &self.memory,
            &self.preferred_lang,
            || render_and_score(modality),
        );
        Some((modality, out))
    }

    /// `SelfModel` confidence floor for trusting Neural Wernicke parses (`M98`, adapted from PR #6).
    pub fn dialogue_confidence_floor(&self) -> f32 {
        (1.0 - self.self_model.recheck_uncertainty_threshold).clamp(0.45, 0.85)
    }

    /// Read-only access to the rolling multi-turn [`DiscourseMemory`] (`M97`).
    pub fn discourse_memory(&self) -> &DiscourseMemory {
        &self.discourse_memory
    }

    /// Read-only access to the most recent structured [`MemoryQaResult`] emitted by the last turn (`M108`).
    pub fn last_qa_result(&self) -> Option<&crate::qa::MemoryQaResult> {
        self.last_qa_result.as_ref()
    }

    /// Builds an explicit, ToM-unfolded [`neuroaxis_core::ThoughtIR`] read-only from the
    /// finalized telemetry of a turn (`M125-1` / `M109` trajectory). Zero mutations to memory or
    /// workspace state; runs an ephemeral `MentalSketchpad` only if a sketch renderer is attached.
    pub fn build_thought_ir(
        &self,
        telemetry: &EpochTelemetry,
        raw_user_text: &str,
        listener_id: Option<ConceptId>,
    ) -> neuroaxis_core::ThoughtIR {
        let thought = neuroaxis_core::ThoughtState {
            epoch: telemetry.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: self.preferred_lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: self.sleep_cycles,
            telemetry: telemetry.clone(),
            context_state: self.cached_context_state.clone(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };
        let mut ephemeral_pad = self
            .has_think_more_sketch_renderer()
            .then(crate::multimodal_monitor::MentalSketchpad::default);
        crate::discourse_planner::plan_thought_ir_trajectory_for_thought(
            self,
            &thought,
            raw_user_text,
            listener_id,
            ephemeral_pad.as_mut(),
            None,
        )
        .ir
    }

    /// Runs the full `M109` `DiscourseDirector` ↔ Hippocampus + `M124-6` persistent
    /// `MentalSketchpad` trajectory using compile-time read-only `&CognitiveEngine`, recording
    /// [`Self::last_thought_trajectory`] for inspection and downstream realizers.
    pub fn build_thought_ir_trajectory(
        &mut self,
        telemetry: &EpochTelemetry,
        raw_user_text: &str,
        listener_id: Option<ConceptId>,
    ) -> crate::discourse_planner::PlannedThoughtTrajectory {
        let thought = neuroaxis_core::ThoughtState {
            epoch: telemetry.epoch,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: self.preferred_lang.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: self.sleep_cycles,
            telemetry: telemetry.clone(),
            context_state: self.cached_context_state.clone(),
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };
        let mut pad = std::mem::replace(
            &mut self.mental_sketchpad,
            crate::multimodal_monitor::MentalSketchpad::new(Default::default()),
        );
        let planned = crate::discourse_planner::plan_thought_ir_trajectory_for_thought(
            self,
            &thought,
            raw_user_text,
            listener_id,
            Some(&mut pad),
            None,
        );
        self.mental_sketchpad = pad;
        self.last_thought_trajectory = Some(planned.summary);
        planned
    }

    #[cfg(test)]
    pub(crate) fn set_last_qa_result_for_test(&mut self, qa: Option<crate::qa::MemoryQaResult>) {
        self.last_qa_result = qa;
    }

    #[cfg(test)]
    pub(crate) fn discourse_memory_mut(&mut self) -> &mut DiscourseMemory {
        &mut self.discourse_memory
    }

    /// Registers stable dialogue agent concepts (`user_speaker`, `neuroaxis_self`) once and binds
    /// them into both [`DiscourseMemory`] and [`EpistemicWorldState`] (`M62` ToM, `M97`).
    pub fn ensure_dialogue_agents(&mut self) {
        let dim = self.memory.dim().max(1);
        let en = LanguageTag::en();
        if self.discourse_memory.current_speaker().is_none() {
            let cid = self
                .memory
                .resolve_lexeme(&en, "user_speaker")
                .first()
                .map(|&(c, _)| self.memory.canonical_id(c))
                .or_else(|| {
                    let emb = neuroaxis_core::deterministic_unit_vec(
                        neuroaxis_core::stable_hash(b"m97:agent:user_speaker"),
                        dim,
                    );
                    self.memory
                        .insert_concept(
                            neuroaxis_core::SemanticCategory::PhysicalObject,
                            PartOfSpeech::ProperNoun,
                            Some("Active conversational speaker (1st-person deixis)".to_string()),
                            emb,
                            None,
                            self.epoch,
                        )
                        .ok()
                        .inspect(|&id| {
                            self.memory.bind_lexeme_hebbian("user_speaker", en.clone(), id, 1.0);
                            self.memory.set_canonical_label(id, en.clone(), "user_speaker");
                        })
                });
            if let Some(id) = cid {
                self.memory.epistemic_state_mut().register_agent(id);
                self.discourse_memory
                    .set_current_speaker(id, "user_speaker".to_string());
            }
        }
        if self.discourse_memory.self_agent().is_none() {
            let cid = self
                .memory
                .resolve_lexeme(&en, "neuroaxis_self")
                .first()
                .map(|&(c, _)| self.memory.canonical_id(c))
                .or_else(|| {
                    let emb = neuroaxis_core::deterministic_unit_vec(
                        neuroaxis_core::stable_hash(b"m97:agent:neuroaxis_self"),
                        dim,
                    );
                    self.memory
                        .insert_concept(
                            neuroaxis_core::SemanticCategory::Abstract,
                            PartOfSpeech::ProperNoun,
                            Some("System self-model agent (2nd-person deixis)".to_string()),
                            emb,
                            None,
                            self.epoch,
                        )
                        .ok()
                        .inspect(|&id| {
                            self.memory
                                .bind_lexeme_hebbian("neuroaxis_self", en.clone(), id, 1.0);
                            self.memory
                                .set_canonical_label(id, en.clone(), "neuroaxis_self");
                        })
                });
            if let Some(id) = cid {
                self.memory.epistemic_state_mut().register_agent(id);
                self.discourse_memory
                    .set_self_agent(id, "neuroaxis_self".to_string());
            }
        }
    }

    /// Clears transient context completely when switching between unattended `Corpus` curriculum
    /// study and interactive `HumanDirect` chat so neither stream bleeds working activations,
    /// discourse antecedents, JEPA wake windows, or cached slow-slot vectors into the other.
    pub fn isolate_context_boundary(&mut self) {
        self.memory.begin_new_document();
        self.working_activations.clear();
        self.discourse_memory.clear();
        self.memory.clear_lexical_priming();
        self.plasticity.flush_document_boundary();
        self.cached_workspace_summary.fill(0.0);
        self.cached_context_state.fill(0.0);
        self.cached_prev_pred.fill(0.0);
        self.cached_prev_pred_branches.clear();
        self.last_epistemic_dispersion = 0.0;
        self.last_thought_trajectory = None;
        self.physics_world.reset_trajectory();
        self.recent_active_abstractions.clear();
        self.last_jepa1_reflex = None;
        self.last_jepa1_fallback = None;
        self.cached_prev_sensory.fill(0.0);
        self.cached_slots_flat.fill(0.0);
        self.pending_action_cond = None;
        self.slots = Tensor::<2>::zeros(
            [self.config.num_slots.max(1), self.config.dim],
            &self.device,
        );
        if let Some(ref mut hfp) = self.host_fast_path {
            hfp.slots = Tensor::<2>::zeros(
                [self.config.num_slots.max(1), self.config.dim],
                &hfp.device,
            );
        }
    }

    /// Resets document-scoped transient state (coreference antecedents, open JEPA trajectory
    /// segment, residual surface activations) at an independent curriculum item or stream switch.
    pub fn end_document_boundary(&mut self) {
        self.memory.begin_new_document();
        self.discourse_memory.clear();
        self.plasticity.flush_document_boundary();
        self.working_activations.retain(|_, v| {
            *v *= 0.25;
            *v >= 0.08
        });
        self.cached_prev_sensory.fill(0.0);
        self.pending_action_cond = None;
    }

    /// Immutable access to the self-supervised multilingual frame learner.
    pub fn frame_learner(&self) -> &SyntacticFrameLearner {
        &self.frame_learner
    }

    /// Mutable access to the self-supervised multilingual frame learner.
    pub fn frame_learner_mut(&mut self) -> &mut SyntacticFrameLearner {
        &mut self.frame_learner
    }

    /// Cumulative selection counts across epochs per [`SpecialistKind::index`].
    pub fn rim_activation_counts(&self) -> [u64; NUM_SPECIALISTS] {
        self.rim_activation_counts
    }

    /// Overrides the offline sleep consolidation parameters.
    pub fn with_sleep_config(mut self, sleep_config: SleepConfig) -> Self {
        self.sleep_config = sleep_config;
        self
    }

    /// Immutable access to the offline sleep consolidation parameters.
    pub fn sleep_config(&self) -> &SleepConfig {
        &self.sleep_config
    }

    /// Current epoch counter.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Immutable access to associative memory.
    pub fn memory(&self) -> &AssociativeMemory {
        &self.memory
    }

    /// Mutable access to associative memory.
    pub fn memory_mut(&mut self) -> &mut AssociativeMemory {
        &mut self.memory
    }

    /// Immutable access to the GPU-resident concept & episodic vector index.
    pub fn vram_index(&self) -> &VramMemoryIndex {
        &self.vram_index
    }

    /// Queries the dedicated GPU per-modality prototype table for `modality` without
    /// interference from taxonomic text embeddings, resolving canonical `ConceptId`s.
    pub fn search_modality_vram(
        &self,
        modality: &ModalityId,
        query_vec: &[f32],
        top_k: usize,
        min_sim: f32,
    ) -> Result<Vec<(ConceptId, f32)>, WorkspaceError> {
        self.vram_index
            .search_modality_topk(modality, query_vec, top_k, min_sim)
    }

    /// Total offline sleep consolidation cycles completed.
    pub fn sleep_cycles(&self) -> u64 {
        self.sleep_cycles
    }

    /// Number of consecutive `SensoryInput::Idle` ticks observed so far.
    pub fn idle_streak(&self) -> u64 {
        self.idle_streak
    }

    /// Active inference device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Explicitly marks `a` and `b` as the same real-world referent so the next sleep unifies them.
    pub fn teach_identity(&mut self, a: ConceptId, b: ConceptId) -> bool {
        self.memory.record_explicit_identity(a, b, self.epoch)
    }

    /// Persistent slow-slot conceptual context readout from the most recent epoch (`[dim]`).
    pub fn context_state(&self) -> &[f32] {
        &self.cached_context_state
    }

    /// Mean Global Workspace slot summary vector from the most recent epoch (`[dim]`).
    pub fn workspace_summary(&self) -> &[f32] {
        &self.cached_workspace_summary
    }

    /// Flattened `[num_slots * dim]` Global Workspace slot states from the most recent epoch.
    pub fn cached_slots_flat(&self) -> &[f32] {
        &self.cached_slots_flat
    }

    /// Scales RIM `workspace_write` contribution into Global Workspace inputs (`0.0` = ablation).
    pub fn with_rim_write_scale(mut self, scale: f32) -> Self {
        self.rim_write_scale = scale.clamp(0.0, 2.0);
        self
    }

    /// Updates the RIM `workspace_write` contribution scale (`0.0` = ablation).
    pub fn set_rim_write_scale(&mut self, scale: f32) {
        self.rim_write_scale = scale.clamp(0.0, 2.0);
    }

    /// Current RIM `workspace_write` contribution scale.
    pub fn rim_write_scale(&self) -> f32 {
        self.rim_write_scale
    }

    /// Number of sleep cycles rolled back by the retention safety gate.
    pub fn retention_rollbacks(&self) -> u64 {
        self.retention_gate.rollback_count()
    }

    /// Most recent post-sleep retention evaluation report, if any sleep cycle ran.
    pub fn last_retention_report(&self) -> Option<&SleepRetentionReport> {
        self.last_retention_report.as_ref()
    }

    /// Arms a one-shot synthetic drift injection right before the next post-sleep retention check.
    pub fn inject_synthetic_sleep_drift_once(&mut self) {
        self.retention_gate.inject_synthetic_drift_once();
    }

    /// Overrides the post-sleep retention gate thresholds.
    pub fn set_retention_config(&mut self, cfg: SleepRetentionConfig) {
        self.retention_gate.set_config(cfg);
    }

    /// Read-only access to the live session `EpisodicConstructionBank` (`M99`/`M100`).
    pub fn construction_bank(&self) -> &EpisodicConstructionBank {
        &self.construction_bank
    }

    /// Mutable access to the live session `EpisodicConstructionBank` (`M99`/`M100`).
    pub fn construction_bank_mut(&mut self) -> &mut EpisodicConstructionBank {
        &mut self.construction_bank
    }

    /// Installs a loaded `EpisodicConstructionBank`, always refreshing held-out eval exclusions.
    pub fn set_construction_bank(&mut self, mut bank: EpisodicConstructionBank) {
        bank.load_default_eval_exclusions();
        self.construction_bank = bank;
    }

    /// Returns the active `M100` conversational consolidation thresholds.
    pub fn conversational_consolidation_config(&self) -> &ConversationalConsolidationConfig {
        &self.conversational_consolidation_config
    }

    /// Read-only access to the `M112` interactive style recast & halting preference state.
    pub fn style_recast_state(&self) -> &crate::style_consolidation::StyleRecastState {
        &self.style_recast_state
    }

    /// Mutable access to the `M112` interactive style recast & halting preference state.
    pub fn style_recast_state_mut(&mut self) -> &mut crate::style_consolidation::StyleRecastState {
        &mut self.style_recast_state
    }

    /// Installs a loaded `M112` `StyleRecastState`.
    pub fn set_style_recast_state(&mut self, state: crate::style_consolidation::StyleRecastState) {
        self.style_recast_state = state;
    }

    /// Read-only access to the consolidated `DiscourseDirectorHaltingPrefs` (`M112`).
    pub fn halting_prefs(&self) -> &crate::style_consolidation::DiscourseDirectorHaltingPrefs {
        &self.style_recast_state.halting_prefs
    }

    /// Quarantines a verified external human conversational turn for later sleep consolidation (`M100`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_verified_dialogue_turn(
        &mut self,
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
        self.construction_bank.quarantine_verified_turn(
            &self.conversational_consolidation_config,
            is_external_human,
            epoch,
            lang,
            act,
            affect,
            confidence,
            raw_user_text,
            rendered_reply,
            copy_spans,
            round_trip_cosine,
            plane3_fidelity,
            provenance,
        )
    }

    /// Induces a **user-taught** bi-directional construction (`M106`, `R-147`/`R-262`) directly
    /// into `self.construction_bank`'s quarantine so new languages can immediately generate and
    /// comprehend without touching frozen `.bpk` weights.
    pub fn teach_language_utterance(
        &mut self,
        lang: &LanguageTag,
        text: &str,
        subj_surface: &str,
        obj_surface: &str,
        relation: SemanticRelationKind,
    ) -> QuarantineAdmissionResult {
        let spans = vec![subj_surface.trim().to_string(), obj_surface.trim().to_string()];
        self.construction_bank.quarantine_user_taught_construction(
            &self.conversational_consolidation_config,
            true,
            self.epoch,
            lang.as_str(),
            DialogueAct::Teach,
            AffectBucket::Neutral,
            ConfidenceBucket::High,
            text,
            &spans,
            Some(relation),
        )
    }

    /// Enables or disables unattended corpus provenance (`RelationSource::Corpus`) for `step` /
    /// `step_paragraph` calls (interactive `HumanDirect` callers use `step_with_source`).
    pub fn set_corpus_study_mode(&mut self, enabled: bool) {
        self.corpus_study_mode = enabled;
    }

    /// Default typed-relation provenance used by [`CognitiveEngine::step`] when no explicit source
    /// is supplied.
    pub fn relation_source(&self) -> RelationSource {
        if self.corpus_study_mode {
            RelationSource::Corpus
        } else {
            RelationSource::HumanDirect
        }
    }

    /// Advances the stream of consciousness by one epoch using default provenance.
    pub fn step(&mut self, input: SensoryInput) -> Result<EpochTelemetry, WorkspaceError> {
        let src = self.relation_source();
        self.step_with_source(input, src)
    }

    /// Advances the stream of consciousness by one epoch with explicit typed-relation provenance.
    pub fn step_with_source(
        &mut self,
        input: SensoryInput,
        source: RelationSource,
    ) -> Result<EpochTelemetry, WorkspaceError> {
        self.step_internal(input, source, None)
    }

    /// Advances the stream of consciousness by one epoch with an explicit elapsed `dt_secs`.
    pub fn step_with_dt(
        &mut self,
        input: SensoryInput,
        dt_secs: f32,
    ) -> Result<EpochTelemetry, WorkspaceError> {
        let src = self.relation_source();
        self.step_with_source_and_dt(input, src, dt_secs)
    }

    /// Advances the stream of consciousness by one epoch with explicit provenance and `dt_secs`.
    pub fn step_with_source_and_dt(
        &mut self,
        input: SensoryInput,
        source: RelationSource,
        dt_secs: f32,
    ) -> Result<EpochTelemetry, WorkspaceError> {
        self.step_internal(input, source, Some(dt_secs))
    }

    fn resolve_step_clock(&mut self, override_dt_secs: Option<f32>) -> (u64, f32, bool) {
        if let Some(raw_dt) = override_dt_secs {
            let dt = if raw_dt.is_finite() {
                raw_dt.clamp(0.001, 604_800.0)
            } else {
                self.nominal_tick_secs
            };
            let base = self.manual_clock_secs.unwrap_or(self.last_step_clock_secs);
            let next = base + f64::from(dt);
            self.manual_clock_secs = Some(next);
            self.last_step_clock_secs = next;
            self.pending_restart_gap_secs = None;
            let now_unix = next.max(0.0).round() as u64;
            return (now_unix, dt, dt >= 60.0);
        }

        if let Some(clock_f64) = self.manual_clock_secs {
            let (dt, is_gap) = if let Some(gap) = self.pending_restart_gap_secs.take() {
                (gap.clamp(0.001, 604_800.0), gap >= 60.0)
            } else if clock_f64 > self.last_step_clock_secs {
                let d = ((clock_f64 - self.last_step_clock_secs) as f32).clamp(0.001, 604_800.0);
                (d, d >= 60.0)
            } else {
                (self.nominal_tick_secs, false)
            };
            self.last_step_clock_secs = clock_f64;
            let now_unix = clock_f64.max(0.0).round() as u64;
            return (now_unix, dt, is_gap);
        }

        let now_unix = current_unix_secs();
        let now_inst = std::time::Instant::now();
        let (dt, is_gap) = if let Some(gap) = self.pending_restart_gap_secs.take() {
            (gap.clamp(0.001, 604_800.0), gap >= 60.0)
        } else if let Some(prev_inst) = self.last_step_instant {
            let raw = now_inst.duration_since(prev_inst).as_secs_f32();
            let d = if self.real_time_subsecond_dt {
                raw.clamp(0.001, 604_800.0)
            } else {
                raw.max(self.nominal_tick_secs).clamp(0.001, 604_800.0)
            };
            (d, d >= 60.0)
        } else {
            (self.nominal_tick_secs, false)
        };
        self.last_step_instant = Some(now_inst);
        self.last_step_clock_secs = now_unix as f64;
        (now_unix, dt, is_gap)
    }

    fn step_internal(
        &mut self,
        input: SensoryInput,
        source: RelationSource,
        override_dt_secs: Option<f32>,
    ) -> Result<EpochTelemetry, WorkspaceError> {
        let (now_unix_secs, dt_secs, is_restart_gap) = self.resolve_step_clock(override_dt_secs);
        self.memory.record_observed_unix_secs(now_unix_secs);
        self.last_relational_derivations.clear();

        let is_pure_inner_voice = match &input {
            SensoryInput::PerceptualFrame(f) => f.modality == ModalityId::inner_voice(),
            SensoryInput::MultiFrame(fs) => {
                !fs.is_empty() && fs.iter().all(|f| f.modality == ModalityId::inner_voice())
            }
            _ => false,
        };

        let is_pure_imagination = match &input {
            SensoryInput::PerceptualFrame(f) => f.is_imagination,
            SensoryInput::MultiFrame(fs) => !fs.is_empty() && fs.iter().all(|f| f.is_imagination),
            _ => false,
        };

        if !matches!(input, SensoryInput::Idle) && !is_pure_inner_voice && !is_pure_imagination {
            if let Some(prev_src) = self.last_stimulus_source {
                if prev_src != source
                    && (prev_src == RelationSource::Corpus || source == RelationSource::Corpus)
                {
                    self.isolate_context_boundary();
                }
            }
            self.last_stimulus_source = Some(source);
        }

        self.epoch = self.epoch.saturating_add(1);
        let dim = self.config.dim;

        // 1. Reuse cached device summary & previous prediction (avoids start-of-step GPU stalls).
        let workspace_summary = self.cached_workspace_summary.clone();

        // Continuous e^(-dt / tau) decay of short-term working activations.
        let decay = exponential_decay_factor(dt_secs, self.working_decay_tau_secs);
        self.working_activations.retain(|_, v| {
            *v *= decay;
            *v >= 0.12
        });

        let mut actions: Vec<CognitiveAction> = Vec::new();
        let mut direct_active: Vec<(ConceptId, f32)> = Vec::new();
        let mut is_idle = false;
        let mut is_inner_voice_tick = false;
        let mut is_imagination_tick = false;
        let mut has_text = false;
        let mut has_visual = false;
        let mut is_multimodal = false;
        let mut unknown_ratio = 0.0f32;
        let mut syntactic_vec = vec![0.0f32; dim];
        let mut visual_vec = vec![0.0f32; dim];
        let input_summary: String;
        let mut visual_part: Option<Vec<f32>> = None;
        let mut extra_perceptual_slots: Vec<Vec<f32>> = Vec::new();
        let mut contrast_correction_record: Option<neuroaxis_core::ContrastCorrectionRecord> = None;
        let mut qa_answer: Option<MemoryQaResult> = None;
        let mut negation_summary: Option<String> = None;
        let mut latest_episode_roles: Option<neuroaxis_core::EpisodeRoles> = None;
        let mut reasoning_chain: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
        let mut epoch_modalities: Vec<ModalityId> = Vec::new();

        match &input {
            SensoryInput::Idle => {
                is_idle = true;
                self.idle_streak = self.idle_streak.saturating_add(1);
                input_summary = "Idle (stream tick)".to_string();
            }
            SensoryInput::Utterance { lang, text } => {
                has_text = true;
                self.last_qa_result = None;
                epoch_modalities.push(ModalityId::text());
                self.idle_streak = 0;
                self.preferred_lang = lang.clone();
                input_summary = format!("Utterance({}): \"{}\"", lang, text);
                // Explicit System-2 declarative grammar teaching (`M42`, Ullman D/P).
                let taught_grammar_msg =
                    self.grammar_rules
                        .try_teach_grammar_rule(lang, text, self.epoch);
                let norm =
                    normalize_discourse_text_with_grammar(text, lang, false, &self.grammar_rules);
                let m97_active = self.dialogue_m97_enabled
                    && source == RelationSource::HumanDirect
                    && !self.is_sparse_language_for_immersion(lang);
                if m97_active {
                    self.memory.decay_lexical_priming(0.85);
                    let needs_deixis_agents = (self.discourse_memory.current_speaker().is_none()
                        || self.discourse_memory.self_agent().is_none())
                        && tokenize_words(&norm.normalized).iter().any(|t| {
                            matches!(
                                self.grammar_rules.lookup_pronoun(lang, t),
                                Some((
                                    crate::grammar_rules::PronounReferentClass::FirstPersonSpeaker
                                        | crate::grammar_rules::PronounReferentClass::SecondPersonSelf,
                                    _
                                ))
                            )
                        });
                    if needs_deixis_agents {
                        self.ensure_dialogue_agents();
                    }
                }
                let (resolved_text, coref_binds) = self
                    .discourse_memory
                    .resolve_pronouns_in_clause_with_grammar(
                        &norm.normalized,
                        lang,
                        &self.grammar_rules,
                    );
                let topic_vec: Vec<f32> = self.discourse_memory.active_topic_vec().to_vec();
                let topic_neighbors: Vec<(ConceptId, f32)> =
                    self.discourse_memory.active_topic_concepts().to_vec();
                let mut turn_primed_surfaces: Vec<(ConceptId, LanguageTag, String)> = Vec::new();
                if m97_active
                    && !self.corpus_study_mode
                    && !is_inner_voice_tick
                    && crate::style_consolidation::parse_style_or_halting_directive(
                        lang.as_str(),
                        text,
                    )
                    .is_none()
                {
                    for tok in tokenize_words(&norm.normalized) {
                        if tok.chars().count() < 2
                            || self.grammar_rules.is_pronoun_or_interrogative(lang, &tok)
                            || self.grammar_rules.is_determiner(lang, &tok)
                            || self.grammar_rules.is_negation_cue(lang, &tok)
                            || self.grammar_rules.looks_like_question_cue_typo(lang, &tok)
                        {
                            continue;
                        }
                        if let Some(&(cid, _, _)) = self
                            .memory
                            .resolve_lexeme_with_topic(lang, &tok, None, &topic_vec, &topic_neighbors)
                            .first()
                        {
                            let canon = self.memory.canonical_id(cid);
                            self.memory.prime_lexeme(canon, lang.clone(), &tok, 1.0);
                            turn_primed_surfaces.push((canon, lang.clone(), tok));
                        }
                    }
                }
                let mut m97_parsed_act = DialogueAct::Unknown;
                let mut m97_claim: Option<(ConceptId, SemanticRelationKind, ConceptId)> = None;
                let mut wernicke_pred: Option<crate::wernicke::WernickePrediction> = None;
                if m97_active {
                    if let Some(ref w) = self.wernicke {
                        let prev_turns: Vec<String> = self
                            .discourse_memory
                            .recent_turns()
                            .iter()
                            .rev()
                            .take(3)
                            .map(|t| t.raw_text.clone())
                            .collect();
                        let floor = self.dialogue_confidence_floor();
                        if let Ok(pred) = w.predict_turn(
                            lang,
                            text,
                            &prev_turns,
                            self.contextual_text.as_ref(),
                            &self.device,
                        ) {
                            // Read-only SelfModel gating (adapted from PR #6; avoids circular
                            // self-reinforcement of Wernicke's own confidence into SelfModel).
                            if pred.calibrated_confidence >= floor {
                                m97_parsed_act = pred.act;
                                wernicke_pred = Some(pred);
                            }
                        }
                    }
                }
                let style_dir = if m97_active
                    && !self.corpus_study_mode
                    && !is_inner_voice_tick
                {
                    crate::style_consolidation::parse_style_or_halting_directive(
                        lang.as_str(),
                        text,
                    )
                } else {
                    None
                };
                let m97_repair = if m97_active && taught_grammar_msg.is_none() && style_dir.is_none() {
                    try_handle_contrast_repair(
                        &mut self.memory,
                        &self.discourse_memory,
                        lang,
                        text,
                        self.epoch,
                        &self.grammar_rules,
                    )
                    .or_else(|| {
                        let pred = wernicke_pred.as_ref()?;
                        if !matches!(
                            pred.act,
                            DialogueAct::LexicalCorrect | DialogueAct::FactualCorrect
                        ) {
                            return None;
                        }
                        let preferred = pred.span_text(crate::wernicke::WernickeSpanRole::PreferredForm)?;
                        let rejected = pred.span_text(crate::wernicke::WernickeSpanRole::RejectedForm);
                        try_handle_contrast_repair_from_spans(
                            &mut self.memory,
                            &self.discourse_memory,
                            lang,
                            pred.act,
                            &preferred,
                            rejected.as_deref(),
                            self.epoch,
                            &self.grammar_rules,
                        )
                    })
                } else {
                    None
                };
                if taught_grammar_msg.is_none()
                    && self.grammar_rules.has_morphosyntactic_rules_for(lang)
                {
                    let _ = self
                        .grammar_rules
                        .parse_clause_roles(lang, &resolved_text, self.epoch);
                }
                if taught_grammar_msg.is_none() && self.is_sparse_language_for_immersion(lang) {
                    const ONLINE_IMMERSION_MAX_CLAUSES: usize = 512;
                    let buf = self
                        .online_immersion_buffer
                        .entry(lang.clone())
                        .or_default();
                    let clauses =
                        segment_clauses_with_grammar(&norm.normalized, lang, &self.grammar_rules);
                    if clauses.is_empty() {
                        let clean = norm.normalized.trim();
                        if tokenize_words(clean).len() >= 2
                            && buf.last().map(String::as_str) != Some(clean)
                        {
                            if buf.len() >= ONLINE_IMMERSION_MAX_CLAUSES {
                                buf.remove(0);
                            }
                            buf.push(clean.to_string());
                        }
                    } else {
                        for cl in clauses {
                            let clean = cl.trim();
                            if tokenize_words(clean).len() >= 2
                                && buf.last().map(String::as_str) != Some(clean)
                            {
                                if buf.len() >= ONLINE_IMMERSION_MAX_CLAUSES {
                                    buf.remove(0);
                                }
                                buf.push(clean.to_string());
                            }
                        }
                    }
                }
                // Multi-turn clarification resolution (`M41`): concise reply right after AskQuestion.
                let mut clarification_handled = false;
                if let Some(pend) = self.pending_clarification.clone() {
                    if self.epoch.saturating_sub(pend.asked_epoch) <= 8 {
                        if let Some(target_term) = try_parse_clarification_reply(text, lang) {
                            if let Some((target_cid, _)) = self
                                .memory
                                .resolve_lexeme(lang, &target_term)
                                .into_iter()
                                .next()
                            {
                                let target_canon = self.memory.canonical_id(target_cid);
                                let subj_canon = self.memory.canonical_id(pend.concept_id);
                                if target_canon != subj_canon {
                                    let revised_provisional =
                                        self.memory.learn_definitional_relation(
                                            subj_canon,
                                            SemanticRelationKind::Hypernym,
                                            target_canon,
                                            0.45,
                                            self.epoch,
                                        );
                                    self.uncertain_encounters.remove(&subj_canon);
                                    self.vram_index.sync_modified_rows(&mut self.memory);
                                    direct_active.push((subj_canon, 1.0));
                                    direct_active.push((target_canon, 0.90));
                                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                                    if let Some(e) = self.memory.concept_embedding(subj_canon) {
                                        vec_parts.push((e, 1.0));
                                    }
                                    if let Some(e) = self.memory.concept_embedding(target_canon) {
                                        vec_parts.push((e, 0.9));
                                    }
                                    syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                                    unknown_ratio = 0.0;
                                    actions.push(CognitiveAction::LearnRelation {
                                        subject: subj_canon,
                                        subject_surface: pend.surface.clone(),
                                        relation: SemanticRelationKind::Hypernym,
                                        target: target_canon,
                                        target_surface: target_term,
                                        revised_provisional,
                                    });
                                    self.pending_clarification = None;
                                    clarification_handled = true;
                                }
                            }
                        }
                    } else {
                        self.pending_clarification = None;
                    }
                }
                // Plane-3 Verbatim Pointer/Copy Q&A (`M41`, See et al. 2017).
                let verbatim_qa = if !clarification_handled {
                    if let Some(wanted_kind) = detect_verbatim_query_kind(text) {
                        let q_key = if let Some(ref enc) = self.contextual_text {
                            enc.encode_sentences_with_lookup(
                                std::slice::from_ref(text),
                                |w| {
                                    self.memory
                                        .resolve_lexeme(lang, w)
                                        .first()
                                        .and_then(|&(c, _)| {
                                            self.memory.concept_embedding(self.memory.canonical_id(c))
                                        })
                                },
                                &self.device,
                            )
                            .ok()
                            .and_then(|mut v| v.pop())
                            .unwrap_or_else(|| workspace_summary.clone())
                        } else {
                            workspace_summary.clone()
                        };
                        let q_cids: Vec<ConceptId> = tokenize_words(text)
                            .iter()
                            .filter_map(|t| {
                                self.memory
                                    .resolve_lexeme(lang, t)
                                    .first()
                                    .map(|&(c, _)| self.memory.canonical_id(c))
                            })
                            .collect();
                        let zoom = (self.contextual_text.is_some() && self.sense_head.is_some())
                            .then_some(|query: &str, texts: &[&str]| {
                                let zoom = TextZoom {
                                    encoder: self.contextual_text.as_ref()?,
                                    head: self.sense_head.as_ref()?,
                                    device: &self.device,
                                };
                                let lookup = |w: &str| {
                                    if w.chars().count() < 3 {
                                        return None;
                                    }
                                    let cid = self
                                        .memory
                                        .resolve_lexeme(lang, w)
                                        .into_iter()
                                        .map(|(c, _)| self.memory.canonical_id(c))
                                        .find(|&c| {
                                            !self.memory.is_quarantined(c)
                                                && self
                                                    .memory
                                                    .concept(c)
                                                    .is_some_and(|n| !n.provisional)
                                        })?;
                                    self.memory.concept_embedding(cid)
                                };
                                zoom.score_texts(query, texts, lookup).ok()
                            });
                        self.text_detail_bank
                            .lookup_verbatim_for_query(
                                text,
                                &q_key,
                                &q_cids,
                                wanted_kind,
                                self.text_read_is_uncertain(),
                                zoom,
                            )
                            .map(|(span, src_raw)| MemoryQaResult {
                                kind: crate::qa::MemoryQueryKind::RecallEpisodic {
                                    modality_filter: Some(ModalityId::text()),
                                },
                                answer: format!(
                                    "exact {} from memory: {} (from: \"{}\")",
                                    span.kind.label(),
                                    span.text,
                                    src_raw
                                ),
                                active_concepts: q_cids
                                    .into_iter()
                                    .take(4)
                                    .map(|c| (c, 0.9))
                                    .collect(),
                                target_concept: None,
                                grounded: true,
                                polarity: None,
                            })
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut style_directive_handled = false;
                if let Some(directive) = style_dir {
                    style_directive_handled = true;
                    m97_parsed_act = DialogueAct::Teach;
                    unknown_ratio = 0.0;
                    let last_prompt = self
                        .discourse_memory
                        .recent_turns()
                        .back()
                        .map(|t| t.raw_text.clone())
                        .unwrap_or_default();
                    let last_reply = self
                        .last_qa_result
                        .as_ref()
                        .map(|q| q.answer.clone())
                        .unwrap_or_default();
                    match &directive {
                        crate::style_consolidation::StyleDirective::PhrasingRecast {
                            preferred_phrasing,
                        } => {
                            let (blocked, _) = crate::dialogue_bench::dialogue_eval_dedup_terms();
                            let _ = self.style_recast_state.record_recast(
                                lang.as_str(),
                                &last_prompt,
                                preferred_phrasing,
                                &last_reply,
                                Vec::new(),
                                self.epoch,
                                &blocked,
                            );
                        }
                        crate::style_consolidation::StyleDirective::HaltingPreference {
                            mode,
                        } => {
                            self.style_recast_state.record_halting_feedback(
                                lang.as_str(),
                                *mode,
                                self.epoch,
                            );
                        }
                    }
                    let ack =
                        crate::style_consolidation::style_directive_ack(lang.as_str(), &directive);
                    qa_answer = Some(crate::qa::MemoryQaResult {
                        kind: crate::qa::MemoryQueryKind::RecallEpisodic {
                            modality_filter: None,
                        },
                        answer: ack,
                        active_concepts: Vec::new(),
                        target_concept: None,
                        grounded: true,
                        polarity: None,
                    });
                    syntactic_vec = workspace_summary.clone();
                } else if let Some(ref gram_msg) = taught_grammar_msg {
                    unknown_ratio = 0.0;
                    qa_answer = Some(MemoryQaResult {
                        kind: crate::qa::MemoryQueryKind::RecallEpisodic {
                            modality_filter: Some(ModalityId::text()),
                        },
                        answer: gram_msg.clone(),
                        active_concepts: Vec::new(),
                        target_concept: None,
                        grounded: true,
                        polarity: None,
                    });
                } else if clarification_handled {
                    // Handled above via multi-turn clarification.
                } else if let Some(repair) = m97_repair {
                    m97_parsed_act = repair.act;
                    m97_claim = repair.learned_relation;
                    if let (Some((subj_c, rel_k, obj_c)), Some(rej)) =
                        (repair.learned_relation, repair.rejected_surface.clone())
                    {
                        let subj_lbl = self.memory.label_for(subj_c, lang).replace('_', " ");
                        let obj_lbl = repair
                            .preferred_surface
                            .clone()
                            .unwrap_or_else(|| self.memory.label_for(obj_c, lang).replace('_', " "));
                        contrast_correction_record =
                            Some(neuroaxis_core::ContrastCorrectionRecord {
                                subject: subj_lbl,
                                retracted_object: rej,
                                asserted_object: obj_lbl,
                                relation: rel_k,
                            });
                    }
                    direct_active.extend(repair.active_concepts.clone());
                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                    for &(cid, w) in &repair.active_concepts {
                        if let Some(emb) = self.memory.concept_embedding(cid) {
                            vec_parts.push((emb, w));
                        }
                    }
                    syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                    unknown_ratio = 0.0;
                    negation_summary = Some(repair.summary);
                } else if let Some(vqa) = verbatim_qa {
                    direct_active.extend(vqa.active_concepts.clone());
                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                    for &(cid, w) in &vqa.active_concepts {
                        if let Some(emb) = self.memory.concept_embedding(cid) {
                            vec_parts.push((emb, w));
                        }
                    }
                    syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                    unknown_ratio = 0.0;
                    qa_answer = Some(vqa);
                } else if let Some(tom_ans) = self.answer_tom_query(lang, &resolved_text) {
                    let mut act = Vec::new();
                    if let Some(c) = tom_ans.answer_concept {
                        act.push((c, 1.0));
                        direct_active.push((c, 1.0));
                    }
                    if let Some(emb) = tom_ans
                        .answer_concept
                        .and_then(|c| self.memory.concept_embedding(c))
                    {
                        syntactic_vec = l2_normalize(emb);
                    }
                    unknown_ratio = 0.0;
                    qa_answer = Some(MemoryQaResult {
                        kind: crate::qa::MemoryQueryKind::RecallEpisodic {
                            modality_filter: Some(ModalityId::text()),
                        },
                        answer: match tom_ans.decision.action {
                            neuroaxis_core::KnowDoAbstain::Answer => tom_ans.answer_surface,
                            neuroaxis_core::KnowDoAbstain::ReCheck => format!(
                                "uncertain ({}): {}",
                                tom_ans.decision.reason, tom_ans.answer_surface
                            ),
                            neuroaxis_core::KnowDoAbstain::Abstain => format!(
                                "I cannot confirm that reliably ({}).",
                                tom_ans.decision.reason
                            ),
                        },
                        active_concepts: act,
                        target_concept: tom_ans.answer_concept,
                        grounded: matches!(tom_ans.decision.action, neuroaxis_core::KnowDoAbstain::Answer),
                        polarity: None,
                    });
                } else if let Some(qa) =
                    crate::qa::try_answer_memory_query_with_grammar_and_topic(
                        &self.memory,
                        lang,
                        &resolved_text,
                        now_unix_secs,
                        &self.grammar_rules,
                        &topic_vec,
                        &topic_neighbors,
                    )
                {
                    direct_active.extend(qa.active_concepts.clone());
                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                    for &(cid, w) in &qa.active_concepts {
                        if let Some(emb) = self.memory.concept_embedding(cid) {
                            vec_parts.push((emb, w));
                        }
                    }
                    syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                    unknown_ratio = if qa.grounded { 0.0 } else { 0.5 };
                    if qa.grounded {
                        if let Some(target_cid) = qa.target_concept {
                            let trace = self.reason_multi_hop(target_cid, 4);
                            reasoning_chain = trace.reasoning_chain;
                        }
                    }
                    qa_answer = Some(qa);
                } else if m97_active
                    && (self.grammar_rules.is_social_or_greeting(lang, text)
                        || (m97_parsed_act == DialogueAct::Acknowledge
                            && tokenize_words(text).len() <= 12
                            && direct_active.is_empty()))
                {
                    m97_parsed_act = DialogueAct::Acknowledge;
                    unknown_ratio = 0.0;
                    if let Some((_, _)) = self.discourse_memory.self_agent() {
                        syntactic_vec = workspace_summary.clone();
                    }
                } else if m97_active
                    && (self.grammar_rules.is_followup_elaborate(lang, text)
                        || m97_parsed_act == DialogueAct::FollowUp)
                {
                    m97_parsed_act = DialogueAct::FollowUp;
                    unknown_ratio = 0.0;
                    if let Some((topic_cid, _)) = self.discourse_memory.last_topic() {
                        let canon = self.memory.canonical_id(*topic_cid);
                        direct_active.push((canon, 1.0));
                        if let Some(emb) = self.memory.concept_embedding(canon) {
                            syntactic_vec = l2_normalize(emb);
                        }
                    }
                } else if let Some(neg) =
                    crate::discourse::try_contradict_typed_relation_with_grammar_and_source(
                        &mut self.memory,
                        lang,
                        &resolved_text,
                        self.epoch,
                        source,
                        &self.grammar_rules,
                    )
                {
                    direct_active.extend(neg.active_concepts.clone());
                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                    for &(cid, w) in &neg.active_concepts {
                        if let Some(emb) = self.memory.concept_embedding(cid) {
                            vec_parts.push((emb, w));
                        }
                    }
                    syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                    unknown_ratio = 0.0;
                    negation_summary = Some(neg.summary);
                } else {
                    let dialogue_gate = if m97_active {
                        Some((&self.self_model, &self.grammar_rules))
                    } else {
                        None
                    };
                    let blended_ctx_hint = if topic_vec.len() == dim && l2_norm(&topic_vec) > 1e-4 {
                        if workspace_summary.len() == dim && l2_norm(&workspace_summary) > 1e-4 {
                            blend_unit_vecs(&[(&topic_vec, 0.75), (&workspace_summary, 0.25)], dim)
                        } else {
                            topic_vec.clone()
                        }
                    } else {
                        workspace_summary.clone()
                    };
                    let sense_zoom = match (&self.contextual_text, &self.sense_head) {
                        (Some(encoder), Some(head)) if source == RelationSource::HumanDirect => {
                            Some(TextZoom { encoder, head, device: &self.device })
                        }
                        _ => None,
                    };
                    let analysis =
                        SyntacticRelationalSpecialist::analyze_with_learner_source_gate_and_topic(
                            &mut self.memory,
                            lang,
                            &resolved_text,
                            &blended_ctx_hint,
                            None,
                            Some(&mut self.frame_learner),
                            self.epoch,
                            source,
                            dialogue_gate,
                            &topic_neighbors,
                            sense_zoom.as_ref(),
                        )?;
                    let zoomed_polysemy = analysis.zoomed_polysemy;
                    let has_learn_rel = analysis
                        .actions
                        .iter()
                        .any(|a| matches!(a, CognitiveAction::LearnRelation { .. }));
                    direct_active.extend(analysis.active_concepts);
                    actions.extend(analysis.actions);
                    syntactic_vec = analysis.syntactic_vec;
                    unknown_ratio = analysis.unknown_ratio;
                    if !analysis.episode_roles.is_empty() {
                        latest_episode_roles = Some(analysis.episode_roles);
                    }
                    if m97_active
                        && !analysis.uncertain_spans.is_empty()
                        && qa_answer.is_none()
                        && m97_parsed_act != DialogueAct::Acknowledge
                    {
                        m97_parsed_act = DialogueAct::Clarify;
                        let (span, unc) = &analysis.uncertain_spans[0];
                        let target_cid = direct_active
                            .first()
                            .map(|&(c, _)| self.memory.canonical_id(c))
                            .unwrap_or(ConceptId(0));
                        let q_text = if let Some(tmpl) =
                            self.grammar_rules.status_phrase(lang, "clarify_unknown")
                        {
                            tmpl.replace("{surf}", span)
                        } else {
                            format!("Could you clarify what \"{span}\" means?")
                        };
                        actions.push(CognitiveAction::AskQuestion {
                            target: target_cid,
                            question: q_text,
                            uncertainty: *unc,
                        });
                    }

                    for (cid, _, _) in coref_binds {
                        if let Some((_, cur_w)) = direct_active.iter_mut().find(|(id, _)| *id == cid) {
                            *cur_w = (*cur_w).max(1.10);
                        } else {
                            direct_active.push((cid, 1.10));
                        }
                    }
                    // Plane 1 (Lossy Contextual Gist), Plane 2 (Selective Focus) & Plane 3 (TextDetailBank) (`M41`).
                    let ctx_gist_opt = self.contextual_text.as_ref().and_then(|enc| {
                        enc.encode_sentences_with_lookup(
                            std::slice::from_ref(text),
                            |w| {
                                self.memory
                                    .resolve_lexeme(lang, w)
                                    .first()
                                    .and_then(|&(c, _)| {
                                        self.memory.concept_embedding(self.memory.canonical_id(c))
                                    })
                            },
                            &self.device,
                        )
                        .ok()
                        .and_then(|mut v| v.pop())
                    });
                    if let Some(ref gist) = ctx_gist_opt {
                        if gist.len() == dim && l2_norm(gist) > 1e-4 {
                            syntactic_vec =
                                blend_unit_vecs(&[(&syntactic_vec, 0.75), (gist.as_slice(), 0.25)], dim);
                        }
                    }
                    let high_dispersion = self.text_read_is_uncertain();
                    if let Some(focus) =
                        maybe_run_text_focus(text, high_dispersion, unknown_ratio, zoomed_polysemy)
                    {
                        self.text_focus_activations = self.text_focus_activations.saturating_add(1);
                        if !focus.exact_spans.is_empty() {
                            let sem_key = ctx_gist_opt.unwrap_or_else(|| syntactic_vec.clone());
                            let cids: Vec<ConceptId> = direct_active
                                .iter()
                                .map(|&(c, _)| self.memory.canonical_id(c))
                                .collect();
                            let _ = self.text_detail_bank.insert(TextDetailEntry {
                                semantic_key: sem_key,
                                concept_ids: cids,
                                raw_text: text.clone(),
                                exact_spans: focus.exact_spans,
                                lang: lang.clone(),
                                epoch: self.epoch,
                                document_seq: self.memory.document_seq(),
                            });
                        }
                    }

                    if !has_learn_rel {
                        if let Some(rel_ind) = try_induce_typed_relations_with_grammar(
                            &mut self.memory,
                            lang,
                            &resolved_text,
                            &workspace_summary,
                            self.epoch,
                            source,
                            &self.grammar_rules,
                        )? {
                            for (idx_rel, &(cid, w)) in rel_ind.active_concepts.iter().enumerate() {
                                let boosted = if idx_rel == 0 { w.max(1.15) } else { w };
                                if let Some((_, cur_w)) =
                                    direct_active.iter_mut().find(|(id, _)| *id == cid)
                                {
                                    *cur_w = cur_w.max(boosted);
                                } else {
                                    direct_active.push((cid, boosted));
                                }
                            }
                            actions.extend(rel_ind.actions);
                            let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                            if l2_norm(&syntactic_vec) > 1e-6 {
                                vec_parts.push((&syntactic_vec, 0.5));
                            }
                            for &(cid, w) in &rel_ind.active_concepts {
                                if let Some(emb) = self.memory.concept_embedding(cid) {
                                    vec_parts.push((emb, w));
                                }
                            }
                            if !vec_parts.is_empty() {
                                syntactic_vec = blend_unit_vecs(&vec_parts, dim);
                            }
                        }
                    }
                    if !self.corpus_study_mode && !is_inner_voice_tick {
                        let _ = crate::tom::ingest_epistemic_sentence(
                            &mut self.memory,
                            lang,
                            &resolved_text,
                            self.epoch,
                        );
                    }
                }
                if m97_active {
                    if m97_parsed_act == DialogueAct::Unknown {
                        m97_parsed_act = if taught_grammar_msg.is_some() {
                            DialogueAct::Teach
                        } else if qa_answer.is_some() || text.trim_end().ends_with('?') {
                            DialogueAct::Query
                        } else if negation_summary.is_some() {
                            DialogueAct::FactualCorrect
                        } else {
                            DialogueAct::Assert
                        };
                    }
                    if m97_claim.is_none() {
                        m97_claim = actions.iter().find_map(|a| match a {
                            CognitiveAction::LearnRelation {
                                subject,
                                relation,
                                target,
                                ..
                            } => Some((*subject, *relation, *target)),
                            _ => None,
                        });
                    }
                    // M106b: Natural live-chat bilingual translation teaching (no `/lang` switch needed).
                    // Supports single-sentence ("In French, 'chat' means cat.") and paired teaching
                    // ("In French, 'chat' means cat. Un chat est un félin.").
                    if !is_inner_voice_tick
                        && !self.corpus_study_mode
                        && !style_directive_handled
                        && !text.trim_end().ends_with('?')
                    {
                        let mut parts = text
                            .split(['.', '!'])
                            .map(str::trim)
                            .filter(|s| !s.is_empty());
                        if let Some(first_clause) = parts.next() {
                            if let Some((tgt_code, foreign_word, anchor_word)) =
                                parse_bilingual_translation_teach(first_clause)
                            {
                                let en_tag = LanguageTag::en();
                                let pt_tag = LanguageTag::pt();
                                let anchor_cid = self
                                    .memory
                                    .resolve_lexeme(lang, &anchor_word)
                                    .first()
                                    .map(|&(c, _)| c)
                                    .or_else(|| {
                                        self.memory
                                            .resolve_lexeme(&en_tag, &anchor_word)
                                            .first()
                                            .map(|&(c, _)| c)
                                    })
                                    .or_else(|| {
                                        self.memory
                                            .resolve_lexeme(&pt_tag, &anchor_word)
                                            .first()
                                            .map(|&(c, _)| c)
                                    })
                                    .map(|c| self.memory.canonical_id(c));
                                if let Some(cid) = anchor_cid {
                                    let tgt_lang = LanguageTag::new(&tgt_code);
                                    self.memory.bind_lexeme_hebbian(
                                        &foreign_word,
                                        tgt_lang.clone(),
                                        cid,
                                        1.0,
                                    );
                                    self.memory.set_canonical_label(
                                        cid,
                                        tgt_lang.clone(),
                                        &foreign_word,
                                    );
                                    m97_parsed_act = DialogueAct::Teach;
                                    // If a second example sentence follows in the same turn, also
                                    // induce a bi-directional construction under `tgt_lang` (`M106`).
                                    if let Some(example_sent) = parts.next() {
                                        let ex_low = example_sent.to_lowercase();
                                        if let Some((_, obj_cid)) = self
                                            .memory
                                            .concept_order()
                                            .iter()
                                            .filter_map(|&c| {
                                                let lbl = self.memory.canonical_label(c, &tgt_lang)?;
                                                let clean = lbl.replace('_', " ").to_lowercase();
                                                if clean != foreign_word.to_lowercase()
                                                    && clean.chars().count() >= 2
                                                    && ex_low.contains(&clean)
                                                {
                                                    Some((clean.len(), c))
                                                } else {
                                                    None
                                                }
                                            })
                                            .max_by_key(|(len, _)| *len)
                                        {
                                            let obj_lbl = self
                                                .memory
                                                .label_for(obj_cid, &tgt_lang)
                                                .replace('_', " ");
                                            if ex_low.contains(&foreign_word.to_lowercase()) {
                                                let _ = self.teach_language_utterance(
                                                    &tgt_lang,
                                                    &format!("{example_sent}."),
                                                    &foreign_word,
                                                    &obj_lbl,
                                                    SemanticRelationKind::Hypernym,
                                                );
                                                m97_claim = Some((
                                                    cid,
                                                    SemanticRelationKind::Hypernym,
                                                    obj_cid,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // M106 / M106b: Bi-directional comprehension via learned/quarantined user-taught
                    // constructions (first in active `lang`, then auto-detecting across any taught lang).
                    // Strictly requires `obj_surf` to already resolve to a grounded concept so typos never
                    // mint spurious concepts (`0%` mint invariant).
                    if !is_inner_voice_tick
                        && !self.corpus_study_mode
                        && !style_directive_handled
                        && !text.trim_end().ends_with('?')
                        && m97_claim.is_none()
                        && !matches!(
                            m97_parsed_act,
                            DialogueAct::Query
                                | DialogueAct::LexicalCorrect
                                | DialogueAct::FactualCorrect
                        )
                    {
                        let matched = self
                            .construction_bank
                            .match_learned_construction(lang.as_str(), text)
                            .map(|(s, o, r)| (lang.clone(), s, o, r))
                            .or_else(|| {
                                self.construction_bank
                                    .match_learned_construction_any_lang(text)
                                    .map(|(lc, s, o, r)| (LanguageTag::new(&lc), s, o, r))
                            });
                        if let Some((match_lang, subj_surf, obj_surf, rel_opt)) = matched {
                            let is_auto_cross_lang = match_lang != *lang;
                            if is_auto_cross_lang || m97_parsed_act != DialogueAct::Clarify {
                                let obj_hit = self
                                    .memory
                                    .resolve_lexeme(&match_lang, &obj_surf)
                                    .first()
                                    .map(|&(c, _)| self.memory.canonical_id(c));
                                if let Some(obj_cid) = obj_hit {
                                    let clean_subj = subj_surf.trim();
                                    let has_wrong_lang_induce = !is_auto_cross_lang
                                        && actions
                                            .iter()
                                            .any(|a| matches!(a, CognitiveAction::InduceConcept { .. }));
                                    let subj_blocked = clean_subj.is_empty()
                                        || clean_subj.contains('?')
                                        || self.grammar_rules.is_pronoun_or_interrogative(&match_lang, clean_subj)
                                        || self.grammar_rules.is_determiner(&match_lang, clean_subj)
                                        || self.grammar_rules.is_negation_cue(&match_lang, clean_subj)
                                        || self.grammar_rules.looks_like_question_cue_typo(&match_lang, clean_subj)
                                        || has_wrong_lang_induce;
                                    if !subj_blocked {
                                        if is_auto_cross_lang {
                                            actions.retain(|a| {
                                                !matches!(
                                                    a,
                                                    CognitiveAction::AskQuestion { .. }
                                                        | CognitiveAction::InduceConcept { .. }
                                                )
                                            });
                                        }
                                        let subj_cid_opt = if let Some(&(c, _)) =
                                            self.memory.resolve_lexeme(&match_lang, clean_subj).first()
                                        {
                                            Some(self.memory.canonical_id(c))
                                        } else {
                                            let seed_emb = self
                                                .memory
                                                .concept_embedding(obj_cid)
                                                .map(|e| e.to_vec())
                                                .unwrap_or_else(|| vec![0.0; self.memory.dim()]);
                                            self.memory
                                                .insert_concept(
                                                    neuroaxis_core::SemanticCategory::Unknown,
                                                    PartOfSpeech::Noun,
                                                    None,
                                                    seed_emb,
                                                    None,
                                                    self.epoch,
                                                )
                                                .ok()
                                                .inspect(|&minted| {
                                                    self.memory.bind_lexeme_hebbian(
                                                        clean_subj,
                                                        match_lang.clone(),
                                                        minted,
                                                        1.0,
                                                    );
                                                    self.memory.set_canonical_label(
                                                        minted,
                                                        match_lang.clone(),
                                                        clean_subj,
                                                    );
                                                })
                                        };
                                        if let Some(subj_cid) = subj_cid_opt {
                                            let rel = rel_opt.unwrap_or(SemanticRelationKind::Hypernym);
                                            let revised = self.memory.learn_relation_with_source(
                                                subj_cid,
                                                rel,
                                                obj_cid,
                                                0.85,
                                                self.epoch,
                                                neuroaxis_memory::RelationSource::HumanDirect,
                                            );
                                            actions.push(CognitiveAction::LearnRelation {
                                                subject: subj_cid,
                                                subject_surface: clean_subj.to_string(),
                                                relation: rel,
                                                target: obj_cid,
                                                target_surface: obj_surf.clone(),
                                                revised_provisional: revised,
                                            });
                                            m97_claim = Some((subj_cid, rel, obj_cid));
                                            m97_parsed_act = DialogueAct::Teach;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // M106: Live construction induction from grounded declarative external human turns.
                    if !is_inner_voice_tick
                        && !self.corpus_study_mode
                        && !style_directive_handled
                        && !text.trim_end().ends_with('?')
                    {
                        if let Some((subj_cid, rel, obj_cid)) = m97_claim {
                            let subj_lbl = self.memory.label_for(subj_cid, lang);
                            let obj_lbl = self.memory.label_for(obj_cid, lang);
                            let t_low = text.to_lowercase();
                            let s_clean = subj_lbl.replace('_', " ");
                            let o_clean = obj_lbl.replace('_', " ");
                            if !s_clean.is_empty()
                                && !o_clean.is_empty()
                                && t_low.contains(&s_clean.to_lowercase())
                                && t_low.contains(&o_clean.to_lowercase())
                            {
                                let _ = self.teach_language_utterance(
                                    lang, text, &s_clean, &o_clean, rel,
                                );
                            }
                        }
                    }
                    let turn_cids: Vec<ConceptId> = direct_active
                        .iter()
                        .take(6)
                        .map(|&(c, _)| self.memory.canonical_id(c))
                        .collect();
                    let speaker_id = self.discourse_memory.current_speaker().map(|(id, _)| *id);
                    self.discourse_memory.record_turn(DialogueTurn {
                        epoch: self.epoch,
                        speaker: speaker_id,
                        is_system: false,
                        lang: lang.clone(),
                        raw_text: text.clone(),
                        parsed_act: m97_parsed_act,
                        active_concepts: turn_cids,
                        primed_surfaces: turn_primed_surfaces,
                        last_system_claim: m97_claim,
                    });
                    if let Some(&(cid, _)) = direct_active.iter().find(|&&(c, _)| {
                        let canon = self.memory.canonical_id(c);
                        self.discourse_memory
                            .current_speaker()
                            .is_none_or(|(s, _)| *s != canon)
                            && self
                                .discourse_memory
                                .self_agent()
                                .is_none_or(|(s, _)| *s != canon)
                    }) {
                        let canon = self.memory.canonical_id(cid);
                        let lbl = self.memory.label_for(canon, lang);
                        self.discourse_memory.set_last_topic(canon, lbl);
                    }
                }
            }
            SensoryInput::VisualPrototype {
                embedding,
                label_hint,
            } => {
                has_visual = true;
                epoch_modalities.push(ModalityId::vision());
                self.idle_streak = 0;
                input_summary = format!("VisualPrototype(dim={})", embedding.len());
                let vis_norm = l2_normalize(embedding);
                let vis = SpatialVisualSpecialist::analyze_visual(
                    &mut self.memory,
                    &vis_norm,
                    label_hint.as_ref(),
                );
                direct_active.extend(vis.active_concepts);
                actions.extend(vis.actions);
                visual_vec = vis.visual_vec;
                visual_part = Some(vis_norm);
            }
            SensoryInput::MultimodalEpisode {
                lang,
                text,
                visual_embedding,
            } => {
                has_text = true;
                has_visual = true;
                epoch_modalities.push(ModalityId::text());
                epoch_modalities.push(ModalityId::vision());
                is_multimodal = true;
                self.idle_streak = 0;
                self.preferred_lang = lang.clone();
                input_summary = format!(
                    "MultimodalEpisode({}, \"{}\", vis_dim={})",
                    lang,
                    text,
                    visual_embedding.len()
                );
                let vis_norm = l2_normalize(visual_embedding);
                let mm = SpatialVisualSpecialist::ground_multimodal(
                    &mut self.memory,
                    lang,
                    text,
                    &vis_norm,
                );
                direct_active.extend(mm.active_concepts);
                actions.extend(mm.actions);
                visual_vec = mm.visual_vec;

                let syn = SyntacticRelationalSpecialist::analyze_with_learner_and_source(
                    &mut self.memory,
                    lang,
                    text,
                    &workspace_summary,
                    Some(&mm.visual_cat_scores),
                    Some(&mut self.frame_learner),
                    self.epoch,
                    source,
                )?;
                direct_active.extend(syn.active_concepts);
                actions.extend(syn.actions);
                syntactic_vec = syn.syntactic_vec;
                unknown_ratio = syn.unknown_ratio;
                if !syn.episode_roles.is_empty() {
                    latest_episode_roles = Some(syn.episode_roles);
                }
                visual_part = Some(vis_norm);
            }
            SensoryInput::PerceptualFrame(_) | SensoryInput::MultiFrame(_) => {
                let frames: Vec<SensoryFrame> = match &input {
                    SensoryInput::PerceptualFrame(f) => vec![f.clone()],
                    SensoryInput::MultiFrame(fs) => fs.clone(),
                    _ => Vec::new(),
                };
                if frames.is_empty() {
                    is_idle = true;
                    self.idle_streak = self.idle_streak.saturating_add(1);
                    input_summary = "MultiFrame(empty -> Idle)".to_string();
                } else {
                    self.idle_streak = 0;
                    let mut prior_nbrs: Vec<(ConceptId, f32)> = self
                        .working_activations
                        .iter()
                        .filter(|(_, w)| **w >= 0.45)
                        .map(|(&cid, &w)| (cid, w))
                        .collect();
                    prior_nbrs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    prior_nbrs.truncate(4);

                    let mut mod_labels: Vec<String> = Vec::with_capacity(frames.len());
                    let mut perc_vecs: Vec<(usize, Vec<f32>)> = Vec::new();
                    let mut perceptual_slots: Vec<Vec<f32>> = Vec::new();
                    let mut syn_vecs: Vec<Vec<f32>> = Vec::new();
                    let mut unk_sum = 0.0f32;
                    let mut text_cnt = 0usize;

                    for f in &frames {
                        mod_labels.push(
                            f.source_summary
                                .clone()
                                .unwrap_or_else(|| format!("{}Frame", f.modality)),
                        );
                        if f.is_imagination {
                            is_imagination_tick = true;
                            epoch_modalities.push(f.modality.clone());
                            // M67: strictly read-only imagination provenance quarantine.
                            // Never call `process_perceptual_frame_with_vram`, never record
                            // adapter observations, and never mint concepts/relations/episodes.
                            if let Some((lang, txt)) = &f.text {
                                has_text = true;
                                let syn = SyntacticRelationalSpecialist::analyze_with_learner_and_source(
                                    &mut self.memory,
                                    lang,
                                    txt,
                                    &workspace_summary,
                                    None,
                                    None,
                                    self.epoch,
                                    RelationSource::InnerVoice,
                                )?;
                                for (cid, w) in syn.active_concepts {
                                    let scaled = (w * 0.45).clamp(0.10, 0.55);
                                    direct_active.push((cid, scaled));
                                }
                                if l2_norm(&syn.syntactic_vec) > 1e-6 {
                                    syn_vecs.push(
                                        syn.syntactic_vec.iter().map(|&v| v * 0.45).collect(),
                                    );
                                }
                                unk_sum += syn.unknown_ratio;
                                text_cnt += 1;
                            }
                            if f.modality != ModalityId::text() {
                                has_visual = true;
                                let emb = if let Some(raw) = &f.raw_features {
                                    if !raw.is_empty() && l2_norm(raw) > 1e-6 {
                                        self.perceptual_adapters.project_embedding(
                                            &f.modality,
                                            raw,
                                            dim,
                                            &self.device,
                                        )?
                                    } else {
                                        l2_normalize(&f.embedding)
                                    }
                                } else if f.embedding.len() == dim
                                    && l2_norm(&f.embedding) > 1e-6
                                    && self.perceptual_adapters.get(&f.modality).is_some_and(|m| {
                                        m.updates > 0 && m.in_dim == dim && m.out_dim == dim
                                    })
                                {
                                    self.perceptual_adapters.project_embedding(
                                        &f.modality,
                                        &f.embedding,
                                        dim,
                                        &self.device,
                                    )?
                                } else {
                                    l2_normalize(&f.embedding)
                                };
                                if emb.len() == dim && l2_norm(&emb) > 1e-6 {
                                    let (_, hits) =
                                        self.memory.recall(&emb, &[], &self.preferred_lang, 4);
                                    for (cid, _, sim) in hits {
                                        let scaled = (sim * 0.45).clamp(0.10, 0.55);
                                        direct_active.push((cid, scaled));
                                    }
                                    let stream_idx = stream_index_for_modality(&f.modality);
                                    perc_vecs.push((stream_idx, emb.clone()));
                                    perceptual_slots.push(emb);
                                    for slot_vec in &f.slots {
                                        if slot_vec.len() == dim && l2_norm(slot_vec) > 1e-4 {
                                            let normed_slot = if let Some(ref fh) = self.fusion_hygiene {
                                                l2_normalize(&fh.normalize_stream(stream_idx, slot_vec))
                                            } else {
                                                l2_normalize(slot_vec)
                                            };
                                            perceptual_slots.push(normed_slot);
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if f.modality == ModalityId::inner_voice() {
                            epoch_modalities.push(ModalityId::inner_voice());
                            if let Some((lang, txt)) = &f.text {
                                has_text = true;
                                let syn = SyntacticRelationalSpecialist::analyze_with_learner_and_source(
                                    &mut self.memory,
                                    lang,
                                    txt,
                                    &workspace_summary,
                                    None,
                                    None,
                                    self.epoch,
                                    RelationSource::InnerVoice,
                                )?;
                                for (cid, w) in syn.active_concepts {
                                    let scaled = (w * 0.45).clamp(0.10, 0.55);
                                    direct_active.push((cid, scaled));
                                }
                                if l2_norm(&syn.syntactic_vec) > 1e-6 {
                                    syn_vecs.push(
                                        syn.syntactic_vec.iter().map(|&v| v * 0.45).collect(),
                                    );
                                }
                                unk_sum += syn.unknown_ratio;
                                text_cnt += 1;
                            }
                            // Strictly read-only concept-latent priming on re-entered inner voice
                            // (`M134`): never mints concepts or writes relations/synapses.
                            if f.embedding.len() == dim && l2_norm(&f.embedding) > 1e-5 {
                                if let Ok(hits) =
                                    self.vram_index.search_semantic_topk(&f.embedding, 3, 0.25)
                                {
                                    for (cid, sim) in hits {
                                        let canon = self.memory.canonical_id(cid);
                                        if !direct_active.iter().any(|&(existing, _)| {
                                            self.memory.canonical_id(existing) == canon
                                        }) {
                                            direct_active.push((canon, (sim * 0.40).clamp(0.10, 0.45)));
                                        }
                                    }
                                }
                                syn_vecs.push(f.embedding.iter().map(|&v| v * 0.45).collect());
                            }
                            continue;
                        }
                        if f.modality != ModalityId::text() {
                            has_visual = true;
                            epoch_modalities.push(f.modality.clone());
                            let mut adapted_frame;
                            let frame_ref = if let Some(raw) = &f.raw_features {
                                if !raw.is_empty() && l2_norm(raw) > 1e-6 {
                                    let proj = self.perceptual_adapters.project_embedding(
                                        &f.modality,
                                        raw,
                                        dim,
                                        &self.device,
                                    )?;
                                    adapted_frame = f.clone();
                                    adapted_frame.embedding = proj;
                                    &adapted_frame
                                } else {
                                    f
                                }
                            } else if f.embedding.len() == dim
                                && l2_norm(&f.embedding) > 1e-6
                                && self.perceptual_adapters.get(&f.modality).is_some_and(|m| {
                                    m.updates > 0 && m.in_dim == dim && m.out_dim == dim
                                })
                            {
                                let proj = self.perceptual_adapters.project_embedding(
                                    &f.modality,
                                    &f.embedding,
                                    dim,
                                    &self.device,
                                )?;
                                adapted_frame = f.clone();
                                adapted_frame.embedding = proj;
                                &adapted_frame
                            } else {
                                f
                            };
                            let out = process_perceptual_frame_with_vram(
                                &mut self.memory,
                                &mut self.vram_index,
                                frame_ref,
                                &prior_nbrs,
                                self.epoch,
                            )?;
                            // Always record unadapted raw descriptors or frozen neural embeddings
                            // so sleep plasticity never double-applies the residual modal adapter.
                            let raw_for_adapt: Option<Vec<f32>> = if let Some(raw) = &f.raw_features {
                                self.plasticity.observe_perceptual_sample(
                                    f.modality.clone(),
                                    raw.clone(),
                                    out.concept_id,
                                    out.similarity,
                                    out.was_induced,
                                    self.epoch,
                                );
                                Some(raw.clone())
                            } else if f.embedding.len() == dim && l2_norm(&f.embedding) > 1e-6 {
                                self.plasticity.observe_perceptual_sample(
                                    f.modality.clone(),
                                    f.embedding.clone(),
                                    out.concept_id,
                                    out.similarity,
                                    out.was_induced,
                                    self.epoch,
                                );
                                Some(f.embedding.clone())
                            } else {
                                None
                            };
                            // Bounded wake-time online perceptual micro-adaptation (`M31`/`M40`),
                            // gated off during bulk `corpus_study_mode` so sleep handles curriculum.
                            if self.online_micro_adapt_enabled
                                && !self.corpus_study_mode
                                && !out.was_induced
                                && out.similarity < 0.72
                            {
                                if let (Some(raw_vec), Some(target_emb)) = (
                                    raw_for_adapt,
                                    self.memory.concept_embedding(out.concept_id).map(|e| e.to_vec()),
                                ) {
                                    let entry = self
                                        .pending_micro_adapt_pairs
                                        .entry(f.modality.clone())
                                        .or_default();
                                    if entry.len() < 16 {
                                        entry.push((out.concept_id, raw_vec, target_emb));
                                    }
                                    let last_ep = self
                                        .last_micro_adapt_epoch
                                        .get(&f.modality)
                                        .copied()
                                        .unwrap_or(0);
                                    if entry.len() >= 4
                                        && self.epoch.saturating_sub(last_ep) >= 16
                                    {
                                        let pairs = std::mem::take(entry);
                                        if let Ok(rep) = self.plasticity.adapt_perceptual_online_micro(
                                            &f.modality,
                                            &pairs,
                                            &mut self.perceptual_adapters,
                                            &mut self.memory,
                                            &self.device,
                                            3,
                                        ) {
                                            if rep.committed {
                                                self.online_micro_adapt_updates =
                                                    self.online_micro_adapt_updates.saturating_add(1);
                                                self.last_micro_adapt_epoch
                                                    .insert(f.modality.clone(), self.epoch);
                                                self.vram_index
                                                    .sync_modified_rows(&mut self.memory);
                                            }
                                        }
                                    }
                                }
                            }
                            // Live perceptual pivot binding (`M34`/`M40`) for unseen languages.
                            if !out.was_induced && out.similarity >= 0.60 {
                                if let Some((lang, txt)) = &f.text {
                                    if lang.as_str() != "en" {
                                        for tok in tokenize_words(txt) {
                                            if tok.chars().count() < 2
                                                || !self.memory.resolve_lexeme(lang, &tok).is_empty()
                                            {
                                                continue;
                                            }
                                            let piv =
                                                self.language_learner.observe_perceptual_pivot(
                                                    &mut self.memory,
                                                    lang,
                                                    &tok,
                                                    out.concept_id,
                                                    out.similarity,
                                                );
                                            if piv.bound {
                                                actions.push(CognitiveAction::BindLexeme {
                                                    surface: piv.surface,
                                                    lang: piv.lang,
                                                    concept: piv.concept_id,
                                                    confidence: out.similarity,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            let base_w = if out.was_induced {
                                1.0
                            } else {
                                out.similarity.clamp(0.75, 1.0)
                            };
                            let act_w = if f.salience.is_finite() {
                                (base_w * f.salience.clamp(0.5, 2.0)).clamp(0.4, 2.0)
                            } else {
                                base_w
                            };
                            direct_active.push((out.concept_id, act_w));
                            actions.extend(out.actions);
                            let stream_idx = stream_index_for_modality(&f.modality);
                            if l2_norm(&out.modality_vec) > 1e-4 {
                                perceptual_slots.push(l2_normalize(&out.modality_vec));
                                perc_vecs.push((stream_idx, out.modality_vec));
                            } else if frame_ref.embedding.len() == dim
                                && l2_norm(&frame_ref.embedding) > 1e-4
                            {
                                let normed = l2_normalize(&frame_ref.embedding);
                                perceptual_slots.push(normed.clone());
                                perc_vecs.push((stream_idx, normed));
                            }
                            for slot_vec in &f.slots {
                                if slot_vec.len() == dim && l2_norm(slot_vec) > 1e-4 {
                                    let normed_slot = if let Some(ref fh) = self.fusion_hygiene {
                                        l2_normalize(&fh.normalize_stream(stream_idx, slot_vec))
                                    } else {
                                        l2_normalize(slot_vec)
                                    };
                                    perceptual_slots.push(normed_slot);
                                }
                            }
                        }
                        if let Some((lang, txt)) = &f.text {
                            has_text = true;
                            epoch_modalities.push(ModalityId::text());
                            self.preferred_lang = lang.clone();
                            if frames.len() == 1 && f.modality == ModalityId::text() {
                                if let Some(qa) = try_answer_memory_query_with_grammar(
                                    &self.memory,
                                    lang,
                                    txt,
                                    now_unix_secs,
                                    &self.grammar_rules,
                                ) {
                                    direct_active.extend(qa.active_concepts.clone());
                                    let mut vec_parts: Vec<(&[f32], f32)> = Vec::new();
                                    for &(cid, w) in &qa.active_concepts {
                                        if let Some(emb) = self.memory.concept_embedding(cid) {
                                            vec_parts.push((emb, w));
                                        }
                                    }
                                    syn_vecs.push(blend_unit_vecs(&vec_parts, dim));
                                    unk_sum += if qa.grounded { 0.0 } else { 0.5 };
                                    text_cnt += 1;
                                    qa_answer = Some(qa);
                                    continue;
                                }
                            }
                            let syn = SyntacticRelationalSpecialist::analyze_with_learner(
                                &mut self.memory,
                                lang,
                                txt,
                                &workspace_summary,
                                None,
                                Some(&mut self.frame_learner),
                                self.epoch,
                            )?;
                            let has_syn_rel = syn
                                .actions
                                .iter()
                                .any(|a| matches!(a, CognitiveAction::LearnRelation { .. }));
                            direct_active.extend(syn.active_concepts);
                            actions.extend(syn.actions);
                            syn_vecs.push(syn.syntactic_vec);
                            unk_sum += syn.unknown_ratio;
                            if !syn.episode_roles.is_empty() {
                                latest_episode_roles = Some(syn.episode_roles);
                            }
                            if !has_syn_rel {
                                if let Some(rel_ind) = try_induce_typed_relations_with_grammar(
                                    &mut self.memory,
                                    lang,
                                    txt,
                                    &workspace_summary,
                                    self.epoch,
                                    source,
                                    &self.grammar_rules,
                                )? {
                                    for (idx_rel, &(cid, w)) in
                                        rel_ind.active_concepts.iter().enumerate()
                                    {
                                        let boosted = if idx_rel == 0 { w.max(1.15) } else { w };
                                        if let Some((_, cur_w)) =
                                            direct_active.iter_mut().find(|(id, _)| *id == cid)
                                        {
                                            *cur_w = cur_w.max(boosted);
                                        } else {
                                            direct_active.push((cid, boosted));
                                        }
                                    }
                                    actions.extend(rel_ind.actions);
                                }
                            }
                            text_cnt += 1;
                        }
                    }

                    is_multimodal = has_text && has_visual;
                    if !perc_vecs.is_empty() {
                        let blended = if let Some(ref fh) = self.fusion_hygiene {
                            let pairs: Vec<(usize, &[f32])> = perc_vecs
                                .iter()
                                .map(|(idx, v)| (*idx, v.as_slice()))
                                .collect();
                            fh.fuse_streams(&pairs).z_shared
                        } else {
                            let slices: Vec<&[f32]> =
                                perc_vecs.iter().map(|(_, v)| v.as_slice()).collect();
                            fuse_streams_default(&slices, dim)
                        };
                        visual_vec = blended.clone();
                        visual_part = Some(blended);
                    }
                    // Store grounded multi-slot Plane-1 vectors for `JEPA-2` entity sequence below.
                    extra_perceptual_slots = perceptual_slots;
                    if !syn_vecs.is_empty() {
                        let parts: Vec<(&[f32], f32)> =
                            syn_vecs.iter().map(|v| (v.as_slice(), 1.0)).collect();
                        syntactic_vec = blend_unit_vecs(&parts, dim);
                        unknown_ratio = unk_sum / (text_cnt.max(1) as f32);
                    }
                    if frames.iter().all(|f| f.modality == ModalityId::inner_voice()) {
                        is_inner_voice_tick = true;
                        input_summary = format!("InnerVoice({})", mod_labels.join(" + "));
                    } else if frames.iter().all(|f| f.is_imagination) {
                        input_summary = format!("Imagination({})", mod_labels.join(" + "));
                    } else {
                        input_summary = mod_labels.join(" + ");
                    }
                }
            }
        }

        // If a learned relation or lexical binding grounded a previously uncertain concept,
        // clear its curiosity counter immediately.
        for action in &actions {
            match action {
                CognitiveAction::LearnRelation { subject, .. } => {
                    let canon = self.memory.canonical_id(*subject);
                    self.uncertain_encounters.remove(&canon);
                }
                CognitiveAction::BindLexeme { concept, .. } => {
                    let canon = self.memory.canonical_id(*concept);
                    self.uncertain_encounters.remove(&canon);
                }
                _ => {}
            }
        }

        // Cross-modal identity accumulation & quarantine sighting updates during wakefulness.
        let is_internal_provenance = is_inner_voice_tick || is_imagination_tick;
        if !is_idle && !is_internal_provenance && !direct_active.is_empty() {
            for (i, &(ci, ai)) in direct_active.iter().enumerate() {
                if ai > 0.20 {
                    self.memory.touch_concept_sighting(ci, self.epoch);
                }
                for &(cj, aj) in direct_active.iter().skip(i + 1) {
                    if ai > 0.25 && aj > 0.25 {
                        self.memory.record_cross_modal_coactivation(
                            ci,
                            cj,
                            (ai * aj).clamp(0.1, 1.0),
                            self.epoch,
                        );
                    }
                }
                for (&cw, &aw) in &self.working_activations {
                    if ai > 0.30 && aw >= 0.50 {
                        self.memory.record_cross_modal_coactivation(
                            ci,
                            cw,
                            (ai * aw * 0.85).clamp(0.1, 1.0),
                            self.epoch,
                        );
                    }
                }
                for &(abs_cid, abs_ep) in &self.recent_active_abstractions {
                    if ai > 0.25 && self.epoch.saturating_sub(abs_ep) <= 3 {
                        self.memory.record_cross_modal_coactivation(
                            abs_cid,
                            ci,
                            (ai * 0.85).clamp(0.1, 1.0),
                            self.epoch,
                        );
                    }
                }
            }
            self.recent_active_abstractions
                .retain(|(_, ep)| self.epoch.saturating_sub(*ep) <= 8);
        }

        // Sync any zero-shot induced, newly anchored, or definitionally adjusted concepts into VRAM.
        self.vram_index.sync_new_concepts(&self.memory);
        self.vram_index.sync_modified_rows(&mut self.memory);

        // If a learned relation attached directly to an existing emergent category anchor, refresh its frames.
        let mut attached_ec = Vec::new();
        for action in &actions {
            if let CognitiveAction::LearnRelation { target, .. } = action {
                if let Some(ec) = self
                    .memory
                    .emergent_categories()
                    .iter()
                    .find(|c| c.anchor_concept == *target)
                {
                    attached_ec.push((ec.id, ec.members.clone()));
                }
            }
        }
        for (ec_id, members) in attached_ec {
            let pos_frames = self.memory.saved_frames_for_concepts(&members);
            let neg_frames = self.memory.saved_frames_excluding(&members, 64);
            self.frame_learner
                .train_emergent_class_with_contrast(ec_id, &pos_frames, &neg_frames, 8);
        }

        // Boost short-term working activations with directly observed concepts while preserving
        // utterance order as tie-breaker so agent -> verb -> patient roles stay coherent.
        let mut direct_order: HashMap<ConceptId, usize> = HashMap::new();
        for (idx, &(cid, _)) in direct_active.iter().enumerate() {
            direct_order.entry(cid).or_insert(idx);
        }
        for &(cid, w) in &direct_active {
            let entry = self.working_activations.entry(cid).or_insert(0.0);
            *entry = (*entry + w).clamp(0.0, 1.0);
        }

        let mut working_list: Vec<(ConceptId, f32)> = self
            .working_activations
            .iter()
            .map(|(&cid, &w)| (cid, w))
            .collect();
        let rank_key = |cid: ConceptId, w: f32| -> (i32, usize) {
            if let Some(&ord) = direct_order.get(&cid) {
                if w >= 0.85 {
                    return (1000, ord);
                }
            }
            ((w * 1000.0).round() as i32, usize::MAX)
        };
        working_list.sort_by(|a, b| {
            let (ba, oa) = rank_key(a.0, a.1);
            let (bb, ob) = rank_key(b.0, b.1);
            bb.cmp(&ba)
                .then_with(|| oa.cmp(&ob))
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });

        // Build sensory vector z_t in conceptual space.
        let sensory_vec = if is_idle {
            vec![0.0; dim]
        } else {
            let mut owned_parts: Vec<(Vec<f32>, f32)> = Vec::new();
            for &(cid, w) in &direct_active {
                if let Some(emb) = self.memory.concept_embedding_vec(cid) {
                    owned_parts.push((emb, w));
                }
            }
            let mut vec_parts: Vec<(&[f32], f32)> = owned_parts
                .iter()
                .map(|(v, w)| (v.as_slice(), *w))
                .collect();
            if let Some(ref vis) = visual_part {
                if vis.len() == dim {
                    vec_parts.push((vis.as_slice(), 1.0));
                }
            }
            blend_unit_vecs(&vec_parts, dim)
        };

        // Encode perceptual clock state (circadian phase, inter-event pauses, subjective density)
        // and inject cleanly on non-idle ticks (keeping Idle strictly zero-entity for stability).
        let time_obs = TimeObservation {
            unix_secs: now_unix_secs,
            dt_secs,
            since_user_secs: now_unix_secs.saturating_sub(self.last_user_unix_secs) as f32,
            since_novel_secs: now_unix_secs.saturating_sub(self.last_novel_unix_secs) as f32,
            since_sleep_secs: now_unix_secs.saturating_sub(self.last_sleep_unix_secs) as f32,
            event_density: self.subjective_time_density,
            is_restart_gap,
        };
        let time_frame = self.time_pipeline.encode_frame(time_obs, dim)?;
        let time_vec = if let Some(raw) = time_frame.raw_features.as_deref() {
            self.perceptual_adapters
                .project_embedding(&ModalityId::time(), raw, dim, &self.device)?
        } else {
            time_frame.embedding.clone()
        };
        self.last_time_frame = Some(time_frame);

        // Build ordered/role-tagged entity sequence (`1 <= M <= max_entities`) so Core v2/v3
        // slot cross-attention distinguishes swapped agent/patient roles AND receives multiple
        // grounded Plane-1 perceptual slots directly (`M119`) instead of squashing into 1 vector.
        let max_model_entities = self.model.max_entities().max(1);
        let sensory_entity_vecs: Vec<Vec<f32>> = if is_idle {
            vec![vec![0.0; dim]]
        } else {
            let mut entities = Vec::with_capacity(max_model_entities);
            let mut seen_ids: Vec<ConceptId> = Vec::with_capacity(max_model_entities);
            let reserve_for_perc = if !extra_perceptual_slots.is_empty() {
                extra_perceptual_slots.len().min(max_model_entities / 2)
            } else if visual_part.is_some() {
                1
            } else {
                0
            };
            let concept_cap = max_model_entities.saturating_sub(reserve_for_perc).max(1);
            for &(cid, w) in &direct_active {
                if entities.len() >= concept_cap {
                    break;
                }
                if seen_ids.contains(&cid) {
                    continue;
                }
                if let Some(emb) = self.memory.concept_embedding_vec(cid) {
                    let scale = w.clamp(0.4, 1.0);
                    let scaled: Vec<f32> = emb.iter().map(|&v| v * scale).collect();
                    entities.push(scaled);
                    seen_ids.push(cid);
                }
            }
            if !extra_perceptual_slots.is_empty() {
                for slot_vec in &extra_perceptual_slots {
                    if entities.len() >= max_model_entities {
                        break;
                    }
                    if slot_vec.len() == dim && l2_norm(slot_vec) > 1e-4 {
                        entities.push(l2_normalize(slot_vec));
                    }
                }
            } else if let Some(ref vis) = visual_part {
                if vis.len() == dim
                    && l2_norm(vis) > 1e-4
                    && entities.len() < max_model_entities
                {
                    entities.push(l2_normalize(vis));
                }
            }
            if entities.is_empty() {
                entities.push(sensory_vec.clone());
            }
            if (is_restart_gap || dt_secs >= 10.0)
                && l2_norm(&time_vec) > 1e-4
                && entities.len() < max_model_entities
            {
                let time_scale = if is_restart_gap { 0.45 } else { 0.25 };
                entities.push(time_vec.iter().map(|&v| v * time_scale).collect());
            }
            entities
        };

        // 2. JEPA latent prediction surprise (min-branch distance across K=4 future heads to
        //    avoid penalizing bimodal transitions against the blurred branch centroid).
        let prediction_surprise = if self.epoch > 1 && !is_idle && l2_norm(&sensory_vec) > 1e-4 {
            if !self.cached_prev_pred_branches.is_empty() {
                self.cached_prev_pred_branches
                    .iter()
                    .map(|br| l2_distance(br, &sensory_vec))
                    .fold(f32::INFINITY, f32::min)
            } else {
                l2_distance(&self.cached_prev_pred, &sensory_vec)
            }
        } else {
            0.0
        };

        // 3. GPU-accelerated associative recall (VRAM semantic + recency-weighted Hopfield + CPU Hebbian),
        //    blending workspace mean with the persistent slow-slot context readout.
        let recall_query = if l2_norm(&self.cached_context_state) > 1e-4 {
            blend_unit_vecs(
                &[
                    (&workspace_summary, 0.45),
                    (&self.cached_context_state, 0.55),
                ],
                dim,
            )
        } else {
            workspace_summary.clone()
        };
        let mut semantic_hits = self
            .vram_index
            .search_semantic_topk(&recall_query, 24, 0.15)?;
        if !is_idle {
            if let Some(ref perc_vec) = visual_part {
                if perc_vec.len() == dim && l2_norm(perc_vec) > 1e-4 {
                    let mut seen_mods: Vec<ModalityId> = Vec::new();
                    for mod_id in &epoch_modalities {
                        if *mod_id == ModalityId::text() || seen_mods.contains(mod_id) {
                            continue;
                        }
                        seen_mods.push(mod_id.clone());
                        if self.vram_index.has_modality_table(mod_id) {
                            let mod_hits =
                                self.vram_index
                                    .search_modality_topk(mod_id, perc_vec, 8, 0.25)?;
                            for (cid, sim) in mod_hits {
                                if let Some(existing) =
                                    semantic_hits.iter_mut().find(|(id, _)| *id == cid)
                                {
                                    existing.1 = existing.1.max(sim);
                                } else {
                                    semantic_hits.push((cid, sim));
                                }
                            }
                        }
                    }
                    semantic_hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    semantic_hits.truncate(24);
                }
            }
        }
        let hopfield_vec = self.vram_index.hopfield_retrieve_recency_weighted(
            &recall_query,
            4.0,
            now_unix_secs,
            self.episodic_recency_tau_secs,
        )?;
        let (memory_vec, recalled_associations) = self.memory.recall_with_candidates(
            &recall_query,
            &working_list,
            &self.preferred_lang,
            5,
            &semantic_hits,
            Some(&hopfield_vec),
        );

        // 4. Online Hebbian consolidation & timestamped episodic trace storage (CPU + VRAM).
        if !is_internal_provenance && direct_active.len() >= 2 {
            self.memory.strengthen_hebbian(&direct_active, 0.08, 0.01);
        }
        let pre_affect_snap = self.affect.last_snapshot();
        if !is_idle && !is_internal_provenance && qa_answer.is_none() && l2_norm(&sensory_vec) > 1e-4 {
            self.memory.store_episodic_trace_with_affect(
                sensory_vec.clone(),
                direct_active.clone(),
                prediction_surprise,
                self.epoch,
                epoch_modalities,
                now_unix_secs,
                pre_affect_snap.valence,
                pre_affect_snap.pain,
            );
            if let Some(ref roles) = latest_episode_roles {
                self.memory.set_latest_episode_roles(roles.clone());
            }
            self.vram_index
                .push_episode_with_timestamp(&sensory_vec, now_unix_secs);
        }

        // 5. Offline sleep consolidation during extended Idle streaks.
        let trigger = self.sleep_config.idle_trigger_streak;
        let interval = self.sleep_config.sleep_interval_ticks.max(1);
        let should_sleep = is_idle
            && trigger > 0
            && (self.idle_streak == trigger
                || (self.idle_streak > trigger && (self.idle_streak - trigger).is_multiple_of(interval)));
        if should_sleep {
            // Automatic online L3 immersion runs BEFORE quarantine promotion in sleep (`M65b`)
            // so buffered sparse-language cognates & determiners map onto existing grounded
            // concepts instead of waiting after provisional placeholder promotion.
            let _immersed_langs = self.consolidate_online_language_immersion(12);
            let effective_sleep_cfg = if self.affect_meta_params_enabled {
                let meta = self.affect_meta.current();
                let mut cfg = self.sleep_config.clone();
                cfg.max_replay_episodes =
                    ((cfg.max_replay_episodes as f32) * meta.replay_count_scale())
                        .round()
                        .clamp(1.0, 256.0) as usize;
                cfg
            } else {
                self.sleep_config.clone()
            };
            let replay_indices = self
                .memory
                .select_sleep_replay_indices(effective_sleep_cfg.max_replay_episodes);
            let mut replay_queries = Vec::with_capacity(replay_indices.len());
            let mut valid_indices = Vec::with_capacity(replay_indices.len());
            for idx in replay_indices {
                if let Some(ep) = self.memory.episodes().get(idx) {
                    replay_queries.push(ep.context_vec.clone());
                    valid_indices.push(idx);
                }
            }
            let pairs: Vec<(usize, Vec<(ConceptId, f32)>)> = if !replay_queries.is_empty() {
                let batch_hits =
                    self.vram_index
                        .search_semantic_batch_topk(&replay_queries, 4, 0.35)?;
                valid_indices.into_iter().zip(batch_hits).collect()
            } else {
                Vec::new()
            };
            self.sync_host_state_back_to_device();
            self.retention_gate.ensure_initialized(
                &self.model,
                &self.policy,
                &self.rim_pool,
                &self.memory,
                &self.config,
                &self.device,
            )?;
            self.retention_gate
                .refresh_domain_anchors(&self.memory, self.config.dim);
            let pre_mem_snapshot = self.retention_gate.evaluate_memory_anchors(&self.memory);

            let next_cycle = self.sleep_cycles.saturating_add(1);
            let report = self.memory.consolidate_sleep_at_cycle_and_epoch(
                &effective_sleep_cfg,
                &pairs,
                next_cycle,
                self.epoch,
            );
            self.vram_index.sync_modified_rows(&mut self.memory);
            self.sleep_cycles = next_cycle;
            actions.push(CognitiveAction::ConsolidateSleep {
                replayed_episodes: report.replayed_episodes,
                synapses_strengthened: report.synapses_strengthened,
                synapses_pruned: report.homeostasis.synapses_pruned,
                mean_degree: report.homeostasis.mean_degree,
            });
            if !report.quarantine.expired_ids.is_empty() {
                for &exp_id in &report.quarantine.expired_ids {
                    self.working_activations.remove(&exp_id);
                    self.uncertain_encounters.remove(&exp_id);
                    self.last_question_epoch.remove(&exp_id);
                }
                self.plasticity
                    .purge_expired_concepts(&report.quarantine.expired_ids);
            }
            if !report.quarantine.expired_ids.is_empty()
                || !report.quarantine.promoted_ids.is_empty()
            {
                actions.push(CognitiveAction::PruneQuarantine {
                    expired_count: report.quarantine.expired_ids.len(),
                    promoted_count: report.quarantine.promoted_ids.len(),
                    remaining_quarantined: report.quarantine.remaining_quarantined,
                });
            }
            if !report.unified_concepts.is_empty() {
                let old_working = std::mem::take(&mut self.working_activations);
                for (cid, w) in old_working {
                    let canon = self.memory.canonical_id(cid);
                    let entry = self.working_activations.entry(canon).or_insert(0.0);
                    *entry = entry.max(w);
                }
                for (keep, absorbed, keep_label, modalities_merged, evidence) in
                    report.unified_concepts
                {
                    self.concept_runtime.remap_concept_id(absorbed, keep);
                    for (cid, _) in &mut self.recent_active_abstractions {
                        if *cid == absorbed {
                            *cid = keep;
                        }
                    }
                    self.uncertain_encounters.remove(&absorbed);
                    self.last_question_epoch.remove(&absorbed);
                    if !self.memory.is_nameless(keep)
                        && !self
                            .memory
                            .concept(keep)
                            .map(|c| c.provisional)
                            .unwrap_or(false)
                    {
                        self.uncertain_encounters.remove(&keep);
                        self.last_question_epoch.remove(&keep);
                    }
                    actions.push(CognitiveAction::UnifyConcepts {
                        keep,
                        absorbed,
                        keep_label,
                        modalities_merged,
                        evidence,
                    });
                }
                self.plasticity.remap_unified_concepts(&self.memory);
            }
            for (cat_id, name, anchor_concept, member_count) in report.materialized_categories {
                if let Some(members) = self
                    .memory
                    .emergent_category(cat_id)
                    .map(|ec| ec.members.clone())
                {
                    let pos_frames = self.memory.saved_frames_for_concepts(&members);
                    let neg_frames = self.memory.saved_frames_excluding(&members, 64);
                    self.frame_learner.train_emergent_class_with_contrast(
                        cat_id,
                        &pos_frames,
                        &neg_frames,
                        18,
                    );
                }
                actions.push(CognitiveAction::MaterializeCategory {
                    category_id: cat_id,
                    name,
                    anchor_concept,
                    member_count,
                });
            }

            let (ret_report, sleep_neural_actions) = {
                let prev_model = self.model.clone();
                let prev_policy = self.policy.clone();
                let prev_adapters = self.perceptual_adapters.clone();
                let prev_rim_pool = self.rim_pool.clone();
                let prev_rim_states = self.rim_states.clone();
                let prev_construction_bank = self.construction_bank.clone();
                let prev_style_recast_state = self.style_recast_state.clone();
                let prev_procedural_skills = self.memory.procedural_skills().clone();
                let prev_relational_abstractions = self.memory.relational_abstractions().to_vec();
                let prev_concept_programs = self.memory.concept_programs().clone();
                let prev_concept_runtime = self.concept_runtime.clone();
                let mut tracked_modalities = vec![
                    ModalityId::vision(),
                    ModalityId::audio(),
                    ModalityId::video(),
                    ModalityId::sensor(),
                ];
                for (m, _) in self.perceptual_adapters.entries() {
                    if !tracked_modalities.contains(m) {
                        tracked_modalities.push(m.clone());
                    }
                }
                let prev_modality_protos: Vec<_> = tracked_modalities
                    .into_iter()
                    .map(|m| {
                        let protos = self.memory.modality_prototypes_for(&m);
                        (m, protos)
                    })
                    .collect();

                let mut sleep_neural_actions = self.rim_pool.sleep_neurogenesis_and_pruning(
                    &self.memory,
                    &mut self.rim_states,
                    next_cycle,
                    self.epoch,
                    &self.device,
                )?;

                let base_jepa_lr = self.plasticity.jepa_lr();
                if self.affect_meta_params_enabled {
                    let meta = self.affect_meta.current();
                    self.plasticity
                        .set_jepa_lr(base_jepa_lr * (meta.plasticity_gain() as f64));
                }
                let neural_action_res = self.plasticity.consolidate_sleep(
                    &mut self.model,
                    &mut self.policy,
                    &self.config,
                    &self.memory,
                    &self.device,
                );
                if self.affect_meta_params_enabled {
                    self.plasticity.set_jepa_lr(base_jepa_lr);
                }
                if let Some(neural_action) = neural_action_res? {
                    sleep_neural_actions.push(neural_action);
                }
                let perc_actions = self.plasticity.consolidate_perceptual_adapters(
                    &mut self.perceptual_adapters,
                    &mut self.memory,
                    &self.device,
                )?;
                if !perc_actions.is_empty() {
                    self.vram_index.sync_modified_rows(&mut self.memory);
                    sleep_neural_actions.extend(perc_actions);
                }
                let _bank_rep = self
                    .construction_bank
                    .consolidate_in_sleep(&self.conversational_consolidation_config);
                let _ = self.style_recast_state.consolidate_halting_in_sleep();
                let (admitted_skills, _) = self.consolidate_procedural_skills_in_sleep_report();
                let minted_rel_abs = self.invent_relational_abstractions_in_sleep();
                let has_repair_work = self.memory.concept_programs().programs.iter().any(|p| {
                    p.status != neuroaxis_core::AbstractionStatus::Retired
                        && (!p.counterexamples.is_empty()
                            || p.is_unrepairable(&neuroaxis_core::RepairConfig::default()))
                });
                let repair_rep = if has_repair_work {
                    let use_visual_host = self.visual_reasoner.is_seeded()
                        && self
                            .visual_reasoner
                            .traces_belong_to_visual_host(self.memory.concept_programs());
                    if use_visual_host {
                        let rep = if let Some(host) = self.visual_reasoner.arena_host_mut() {
                            self.memory.repair_concept_programs_in_sleep(
                                &neuroaxis_core::RepairConfig::default(),
                                &[],
                                host,
                                self.epoch,
                            )
                        } else {
                            neuroaxis_core::RepairReport::default()
                        };
                        rep
                    } else {
                        let mut host = neuroaxis_core::NullProgramHost;
                        self.repair_concept_programs_in_sleep(
                            &neuroaxis_core::RepairConfig::default(),
                            &[],
                            &mut host,
                        )
                    }
                } else {
                    neuroaxis_core::RepairReport::default()
                };
                let stitch_rep = if !self.memory.concept_programs().wake_traces.is_empty() {
                    self.consolidate_concept_programs_in_sleep(&neuroaxis_core::StitchConfig::default())
                } else {
                    neuroaxis_core::StitchConsolidationReport::default()
                };
                let has_distill_work = !self.concept_runtime.concept_demos.is_empty()
                    || !self.concept_runtime.pending_h_jepa_transitions.is_empty()
                    || !self.concept_runtime.jepa1_sleep_buffer.dagger_recoveries.is_empty();
                if has_distill_work {
                    let mut lib = std::mem::take(self.memory.concept_programs_mut());
                    let _auto_rep = self.concept_runtime.distill_in_sleep(&mut lib, self.epoch, None);
                    self.memory.set_concept_programs(lib);
                }
                if admitted_skills > 0
                    || !minted_rel_abs.is_empty()
                    || !repair_rep.repaired.is_empty()
                    || !repair_rep.retired.is_empty()
                    || !stitch_rep.admitted_concepts.is_empty()
                {
                    self.vram_index.sync_modified_rows(&mut self.memory);
                }

                if self.retention_gate.take_synthetic_drift_armed() {
                    self.policy.invert_precision_for_drift_test();
                }

                let mut ret_report = self.retention_gate.evaluate_with_pre_sleep(
                    &self.model,
                    &self.policy,
                    &self.rim_pool,
                    &self.perceptual_adapters,
                    &self.memory,
                    &self.config,
                    &self.device,
                    Some(&pre_mem_snapshot),
                )?;
                if !ret_report.passed {
                    self.model = prev_model;
                    self.policy = prev_policy;
                    self.perceptual_adapters = prev_adapters;
                    self.rim_pool = prev_rim_pool;
                    self.rim_states = prev_rim_states;
                    self.construction_bank = prev_construction_bank;
                    self.style_recast_state = prev_style_recast_state;
                    self.style_recast_state.rollback_count =
                        self.style_recast_state.rollback_count.saturating_add(1);
                    *self.memory.procedural_skills_mut() = prev_procedural_skills;
                    self.memory
                        .set_relational_abstractions(prev_relational_abstractions);
                    self.memory.set_concept_programs(prev_concept_programs);
                    self.concept_runtime = prev_concept_runtime;
                    for (mod_id, protos) in prev_modality_protos {
                        for (cid, proto) in protos {
                            let _ = self.memory.update_perceptual_embedding(
                                cid,
                                mod_id.clone(),
                                proto,
                                true,
                            );
                        }
                    }
                    self.vram_index.sync_modified_rows(&mut self.memory);
                    self.retention_gate.record_rollback();
                    ret_report.rolled_back = true;
                }
                (ret_report, sleep_neural_actions)
            };
            if !ret_report.rolled_back {
                self.retention_gate
                    .refresh_domain_anchors(&self.memory, self.config.dim);
                actions.extend(sleep_neural_actions);
            }
            actions.push(CognitiveAction::SleepRetentionCheck {
                passed: ret_report.passed,
                rolled_back: ret_report.rolled_back,
                recall_retention: ret_report.recall_retention,
                policy_agreement: ret_report.policy_agreement,
                rim_agreement: ret_report.rim_agreement,
                jepa_finite: ret_report.jepa_finite,
                reason: ret_report.failure_reason.clone(),
                worst_domain_retention: ret_report.worst_domain_retention,
                worst_domain: ret_report.worst_domain.clone(),
            });
            self.last_retention_report = Some(ret_report);

            let cur_epoch = self.epoch;
            self.last_question_epoch
                .retain(|_, &mut prev| cur_epoch.saturating_sub(prev) < 2000);
            self.uncertain_encounters.retain(|cid, _| {
                self.memory
                    .concept(*cid)
                    .is_some_and(|n| n.nameless || n.provisional)
            });
            // Unsupervised morphology discovery during sleep for any acquired non-EN/PT language (`M34`/`M40`).
            if self.preferred_lang.as_str() != "en" && self.preferred_lang.as_str() != "pt" {
                let mut surfaces = Vec::new();
                for &cid in self.memory.concept_order() {
                    for (surf, _) in self.memory.lexemes_for_concept(cid, &self.preferred_lang) {
                        surfaces.push(surf.clone());
                    }
                }
                if surfaces.len() >= 6 {
                    let _ = self
                        .language_learner
                        .discover_productive_suffixes(&self.preferred_lang, &surfaces, 2);
                }
            }
            if next_cycle.is_multiple_of(64) {
                self.last_question_epoch.shrink_to_fit();
                self.uncertain_encounters.shrink_to_fit();
            }
            self.device.memory_cleanup();
            self.device.clone().autodiff().memory_cleanup();
            self.refresh_host_fast_path_if_enabled();
        }

        // 6. Competitive RIM bank + burn Global Workspace on device with ONE packed upload and ONE readback.
        let causal_vec = CausalTemporalSpecialist::build_signal(
            &self.cached_context_state,
            &memory_vec,
            &workspace_summary,
            dim,
        );
        let (surprise_vec, surprise_norm) = SurpriseDetectorSpecialist::build_signal(
            &sensory_vec,
            &self.cached_prev_pred,
            prediction_surprise,
            dim,
        );
        let memory_activity = recalled_associations
            .first()
            .map(|(_, _, s)| *s)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let context_persistence = l2_norm(&self.cached_context_state).clamp(0.0, 1.0);
        let cues = RimCueFeatures {
            has_text: if has_text { 1.0 } else { 0.0 },
            has_visual: if has_visual { 1.0 } else { 0.0 },
            is_multimodal: if is_multimodal { 1.0 } else { 0.0 },
            is_idle: if is_idle { 1.0 } else { 0.0 },
            unknown_ratio,
            surprise_norm,
            memory_activity,
            context_persistence,
        };

        let m_entities = sensory_entity_vecs.len().clamp(1, max_model_entities);
        let total_rows = 7 + m_entities;
        let mut packed_host = Vec::with_capacity(total_rows * dim);
        packed_host.extend_from_slice(&sensory_vec);
        packed_host.extend_from_slice(&memory_vec);
        packed_host.extend_from_slice(&self.cached_context_state);
        packed_host.extend_from_slice(&syntactic_vec);
        packed_host.extend_from_slice(&visual_vec);
        packed_host.extend_from_slice(&causal_vec);
        packed_host.extend_from_slice(&surprise_vec);
        for ent in sensory_entity_vecs.iter().take(m_entities) {
            if ent.len() == dim {
                packed_host.extend_from_slice(ent);
            } else {
                packed_host.extend(std::iter::repeat_n(0.0f32, dim));
            }
        }

        let live_action_cond = if is_idle {
            self.pending_action_cond = None;
            None
        } else {
            self.pending_action_cond.take()
        };
        let top_active_strength = direct_active
            .iter()
            .map(|(_, s)| *s)
            .fold(0.0f32, f32::max)
            .max(working_list.first().map(|(_, s)| *s).unwrap_or(0.0))
            .clamp(0.0, 1.0);
        let top_recall_strength = recalled_associations
            .first()
            .map(|(_, _, s)| *s)
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let policy_cues = PolicyCueFeatures {
            is_idle: if is_idle { 1.0 } else { 0.0 },
            has_text: if has_text { 1.0 } else { 0.0 },
            has_visual: if has_visual { 1.0 } else { 0.0 },
            unknown_ratio,
            surprise_norm,
            top_active_strength,
            top_recall_strength,
            idle_streak_norm: (self.idle_streak as f32 / 12.0).clamp(0.0, 1.0),
        };
        let slots_count = self.config.num_slots.max(1);
        let slots_len = slots_count * dim;
        let total_rims = self.rim_pool.total_specialists();
        let rim_scale = self.rim_write_scale.clamp(0.0, 2.0);
        let dt_ratio = (dt_secs / self.nominal_tick_secs.max(1e-3)).clamp(1.0, 1e6);

        let (next_slots, next_rim_states, combined_vals) = {
            let (
                step_device,
                step_model,
                step_rim_pool,
                step_policy,
                step_stasis_gate,
                step_gate_mat,
                step_slots,
                step_rim_states,
            ) = if let Some(ref hfp) = self.host_fast_path {
                (
                    &hfp.device,
                    &hfp.model,
                    &hfp.rim_pool,
                    &hfp.policy,
                    hfp.stasis_gate.as_ref(),
                    &hfp.rim_slot_gate_mat,
                    &hfp.slots,
                    &hfp.rim_states,
                )
            } else {
                (
                    &self.device,
                    &self.model,
                    &self.rim_pool,
                    &self.policy,
                    self.stasis_gate.as_ref(),
                    &self.rim_slot_gate_mat,
                    &self.slots,
                    &self.rim_states,
                )
            };

            let packed = Tensor::<2>::from_data(
                TensorData::new(packed_host, [total_rows, dim]),
                step_device,
            );
            let sensory_t = packed.clone().slice([0..1, 0..dim]);
            let memory_t = packed.clone().slice([1..2, 0..dim]);
            let context_t = packed.clone().slice([2..3, 0..dim]);
            let sp_inputs = [
                packed.clone().slice([3..4, 0..dim]),
                packed.clone().slice([4..5, 0..dim]),
                packed.clone().slice([5..6, 0..dim]),
                packed.clone().slice([6..7, 0..dim]),
            ];
            let sensory_entities_t = packed.slice([7..total_rows, 0..dim]).unsqueeze_dim::<3>(0);

            let (next_rim_states, workspace_write, sparse_weights) =
                step_rim_pool.forward_step_single(
                    step_rim_states.clone(),
                    sensory_t.clone(),
                    memory_t.clone(),
                    context_t,
                    &sp_inputs,
                    cues,
                );

            let effective_memory_t = if self.rim_write_residual_scale > 1e-6 {
                crate::model::l2_normalize_rows(
                    memory_t + workspace_write.mul_scalar(self.rim_write_residual_scale),
                    dim,
                )
            } else {
                memory_t
            };

            let slot_bias_delta = if rim_scale <= 1e-6 {
                None
            } else {
                Some(rim_routing_slot_bias_with_mat(
                    &sparse_weights,
                    step_gate_mat,
                    rim_scale,
                ))
            };

            let action_cond_t = live_action_cond.map(|act| {
                Tensor::<2>::from_data(
                    TensorData::new(act.to_vec(), [1, ACTION_COND_DIM]),
                    step_device,
                )
            });
            let dt_cond_t = if dt_ratio > 1.05 {
                let dt_feats = encode_dt_features(dt_ratio);
                Some(Tensor::<2>::from_data(
                    TensorData::new(dt_feats.to_vec(), [1, DT_COND_DIM]),
                    step_device,
                ))
            } else {
                None
            };

            let (next_slots, next_pred, next_pred_branches, next_context, epistemic_disp_t, think_used) =
                if self.execution_mode == neuroaxis_core::ExecutionMode::Deliberative
                    && step_model.profile() == crate::model::WorkspaceProfile::CoreV3
                {
                    let (out, steps_used) = step_model.forward_step_adaptive_think(
                        step_slots.clone().unsqueeze_dim::<3>(0),
                        sensory_entities_t,
                        None,
                        effective_memory_t,
                        action_cond_t.clone(),
                        dt_cond_t.clone(),
                        slot_bias_delta,
                        1,
                        self.deliberative_max_think_steps,
                        self.deliberative_dispersion_threshold,
                    );
                    (
                        out.next_slots.squeeze_dim::<2>(0),
                        out.pred_next,
                        out.pred_branches,
                        out.context_state,
                        out.epistemic_dispersion,
                        steps_used,
                    )
                } else {
                    let (ns, np, npb, nc, ed) = step_model.forward_step_single_entities_with_branches(
                        step_slots.clone(),
                        sensory_entities_t,
                        None,
                        effective_memory_t,
                        action_cond_t.clone(),
                        dt_cond_t.clone(),
                        slot_bias_delta,
                    );
                    (ns, np, npb, nc, ed, 1usize)
                };
            self.last_think_steps = think_used;
            let next_pred = if let (Some(sg), Some(act_t)) = (step_stasis_gate, action_cond_t) {
                if sg.dim() == dim {
                    let s_ctrl = crate::model::l2_normalize_rows(
                        WorkspaceModel::controllable_slot_summary(
                            &next_slots.clone().unsqueeze_dim::<3>(0),
                        ) + sensory_t.clone(),
                        dim,
                    );
                    let sg_dt = dt_cond_t.unwrap_or_else(|| {
                        Tensor::<2>::from_data(
                            TensorData::new(encode_dt_features(1.0).to_vec(), [1, DT_COND_DIM]),
                            step_device,
                        )
                    });
                    sg.blend_prediction(sensory_t, s_ctrl, next_pred, act_t, sg_dt)
                        .0
                } else {
                    next_pred
                }
            } else {
                next_pred
            };

            let cue_t = Tensor::<2>::from_data(
                TensorData::new(policy_cues.to_vec().to_vec(), [1, POLICY_CUE_DIM]),
                step_device,
            );
            let g_prior_t = Tensor::<2>::from_data(
                TensorData::new(
                    policy_cues
                        .expected_free_energy_with_affect(&pre_affect_snap)
                        .to_vec(),
                    [1, NUM_POLICY_ACTIONS],
                ),
                step_device,
            );
            let (policy_probs_t, _policy_val_t, free_energy_t) = step_policy.forward_step(
                next_slots.clone().mean_dim(0),
                next_context.clone(),
                cue_t,
                g_prior_t,
            );

            let combined = Tensor::cat(
                vec![
                    next_slots.clone().reshape([slots_len]),
                    next_pred.reshape([dim]),
                    next_context.reshape([dim]),
                    sparse_weights.reshape([total_rims]),
                    policy_probs_t.reshape([NUM_POLICY_ACTIONS]),
                    free_energy_t.reshape([1]),
                    epistemic_disp_t.reshape([1]),
                    next_pred_branches.reshape([NUM_FUTURE_BRANCHES * dim]),
                ],
                0,
            );
            let combined_vals = combined
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            (next_slots, next_rim_states, combined_vals)
        };

        let mut slot_norm_sum = 0.0f32;
        let mut slot_energies = Vec::with_capacity(slots_count);
        let mut next_summary = vec![0.0f32; dim];
        if let Some(slot_slice) = combined_vals.get(..slots_len) {
            for chunk in slot_slice.chunks_exact(dim) {
                let s_norm = l2_norm(chunk);
                slot_energies.push(s_norm);
                slot_norm_sum += s_norm;
                for (dst, &src) in next_summary.iter_mut().zip(chunk.iter()) {
                    *dst += src;
                }
            }
        }
        let inv_slots = 1.0 / (slots_count as f32);
        for v in &mut next_summary {
            *v *= inv_slots;
        }
        let workspace_energy = slot_norm_sum * inv_slots;
        let next_pred_vec = combined_vals
            .get(slots_len..slots_len + dim)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0; dim]);
        let next_context_vec = combined_vals
            .get(slots_len + dim..slots_len + dim * 2)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0; dim]);

        let mut active_specialists = Vec::new();
        let mut active_dynamic_specialists = Vec::new();
        let mut all_winner_weights = Vec::new();
        let w_start = slots_len + dim * 2;
        if let Some(w_slice) = combined_vals.get(w_start..w_start + total_rims) {
            for (idx, &w) in w_slice.iter().enumerate() {
                if w > 1e-4 {
                    all_winner_weights.push(w);
                    if idx < NUM_SPECIALISTS {
                        if let Some(kind) = SpecialistKind::from_index(idx) {
                            self.rim_activation_counts[idx] =
                                self.rim_activation_counts[idx].saturating_add(1);
                            active_specialists.push((kind, w));
                        }
                    } else {
                        let dyn_idx = idx - NUM_SPECIALISTS;
                        if let Some((spec_id, spec_name)) = self
                            .rim_pool
                            .dynamic_meta(dyn_idx)
                            .map(|(id, name)| (id, name.to_string()))
                        {
                            self.rim_pool.record_dynamic_activation(dyn_idx);
                            active_dynamic_specialists.push((spec_id, spec_name, w));
                        }
                    }
                }
            }
        }
        active_specialists.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        active_dynamic_specialists.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        all_winner_weights.sort_by(|a, b| b.total_cmp(a));
        let top_winner_weight = all_winner_weights.first().copied().unwrap_or(0.5);
        let winner_margin = if all_winner_weights.len() >= 2 {
            all_winner_weights[0] - all_winner_weights[1]
        } else {
            top_winner_weight
        };

        let p_start = w_start + total_rims;
        let policy_probs = combined_vals
            .get(p_start..p_start + NUM_POLICY_ACTIONS)
            .map(ranked_policy_probs)
            .unwrap_or_else(|| ranked_policy_probs(&[]));
        let free_energy = combined_vals
            .get(p_start + NUM_POLICY_ACTIONS)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let epistemic_dispersion = combined_vals
            .get(p_start + NUM_POLICY_ACTIONS + 1)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 2.0);

        let direct_top_strength = direct_active
            .iter()
            .map(|(_, s)| *s)
            .fold(0.0f32, f32::max)
            .clamp(0.0, 1.0);
        let has_provisional_or_emergent = direct_active.iter().any(|&(cid, _)| {
            self.memory
                .concept(cid)
                .map(|c| c.provisional || c.emergent_category.is_some())
                .unwrap_or(false)
        });

        if !is_idle && !is_internal_provenance && l2_norm(&sensory_vec) > 1e-4 {
            let mut label_hint = direct_active.iter().find_map(|&(cid, _)| {
                let is_closed = self
                    .memory
                    .concept(cid)
                    .map(|c| {
                        matches!(
                            c.canonical_pos,
                            PartOfSpeech::Determiner
                                | PartOfSpeech::Pronoun
                                | PartOfSpeech::Conjunction
                        )
                    })
                    .unwrap_or(false);
                if is_closed {
                    None
                } else {
                    Some(self.memory.label_for(cid, &self.preferred_lang))
                }
            });
            if label_hint.is_none() {
                if let SensoryInput::VisualPrototype {
                    label_hint: Some((_, w)),
                    ..
                } = &input
                {
                    label_hint = Some(w.clone());
                }
            }
            self.rim_pool.observe_awake_step(
                &sensory_vec,
                &memory_vec,
                &self.cached_context_state,
                cues,
                prediction_surprise,
                epistemic_dispersion,
                top_winner_weight,
                winner_margin,
                direct_top_strength,
                has_provisional_or_emergent,
                label_hint,
                self.epoch,
            );
        }

        let is_novel_step = !is_idle
            && (direct_top_strength < 0.60
                || unknown_ratio > 0.0
                || has_provisional_or_emergent
                || direct_active.iter().any(|&(cid, _)| {
                    self.memory
                        .concept(cid)
                        .map(|c| c.nameless)
                        .unwrap_or(false)
                }));
        let slots_before = std::mem::take(&mut self.cached_slots_flat);
        if let Some(ref mut hfp) = self.host_fast_path {
            hfp.slots = next_slots;
            hfp.rim_states = next_rim_states;
        } else {
            self.slots = next_slots;
            self.rim_states = next_rim_states;
        }
        if !is_internal_provenance {
            self.plasticity.observe_step_with_slots_and_action(
                &sensory_vec,
                &memory_vec,
                &next_summary,
                &next_context_vec,
                policy_cues,
                policy_probs[0].0,
                is_idle,
                is_novel_step,
                prediction_surprise,
                self.epoch,
                Some(&slots_before),
                live_action_cond,
            );
        }
        let branches_start = p_start + NUM_POLICY_ACTIONS + 2;
        let next_pred_branches_vecs: Vec<Vec<f32>> = combined_vals
            .get(branches_start..branches_start + NUM_FUTURE_BRANCHES * dim)
            .map(|slice| slice.chunks_exact(dim).map(|c| c.to_vec()).collect())
            .unwrap_or_default();

        self.cached_slots_flat = combined_vals
            .get(..slots_len)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| vec![0.0; slots_len]);
        self.cached_workspace_summary = next_summary;
        self.cached_prev_pred = next_pred_vec;
        self.cached_prev_pred_branches = next_pred_branches_vecs;
        self.last_epistemic_dispersion = epistemic_dispersion;
        self.cached_context_state = next_context_vec;
        self.cached_prev_sensory = sensory_vec;
        self.last_slot_energies = slot_energies.clone();

        // 7. Select autonomous cognitive actions via Active Inference posterior & generate speech.
        let active_concepts: Vec<(ConceptId, String, f32)> = working_list
            .iter()
            .take(6)
            .map(|&(cid, w)| (cid, self.memory.label_for(cid, &self.preferred_lang), w))
            .collect();

        let top_policy = policy_probs[0].0;
        let prob_of = |kind: PolicyActionKind| -> f32 {
            policy_probs
                .iter()
                .find(|(k, _)| *k == kind)
                .map(|(_, p)| *p)
                .unwrap_or(0.0)
        };

        if top_policy == PolicyActionKind::InternalRuminate
            || (is_idle && prob_of(PolicyActionKind::InternalRuminate) >= 0.30)
        {
            actions.push(CognitiveAction::InternalRuminate);
        }

        if let Some(&(top_rec, _, strength)) = recalled_associations.first() {
            if top_policy == PolicyActionKind::FocusAssociation
                || (prob_of(PolicyActionKind::FocusAssociation) >= 0.22 && strength > 0.25)
                || (!is_idle && strength > 0.35)
            {
                actions.push(CognitiveAction::FocusAssociation {
                    target: top_rec,
                    strength,
                });
            }
        }

        if !is_idle
            && !is_internal_provenance
            && !direct_active.is_empty()
            && (top_policy == PolicyActionKind::StoreEpisode
                || prob_of(PolicyActionKind::StoreEpisode) >= 0.28)
        {
            if prediction_surprise > 0.45 && direct_active.len() >= 2 {
                self.memory.strengthen_hebbian(&direct_active, 0.05, 0.0);
            }
            actions.push(CognitiveAction::StoreEpisode {
                surprise: prediction_surprise,
                active_count: direct_active.len(),
            });
        }

        if !is_idle && !is_internal_provenance && qa_answer.is_none() && negation_summary.is_none() {
            let newly_defined: Vec<ConceptId> = actions
                .iter()
                .filter_map(|a| match a {
                    CognitiveAction::LearnRelation { subject, .. } => {
                        Some(self.memory.canonical_id(*subject))
                    }
                    _ => None,
                })
                .collect();
            if let Some((uncertain_cid, is_nameless)) = direct_active
                .iter()
                .filter_map(|&(raw_cid, w)| {
                    let canon = self.memory.canonical_id(raw_cid);
                    if newly_defined.contains(&canon) {
                        return None;
                    }
                    let node = self.memory.concept(canon)?;
                    // A guessed category hides a word that thinking found nothing about (`M114`).
                    let known_gap =
                        self.uncertain_encounters.contains_key(&canon) && self.is_open_gap(canon);
                    ((node.nameless || node.provisional || known_gap) && w >= 0.45)
                        .then_some((canon, w, node.nameless))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
                .map(|(cid, _, nameless)| (cid, nameless))
            {
                let count = {
                    let entry = self.uncertain_encounters.entry(uncertain_cid).or_insert(0);
                    *entry = entry.saturating_add(1);
                    *entry
                };
                let cooldown_ok = self
                    .last_question_epoch
                    .get(&uncertain_cid)
                    .map(|&prev| self.epoch.saturating_sub(prev) >= 12)
                    .unwrap_or(true);
                if count >= 2 && cooldown_ok {
                    let base = if is_nameless { 0.62 } else { 0.55 };
                    let no_rel = if self.memory.relations_for(uncertain_cid).is_empty() {
                        0.16
                    } else {
                        0.0
                    };
                    let rec_term = 0.10 * ((count - 1) as f32).min(3.0) / 3.0;
                    let match_gap = (1.0 - direct_top_strength.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let uncertainty = (base
                        + 0.08 * surprise_norm
                        + 0.38 * epistemic_dispersion
                        + 0.22 * match_gap
                        + no_rel
                        + rec_term)
                        .clamp(0.35, 0.99);
                    let curiosity_drive = uncertainty
                        * (0.45
                            + 0.35 * prob_of(PolicyActionKind::FocusAssociation)
                            + 0.25 * prob_of(PolicyActionKind::StoreEpisode)
                            + 0.20 * prob_of(PolicyActionKind::EmitConceptualResponse));
                    if curiosity_drive >= 0.42 {
                        let style = (self.epoch as usize) % 3;
                        let question = compose_curiosity_question(
                            &self.memory,
                            &self.preferred_lang,
                            uncertain_cid,
                            style,
                        );
                        self.last_question_epoch.insert(uncertain_cid, self.epoch);
                        let surf = self.memory.label_for(uncertain_cid, &self.preferred_lang);
                        self.pending_clarification = Some(PendingClarification {
                            concept_id: uncertain_cid,
                            surface: surf,
                            lang: self.preferred_lang.clone(),
                            asked_epoch: self.epoch,
                        });
                        actions.push(CognitiveAction::AskQuestion {
                            target: uncertain_cid,
                            question,
                            uncertainty,
                        });
                    }
                }
            }
        }

        if has_text
            && !is_internal_provenance
            && !direct_active.is_empty()
            && qa_answer.as_ref().is_none_or(|q| q.grounded)
        {
            self.discourse_memory.observe_active_with_roles(
                &self.memory,
                &direct_active,
                latest_episode_roles.as_ref(),
                &self.preferred_lang,
            );
            if source == RelationSource::HumanDirect {
                let topic_vec_snap = self.discourse_memory.active_topic_vec();
                let topic_nbr_snap = self.discourse_memory.active_topic_concepts();
                let ctx_emb = self.contextual_text.as_ref().and_then(|enc| {
                    let lang = &self.preferred_lang;
                    enc.encode_sentences_with_lookup(
                        std::slice::from_ref(&input_summary),
                        |w| {
                            self.memory
                                .resolve_lexeme_with_topic(
                                    lang,
                                    w,
                                    None,
                                    topic_vec_snap,
                                    topic_nbr_snap,
                                )
                                .first()
                                .and_then(|&(c, _, _)| {
                                    self.memory.concept_embedding(self.memory.canonical_id(c))
                                })
                        },
                        &self.device,
                    )
                    .ok()
                    .and_then(|mut v| v.pop())
                });
                self.discourse_memory.update_active_topic(
                    &self.memory,
                    &direct_active,
                    ctx_emb.as_deref(),
                    0.55,
                );
            }
        }

        let materialized_now = actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::MaterializeCategory { .. }
                    | CognitiveAction::SpawnSpecialist { .. }
                    | CognitiveAction::PruneSpecialist { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                    | CognitiveAction::InducePerceptualConcept { .. }
                    | CognitiveAction::UnifyConcepts { .. }
                    | CognitiveAction::AskQuestion { .. }
            )
        });
        if (!active_concepts.is_empty() && (!is_idle || top_policy == PolicyActionKind::EmitConceptualResponse))
            || materialized_now
            || qa_answer.is_some()
            || negation_summary.is_some()
        {
            let summary = if let Some(ref neg_sum) = negation_summary {
                neg_sum.clone()
            } else if let Some(ref dec) = self.speech_decoder {
                decode_thought_to_speech_with_relations_and_grammar(
                    dec,
                    &self.memory,
                    &self.preferred_lang,
                    &self.cached_workspace_summary,
                    &self.cached_context_state,
                    &active_concepts,
                    &recalled_associations,
                    &actions,
                    qa_answer.as_ref(),
                    prediction_surprise,
                    free_energy,
                    is_idle,
                    &reasoning_chain,
                    &self.grammar_rules,
                )
                .0
            } else if let Some(ref qa) = qa_answer {
                qa.answer.clone()
            } else {
                generate_conceptual_response_with_grammar(
                    &self.memory,
                    &self.preferred_lang,
                    &active_concepts,
                    &recalled_associations,
                    &actions,
                    prediction_surprise,
                    &self.grammar_rules,
                )
            };
            let ids: Vec<ConceptId> = active_concepts.iter().map(|(id, _, _)| *id).collect();
            actions.push(CognitiveAction::EmitConceptualResponse {
                active_concepts: ids,
                summary,
            });
        }

        // Update temporal timestamps and subjective cognitive time density EMA.
        let induced_count = actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    CognitiveAction::InduceConcept { .. }
                        | CognitiveAction::InducePerceptualConcept { .. }
                )
            })
            .count() as f32;
        let novel_events = induced_count + if is_novel_step { 0.5 } else { 0.0 };
        let inst_density = if is_idle {
            0.0
        } else {
            ((prediction_surprise + epistemic_dispersion + novel_events) / dt_secs.max(0.25))
                .clamp(0.0, 10.0)
        };
        let density_alpha = (1.0 - exponential_decay_factor(dt_secs, 5.0)).clamp(0.15, 0.75);
        self.subjective_time_density =
            (1.0 - density_alpha) * self.subjective_time_density + density_alpha * inst_density;
        if !is_idle && !is_internal_provenance && source == RelationSource::HumanDirect {
            self.last_user_unix_secs = now_unix_secs;
        }
        if novel_events > 0.0 {
            self.last_novel_unix_secs = now_unix_secs;
        }
        if should_sleep {
            self.last_sleep_unix_secs = now_unix_secs;
        }

        let did_sleep = actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
            )
        });
        let has_spoken_action = !is_idle
            && !did_sleep
            && !is_internal_provenance
            && actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::EmitConceptualResponse { .. }
                        | CognitiveAction::AskQuestion { .. }
                )
            });
        let mut router_gates = if let Some(ref router) = self.output_router {
            router
                .infer(
                    &self.cached_workspace_summary,
                    &self.cached_context_state,
                    policy_cues,
                    &policy_probs,
                    is_idle,
                )
                .map(|d| d.all_gates)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if has_spoken_action {
            let speech_in_top2 = router_gates
                .iter()
                .filter(|(k, _)| *k != DecoderChannelKind::Silent)
                .take(2)
                .any(|(k, p)| {
                    *p >= 0.25
                        && matches!(
                            k,
                            DecoderChannelKind::BrocaSpeech
                                | DecoderChannelKind::LlmTalker
                                | DecoderChannelKind::TextVocoder
                                | DecoderChannelKind::AudioSpeech
                        )
                });
            let silent_suppresses = router_gates
                .first()
                .is_some_and(|(k, p)| *k == DecoderChannelKind::Silent && *p >= 0.55);
            if router_gates.is_empty() || silent_suppresses || !speech_in_top2 {
                let target_prob = (prob_of(PolicyActionKind::EmitConceptualResponse) * 0.85)
                    .clamp(0.45, 0.90);
                router_gates.retain(|(k, _)| *k != DecoderChannelKind::BrocaSpeech);
                if silent_suppresses {
                    for (k, p) in &mut router_gates {
                        if *k == DecoderChannelKind::Silent && *p >= 0.50 {
                            *p = 0.20;
                        }
                    }
                }
                let other_sum: f32 = router_gates.iter().map(|(_, p)| (*p).max(0.0)).sum();
                if other_sum > 1e-6 {
                    let scale = (1.0 - target_prob) / other_sum;
                    for (_, p) in &mut router_gates {
                        *p = (*p).max(0.0) * scale;
                    }
                }
                router_gates.push((DecoderChannelKind::BrocaSpeech, target_prob));
                router_gates.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| a.0.index().cmp(&b.0.index()))
                });
            }
        }
        let ext_hazard = std::mem::take(&mut self.pending_hazard_contact);
        let ext_goal = std::mem::take(&mut self.pending_goal_progress);
        let ext_emp = self.pending_empowerment;
        let affect_snap = self.affect.step(neuroaxis_core::AffectSignals {
            prediction_surprise,
            epistemic_dispersion,
            workspace_energy,
            hazard_contact: ext_hazard,
            goal_progress: ext_goal,
            empowerment_proxy: ext_emp,
            is_idle,
            is_sleep: did_sleep,
            dt_secs: dt_secs.max(0.05),
            resource_pressure: self.resource_pressure_ema,
        });
        // Strict one-way broadcast: AffectSnapshot -> private affect_meta (never read by policies/planners).
        let _ = self.affect_meta.update(&affect_snap, prediction_surprise);

        // Auto-dispatch compiled read-only CPU JEPA-1 reflex on live embodied sensorimotor ticks (`M137`).
        if !is_idle
            && !is_internal_provenance
            && !self.concept_runtime.concept_to_expert.is_empty()
        {
            let embodied_frame_opt = match &input {
                SensoryInput::MultiFrame(frames) => frames.iter().find(|f| {
                    f.modality == ModalityId::sensor()
                        || f.modality == ModalityId::motor()
                        || f.modality == ModalityId::tactile()
                }),
                SensoryInput::PerceptualFrame(f)
                    if f.modality == ModalityId::sensor()
                        || f.modality == ModalityId::motor()
                        || f.modality == ModalityId::tactile() =>
                {
                    Some(f)
                }
                _ => None,
            };
            if let Some(ef) = embodied_frame_opt {
                let ts_ms = now_unix_secs.saturating_mul(1000);
                let mut obs = neuroaxis_core::Jepa1Observation {
                    s1_obs: neuroaxis_core::S1Observation {
                        affect_pain: affect_snap.pain,
                        affect_overload_pain: affect_snap.overload_pain,
                        prediction_surprise,
                        timestamp_ms: ts_ms,
                        ..neuroaxis_core::S1Observation::default()
                    },
                    timestamp_ms: ts_ms,
                    ..neuroaxis_core::Jepa1Observation::default()
                };
                let src = match ef.raw_features.as_deref() {
                    Some(rf) if !rf.is_empty() => rf,
                    _ => ef.embedding.as_slice(),
                };
                for (dst, &v) in obs.s1_obs.sensor_channels.iter_mut().zip(src.iter()) {
                    if v.is_finite() {
                        *dst = v.clamp(-10.0, 10.0);
                    }
                }
                for (dst, &v) in obs.features.iter_mut().zip(src.iter()) {
                    if v.is_finite() {
                        *dst = v.clamp(-10.0, 10.0);
                    }
                }
                let target_cid = self
                    .concept_runtime
                    .select_in_distribution_reflex(
                        self.memory.concept_programs(),
                        &self.memory,
                        &ef.embedding,
                        &obs,
                        0.25,
                        0.55,
                    )
                    .map(|(cid, _)| cid);
                if let Some(cid) = target_cid {
                    let mut goal_z = [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM];
                    if let Some(emb) = self.memory.concept_embedding(cid) {
                        for (dst, &v) in goal_z.iter_mut().zip(emb.iter()) {
                            *dst = if v.is_finite() { v } else { 0.0 };
                        }
                    }
                    let res = self.try_execute_jepa1_reflex(
                        cid,
                        &obs,
                        goal_z,
                        prediction_surprise,
                        affect_snap.pain,
                    );
                    match &res {
                        crate::concept_runtime::ReflexAttemptResult::Executed {
                            expert_id,
                            action_chunk,
                            latency_us,
                        } => {
                            self.last_think_steps = 1;
                            self.last_jepa1_fallback = None;
                            let act_dim = action_chunk
                                .action_dim
                                .min(neuroaxis_core::JEPA1_MAX_ACTION_DIM);
                            let act_vec: Vec<f32> = action_chunk.steps[0][..act_dim].to_vec();
                            let axes = [
                                act_vec.first().copied().unwrap_or(0.0),
                                act_vec.get(1).copied().unwrap_or(0.0),
                                act_vec.get(2).copied().unwrap_or(0.0),
                            ];
                            let cmd = MotorCommand {
                                epoch: self.epoch,
                                kind: neuroaxis_core::MotorActionKind::Approach,
                                target_concept: Some(cid),
                                target_label: None,
                                axes,
                                intensity: axes
                                    .iter()
                                    .map(|v| v.abs())
                                    .fold(0.0f32, f32::max)
                                    .clamp(0.0, 1.0),
                                reason: format!("jepa1_reflex:{}", expert_id.0),
                            };
                            self.record_motor_command(&cmd);
                            actions.push(CognitiveAction::EmitMotorReflex {
                                concept_id: cid,
                                expert_id: expert_id.0.clone(),
                                action: act_vec,
                                latency_us: *latency_us,
                            });
                        }
                        crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram {
                            concept_id,
                            reason,
                            ..
                        } => {
                            self.last_think_steps = self.deliberative_max_think_steps.max(2);
                            self.concept_runtime.record_nmi_dagger_sample(
                                *concept_id,
                                &obs,
                                goal_z,
                                *reason,
                            );
                            let prog_opt = self.memory.concept_programs().get(*concept_id).cloned();
                            let sample_args: Vec<neuroaxis_core::ConceptValue> = prog_opt
                                .as_ref()
                                .map(|p| {
                                    p.param_types
                                        .iter()
                                        .enumerate()
                                        .map(|(i, ty)| match ty {
                                            neuroaxis_core::ConceptType::Bool => {
                                                neuroaxis_core::ConceptValue::Bool(
                                                    obs.features.get(i).copied().unwrap_or(0.0)
                                                        > 0.0,
                                                )
                                            }
                                            _ => neuroaxis_core::ConceptValue::Int(
                                                obs.features
                                                    .get(i)
                                                    .copied()
                                                    .unwrap_or(0.0)
                                                    .round()
                                                    as i64,
                                            ),
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            self.memory.concept_programs_mut().record_program_outcome(
                                *concept_id,
                                false,
                                neuroaxis_core::ProgramExecutionSample {
                                    args: sample_args.clone(),
                                    expected: None,
                                    actual: None,
                                    failure: Some(format!("jepa1_nmi:{reason:?}")),
                                    recovery_expr: None,
                                    epoch: self.epoch,
                                },
                            );
                            if let Some(prog) = prog_opt {
                                let mut noop = neuroaxis_core::NullProgramHost;
                                let fb_expr = match &prog.body {
                                    neuroaxis_core::ConceptExpr::Fallback(branches)
                                        if branches.len() >= 2 =>
                                    {
                                        &branches[1]
                                    }
                                    other => other,
                                };
                                let eval_res = neuroaxis_core::evaluate_expr(
                                    fb_expr,
                                    &sample_args,
                                    self.memory.concept_programs(),
                                    &mut noop,
                                    neuroaxis_core::EvalBudget::default(),
                                )
                                .map_err(|e| format!("{e:?}"));
                                if let Ok(ref val) = eval_res {
                                    let safe_x = match val {
                                        neuroaxis_core::ConceptValue::Int(v) => *v as f32,
                                        _ => 0.0,
                                    };
                                    let cmd = MotorCommand {
                                        epoch: self.epoch,
                                        kind: neuroaxis_core::MotorActionKind::Hold,
                                        target_concept: Some(*concept_id),
                                        target_label: None,
                                        axes: [safe_x.clamp(-1.0, 1.0), 0.0, 0.0],
                                        intensity: safe_x.abs().clamp(0.0, 1.0),
                                        reason: format!("jepa1_nmi_fallback:{reason:?}"),
                                    };
                                    self.record_motor_command(&cmd);
                                }
                                self.last_jepa1_fallback = Some((*concept_id, eval_res));
                            }
                        }
                        crate::concept_runtime::ReflexAttemptResult::NoCompiledExpert => {}
                    }
                    self.last_jepa1_reflex = Some(res);
                } else {
                    self.last_jepa1_reflex = None;
                    self.last_jepa1_fallback = None;
                }
            }
        }

        // Record compact real System-2 demonstration on active non-inner-voice ticks so sleep
        // can compile/refine System 1 autonomic skills (`M33`/`M40`).
        if !is_idle && !is_internal_provenance {
            let best_pol_idx = policy_probs
                .first()
                .map(|(k, _)| k.index())
                .unwrap_or(0)
                .min(4);
            let mut obs = S1Observation {
                affect_pain: affect_snap.pain,
                affect_overload_pain: affect_snap.overload_pain,
                prediction_surprise,
                timestamp_ms: now_unix_secs.saturating_mul(1000),
                ..S1Observation::default()
            };
            obs.sensor_channels[0] = workspace_energy.clamp(0.0, 1.0);
            obs.sensor_channels[1] = surprise_norm.clamp(0.0, 1.0);
            obs.sensor_channels[2] = top_active_strength.clamp(0.0, 1.0);
            obs.sensor_channels[3] = top_recall_strength.clamp(0.0, 1.0);
            obs.sensor_channels[4] = affect_snap.joy.clamp(0.0, 1.0);
            obs.sensor_channels[5] = affect_snap.boredom.clamp(0.0, 1.0);
            self.record_s2_demonstration(obs, best_pol_idx, [0.0, 0.0, 0.0]);
        }

        if !self.memory.relational_abstractions().is_empty() {
            if let Some(ref qa) = qa_answer {
                let subj_opt = qa
                    .target_concept
                    .or_else(|| qa.active_concepts.first().map(|(c, _)| *c));
                if let Some(subj_cid) = subj_opt {
                    let mut derivs = crate::reasoning::AbstractReasoner::infer_relational_abstractions(
                        &self.memory,
                        subj_cid,
                    );
                    derivs.sort_by(|a, b| {
                        b.abstraction_level
                            .cmp(&a.abstraction_level)
                            .then_with(|| b.confidence.total_cmp(&a.confidence))
                    });
                    for d in &derivs {
                        self.mark_abstraction_active(d.predicate_concept);
                    }
                    self.last_relational_derivations = derivs;
                }
            }
        }
        self.last_qa_result = qa_answer.clone();
        let mut telemetry = EpochTelemetry {
            epoch: self.epoch,
            input_summary,
            active_concepts,
            recalled_associations,
            workspace_energy,
            slot_energies,
            prediction_surprise,
            active_specialists,
            active_dynamic_specialists,
            policy_probs,
            free_energy,
            epistemic_dispersion,
            elapsed_dt_secs: dt_secs,
            subjective_time_density: self.subjective_time_density,
            timestamp_unix_secs: now_unix_secs,
            router_gates,
            is_inner_voice: is_inner_voice_tick,
            is_imagination: is_imagination_tick,
            affect: affect_snap,
            thought_ir: None,
            turn_speech_plan: None,
            contrast_correction: contrast_correction_record.clone(),
            actions,
        };
        // Emit explicit, ToM-unfolded `TurnSpeechPlan` & `ThoughtIR` strictly on active
        // non-idle/non-sleep/non-internal spoken or Q&A ticks (`M125-1`, `M138`).
        if !is_idle
            && !did_sleep
            && !is_internal_provenance
            && (has_spoken_action || qa_answer.is_some() || contrast_correction_record.is_some())
        {
            let raw_text = match &input {
                SensoryInput::Utterance { text, .. } => text.as_str(),
                _ => "",
            };
            let listener_id = self.discourse_memory.current_speaker().map(|(id, _)| *id);
            let planned = self.build_thought_ir_trajectory(&telemetry, raw_text, listener_id);
            telemetry.thought_ir = Some(planned.ir);
            telemetry.turn_speech_plan = Some(planned.plan);
        }
        Ok(telemetry)
    }

    /// Processes a multi-sentence or compound paragraph as ordered clause utterances while
    /// maintaining rolling `DiscourseMemory` coreference and slow-slot workspace context.
    pub fn step_paragraph(
        &mut self,
        lang: &LanguageTag,
        paragraph: &str,
    ) -> Result<Vec<EpochTelemetry>, WorkspaceError> {
        let src = self.relation_source();
        self.step_paragraph_with_source(lang, paragraph, src)
    }

    /// Processes a multi-sentence or compound paragraph with explicit relation provenance (`source`).
    pub fn step_paragraph_with_source(
        &mut self,
        lang: &LanguageTag,
        paragraph: &str,
        source: RelationSource,
    ) -> Result<Vec<EpochTelemetry>, WorkspaceError> {
        let norm = normalize_discourse_text_with_grammar(paragraph, lang, false, &self.grammar_rules);
        let mut clauses = segment_clauses_with_grammar(&norm.normalized, lang, &self.grammar_rules);
        if clauses.is_empty() {
            let trimmed = norm.normalized.trim();
            if !trimmed.is_empty() {
                clauses.push(trimmed.to_string());
            }
        }
        let mut traces = Vec::with_capacity(clauses.len());
        for clause in clauses {
            traces.push(self.step_with_source(
                SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: clause,
                },
                source,
            )?);
        }
        Ok(traces)
    }

    /// Processes a complete multi-clause user turn (`M138`), ingesting every clause, binding
    /// first-person speaker self-facts (`HumanDirect`), aggregating compound triggers (e.g.
    /// `Greet` + `ShareAffect`) into ONE sequential [`neuroaxis_core::TurnSpeechPlan`], and
    /// recording spoken `(subj, rel, obj)` triples for hard follow-up novelty exclusion.
    pub fn step_user_turn(
        &mut self,
        lang: &LanguageTag,
        raw_text: &str,
    ) -> Result<EpochTelemetry, WorkspaceError> {
        let trimmed = raw_text.trim();
        let src = self.relation_source();

        // 1. Bind first-person speaker self-facts cleanly before clause ingestion so unknown
        //    proper names (e.g. "Eduardo") never abort the turn with an AskClarification sentence.
        let self_facts =
            crate::speak_planner::extract_speaker_self_facts(lang, trimmed, &self.grammar_rules);
        if !self_facts.is_empty() {
            self.ensure_dialogue_agents();
            if let Some((speaker_cid, _)) = self.discourse_memory.current_speaker().cloned() {
                let dim = self.memory.dim().max(1);
                let scid = self.memory.canonical_id(speaker_cid);
                let ensure_entity = |mem: &mut AssociativeMemory, label: &str, seed_tag: &str| -> Option<ConceptId> {
                    if let Some(&(existing, _)) = mem.resolve_lexeme(lang, label).first() {
                        return Some(mem.canonical_id(existing));
                    }
                    let cid = mem
                        .insert_concept(
                            neuroaxis_core::SemanticCategory::Unknown,
                            PartOfSpeech::Noun,
                            None,
                            neuroaxis_core::deterministic_unit_vec(
                                neuroaxis_core::stable_hash(format!("{seed_tag}:{label}").as_bytes()),
                                dim,
                            ),
                            None,
                            self.epoch,
                        )
                        .ok()?;
                    mem.bind_lexeme_hebbian(label, lang.clone(), cid, 0.98);
                    mem.set_canonical_label(cid, lang.clone(), label);
                    Some(cid)
                };
                if let Some(ref name) = self_facts.name {
                    if let Some(ncid) = ensure_entity(&mut self.memory, name, "speaker_name") {
                        self.memory.learn_relation_with_source(
                            scid,
                            SemanticRelationKind::Associated,
                            ncid,
                            0.95,
                            self.epoch,
                            RelationSource::HumanDirect,
                        );
                    }
                }
                if let Some(ref loc) = self_facts.location {
                    if let Some(lcid) = ensure_entity(&mut self.memory, loc, "speaker_loc") {
                        let _ = self.memory.supersede_relation_with_source(
                            scid,
                            SemanticRelationKind::LocatedIn,
                            lcid,
                            0.95,
                            self.epoch,
                            RelationSource::HumanDirect,
                        );
                    }
                }
            }
        }

        // 2. Ingest every clause while keeping rolling discourse context intact.
        let norm = normalize_discourse_text_with_grammar(trimmed, lang, false, &self.grammar_rules);
        let mut clauses = segment_clauses_with_grammar(&norm.normalized, lang, &self.grammar_rules);
        if clauses.is_empty() && !trimmed.is_empty() {
            clauses.push(trimmed.to_string());
        }
        let mut traces = Vec::with_capacity(clauses.len().max(1));
        for cl in &clauses {
            traces.push(self.step_with_source(
                SensoryInput::Utterance {
                    lang: lang.clone(),
                    text: cl.clone(),
                },
                src,
            )?);
        }
        let Some(mut last_tel) = traces.pop() else {
            return Err(WorkspaceError::Store("empty user turn".to_string()));
        };
        // Preserve peak public affect strain/fatigue across multi-clause turns (e.g. "Hi! How are you?").
        for t in &traces {
            if t.affect.pain > last_tel.affect.pain
                || t.affect.overload_pain > last_tel.affect.overload_pain
                || t.affect.hazard_pain > last_tel.affect.hazard_pain
                || t.affect.valence < last_tel.affect.valence - 0.15
            {
                last_tel.affect = t.affect;
            }
        }

        // 3. Aggregate compound triggers (e.g. Greet + ShareAffect) and contrast corrections across clauses.
        let any_greet = clauses
            .iter()
            .any(|c| crate::speak_planner::detect_greeting_clause(lang, c, &self.grammar_rules))
            || crate::speak_planner::detect_greeting_clause(lang, trimmed, &self.grammar_rules);
        let any_affect_q = clauses
            .iter()
            .any(|c| crate::speak_planner::detect_affect_query(lang, c, &self.grammar_rules))
            || crate::speak_planner::detect_affect_query(lang, trimmed, &self.grammar_rules);
        let corr_from_turn = last_tel
            .contrast_correction
            .clone()
            .or_else(|| traces.iter().rev().find_map(|t| t.contrast_correction.clone()))
            .or_else(|| {
                // Multilingual fallback for contrast & pure-negative belief corrections
                // (e.g. "Actually, a whale is not a fish.", "No, a dolphin is not a fish.",
                //  ES "En realidad, una ballena es un mamífero, no un pez.").
                let cleaned = trimmed.trim_end_matches(['.', '!']);
                let lc = cleaned.to_lowercase();
                let openers = [
                    "actually,",
                    "actually ",
                    "no,",
                    "no ",
                    "nope,",
                    "nope ",
                    "na verdade,",
                    "na verdade ",
                    "não,",
                    "nao,",
                    "en realidad,",
                    "en realidad ",
                    "eigentlich,",
                    "eigentlich ",
                    "nein,",
                    "nein ",
                ];
                let (stripped, had_opener) = if let Some(rest) =
                    openers.iter().find_map(|op| lc.strip_prefix(op))
                {
                    let off = cleaned.len().saturating_sub(rest.len());
                    (cleaned.get(off..).map(str::trim).unwrap_or(cleaned), true)
                } else {
                    (cleaned, false)
                };
                let strip_art = |s: &str| {
                    let mut t = s.trim();
                    for a in [
                        "einen ", "eine ", "ein ", "keinen ", "keine ", "kein ", "der ", "die ",
                        "das ", "una ", "un ", "el ", "la ", "uma ", "um ", "the ", "an ", "a ",
                    ] {
                        if let Some(rest) = t.strip_prefix(a) {
                            t = rest.trim();
                        }
                    }
                    t.to_string()
                };
                let dim = self.memory.dim().max(1);
                let ensure = |mem: &mut AssociativeMemory, label: &str| -> Option<ConceptId> {
                    if let Some(&(cid, _)) = mem.resolve_lexeme(lang, label).first() {
                        return Some(mem.canonical_id(cid));
                    }
                    let cid = mem
                        .insert_concept(
                            neuroaxis_core::SemanticCategory::Unknown,
                            PartOfSpeech::Noun,
                            None,
                            neuroaxis_core::deterministic_unit_vec(
                                neuroaxis_core::stable_hash(
                                    format!("corr:{}:{label}", lang.as_str()).as_bytes(),
                                ),
                                dim,
                            ),
                            None,
                            self.epoch,
                        )
                        .ok()?;
                    mem.bind_lexeme_hebbian(label, lang.clone(), cid, 0.95);
                    mem.set_canonical_label(cid, lang.clone(), label);
                    Some(cid)
                };

                // Branch A: comma/semicolon positive+negative contrast (`"X is Y, not Z"`).
                if let Some((left, right)) =
                    stripped.split_once(',').or_else(|| stripped.split_once(';'))
                {
                    let neg_cues = ["not ", "não ", "nao ", "no ", "nicht "];
                    let r_lc = right.trim().to_lowercase();
                    if let Some(rej_raw) = neg_cues.iter().find_map(|c| r_lc.strip_prefix(c)) {
                        let copulas = [" is ", " é ", " es ", " ist "];
                        let l_lc = left.trim().to_lowercase();
                        if let Some((subj_raw, obj_raw)) =
                            copulas.iter().find_map(|c| l_lc.split_once(c))
                        {
                            let subj = strip_art(subj_raw);
                            let asserted = strip_art(obj_raw);
                            let retracted = strip_art(rej_raw);
                            if !subj.is_empty()
                                && !asserted.is_empty()
                                && !retracted.is_empty()
                                && asserted != retracted
                            {
                                let (sc, ac, rc) = (
                                    ensure(&mut self.memory, &subj)?,
                                    ensure(&mut self.memory, &asserted)?,
                                    ensure(&mut self.memory, &retracted)?,
                                );
                                self.memory.retract_relation_target_with_source(
                                    sc,
                                    SemanticRelationKind::Hypernym,
                                    rc,
                                    self.epoch,
                                    RelationSource::HumanDirect,
                                );
                                self.memory.learn_relation_with_source(
                                    sc,
                                    SemanticRelationKind::Hypernym,
                                    ac,
                                    0.95,
                                    self.epoch,
                                    RelationSource::HumanDirect,
                                );
                                return Some(neuroaxis_core::ContrastCorrectionRecord {
                                    subject: subj,
                                    retracted_object: retracted,
                                    asserted_object: asserted,
                                    relation: SemanticRelationKind::Hypernym,
                                });
                            }
                        }
                    }
                }

                // Branch B: pure negative copula correction (`"Actually, a whale is not a fish."`,
                // `"No, a dolphin is not a fish."`, DE V2 `"Eigentlich ist ein Wal kein Fisch."`).
                if trimmed.ends_with('?') {
                    return None;
                }
                let s_lc = stripped.to_lowercase();
                let parsed_neg: Option<(&str, &str)> = if let Some(after_v2) =
                    s_lc.strip_prefix("ist ").or_else(|| s_lc.strip_prefix("sind "))
                {
                    [" kein ", " keine ", " keinen ", " nicht "]
                        .iter()
                        .find_map(|sep| after_v2.split_once(sep))
                } else {
                    [
                        " is not ",
                        " isn't ",
                        " are not ",
                        " aren't ",
                        " não é ",
                        " nao e ",
                        " não são ",
                        " nao sao ",
                        " no es ",
                        " no son ",
                        " ist kein ",
                        " ist keine ",
                        " ist keinen ",
                        " ist nicht ",
                        " sind keine ",
                        " sind nicht ",
                    ]
                    .iter()
                    .find_map(|sep| s_lc.split_once(sep))
                };
                let (subj_raw, rej_raw) = parsed_neg?;
                let subj = strip_art(subj_raw);
                let retracted = strip_art(rej_raw);
                if subj.is_empty()
                    || retracted.is_empty()
                    || subj.split_whitespace().count() > 3
                    || retracted.split_whitespace().count() > 3
                    || subj == retracted
                {
                    return None;
                }
                let existing_sc = self
                    .memory
                    .resolve_lexeme(lang, &subj)
                    .first()
                    .map(|&(c, _)| self.memory.canonical_id(c));
                let existing_rc = self
                    .memory
                    .resolve_lexeme(lang, &retracted)
                    .first()
                    .map(|&(c, _)| self.memory.canonical_id(c));
                let rel_existed = existing_sc.zip(existing_rc).is_some_and(|(sc, rc)| {
                    self.memory.all_relations_for(sc).into_iter().any(|r| {
                        self.memory.canonical_id(r.subject) == sc
                            && r.relation == SemanticRelationKind::Hypernym
                            && self.memory.canonical_id(r.target) == rc
                    })
                });
                if !had_opener && !rel_existed {
                    return None;
                }
                let sc = existing_sc.or_else(|| ensure(&mut self.memory, &subj))?;
                let rc = existing_rc.or_else(|| ensure(&mut self.memory, &retracted))?;
                self.memory.retract_relation_target_with_source(
                    sc,
                    SemanticRelationKind::Hypernym,
                    rc,
                    self.epoch,
                    RelationSource::HumanDirect,
                );
                Some(neuroaxis_core::ContrastCorrectionRecord {
                    subject: subj,
                    retracted_object: retracted,
                    asserted_object: String::new(),
                    relation: SemanticRelationKind::Hypernym,
                })
            });
        if corr_from_turn.is_some() {
            last_tel.contrast_correction = corr_from_turn;
        }
        let listener_id = self.discourse_memory.current_speaker().map(|(id, _)| *id);

        // If speaker just shared self-facts (e.g. "My name is Eduardo and I live in Germany."),
        // acknowledge warmly with structured facts instead of failing on unknown proper name.
        let plan = if !self_facts.is_empty() && !trimmed.ends_with('?') {
            let mut steps = Vec::new();
            let mut first = true;
            if let Some(ref name) = self_facts.name {
                steps.push(neuroaxis_core::ThoughtStepAction::Speak(
                    neuroaxis_core::SpeakIntent {
                        act: neuroaxis_core::SpeakAct::AcknowledgeTeach,
                        link: neuroaxis_core::DiscourseLink::Start,
                        target_lang: lang.clone(),
                        register: neuroaxis_core::SpeechRegister::Conversational,
                        listener_id,
                        nodes: vec![neuroaxis_core::ThoughtNode::Proposition {
                            predicate: ConceptId(0xFFFF_0009),
                            predicate_label: "name-is".to_string(),
                            subject: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                                id: ConceptId(0),
                                surface: "you".to_string(),
                            }),
                            object: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                                id: ConceptId(0),
                                surface: name.clone(),
                            }),
                            polarity: true,
                            confidence: 0.98,
                        }],
                        strict_verbatim: vec![name.clone()],
                        affect_tone_hint: neuroaxis_core::AffectToneHint::from_public_affect(
                            &last_tel.affect,
                            0.95,
                            "warm",
                        ),
                        epoch: last_tel.epoch,
                        context: neuroaxis_core::SpeakContext {
                            user_cue: Some(trimmed.to_string()),
                            prev_spoken: Vec::new(),
                        },
                        ..neuroaxis_core::SpeakIntent::default()
                    },
                ));
                first = false;
            }
            if let Some(ref loc) = self_facts.location {
                steps.push(neuroaxis_core::ThoughtStepAction::Speak(
                    neuroaxis_core::SpeakIntent {
                        act: neuroaxis_core::SpeakAct::AcknowledgeTeach,
                        link: if first {
                            neuroaxis_core::DiscourseLink::Start
                        } else {
                            neuroaxis_core::DiscourseLink::Continue
                        },
                        target_lang: lang.clone(),
                        register: neuroaxis_core::SpeechRegister::Conversational,
                        listener_id,
                        nodes: vec![neuroaxis_core::ThoughtNode::Proposition {
                            predicate: ConceptId(0xFFFF_0003),
                            predicate_label: "located-in".to_string(),
                            subject: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                                id: ConceptId(0),
                                surface: "you".to_string(),
                            }),
                            object: Box::new(neuroaxis_core::ThoughtNode::NamedConcept {
                                id: ConceptId(0),
                                surface: loc.clone(),
                            }),
                            polarity: true,
                            confidence: 0.98,
                        }],
                        strict_verbatim: vec![loc.clone()],
                        affect_tone_hint: neuroaxis_core::AffectToneHint::from_public_affect(
                            &last_tel.affect,
                            0.95,
                            "warm",
                        ),
                        epoch: last_tel.epoch,
                        context: neuroaxis_core::SpeakContext {
                            user_cue: Some(if self_facts.name.is_some() {
                                match lang.as_str() {
                                    "pt" => format!("Eu moro em {loc}."),
                                    "es" => format!("Vivo en {loc}."),
                                    "de" => format!("Ich wohne in {loc}."),
                                    _ => format!("I live in {loc}."),
                                }
                            } else {
                                trimmed.to_string()
                            }),
                            prev_spoken: Vec::new(),
                        },
                        ..neuroaxis_core::SpeakIntent::default()
                    },
                ));
            }
            steps.push(neuroaxis_core::ThoughtStepAction::Yield);
            neuroaxis_core::TurnSpeechPlan { steps }
        } else if any_greet && any_affect_q {
            let g = crate::speak_planner::build_greet_intent(lang, &last_tel.affect, trimmed, last_tel.epoch);
            let a = crate::speak_planner::build_share_affect_intent(
                lang,
                &last_tel.affect,
                neuroaxis_core::DiscourseLink::Continue,
                trimmed,
                last_tel.epoch,
            );
            neuroaxis_core::TurnSpeechPlan {
                steps: vec![
                    neuroaxis_core::ThoughtStepAction::Speak(g),
                    neuroaxis_core::ThoughtStepAction::Speak(a),
                    neuroaxis_core::ThoughtStepAction::Yield,
                ],
            }
        } else {
            self.build_thought_ir_trajectory(&last_tel, trimmed, listener_id)
                .plan
        };

        // 4. Record all spoken `(subj, rel, obj)` triples into DiscourseMemory so future
        //    "Tell me more" follow-ups strictly exclude already-spoken facts!
        let triples_to_record: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = plan
            .speak_intents()
            .flat_map(|it| it.nodes.iter())
            .filter_map(|n| match n {
                neuroaxis_core::ThoughtNode::Proposition {
                    predicate,
                    subject,
                    object,
                    ..
                } => {
                    let subj_id = match subject.as_ref() {
                        neuroaxis_core::ThoughtNode::NamedConcept { id, .. } if id.0 != 0 => *id,
                        _ => return None,
                    };
                    let obj_id = match object.as_ref() {
                        neuroaxis_core::ThoughtNode::NamedConcept { id, .. } if id.0 != 0 => *id,
                        _ => return None,
                    };
                    let rel = match predicate.0 {
                        0xFFFF_0001 => SemanticRelationKind::Hypernym,
                        0xFFFF_0002 => SemanticRelationKind::HasProperty,
                        0xFFFF_0003 => SemanticRelationKind::LocatedIn,
                        0xFFFF_0004 => SemanticRelationKind::UsedFor,
                        0xFFFF_0005 => SemanticRelationKind::PartOf,
                        0xFFFF_0006 => SemanticRelationKind::Causes,
                        0xFFFF_0007 => SemanticRelationKind::DependsOn,
                        0xFFFF_0008 => SemanticRelationKind::Holonym,
                        _ => return None,
                    };
                    Some((
                        self.memory.canonical_id(subj_id),
                        rel,
                        self.memory.canonical_id(obj_id),
                    ))
                }
                _ => None,
            })
            .collect();
        for (s, r, o) in triples_to_record {
            self.discourse_memory.record_spoken_triple(s, r, o);
        }

        last_tel.thought_ir = Some(plan.primary_thought_ir());
        last_tel.turn_speech_plan = Some(plan);
        Ok(last_tel)
    }

    /// Runs `1..=4` (typically `2..=4`) internal latent JEPA reasoning steps starting from `seed`
    /// over typed semantic relations without mutating live workspace state, halting early if
    /// consecutive latent predictions stabilize (`cos >= 0.96`).
    pub fn reason_multi_hop(&self, seed: ConceptId, max_hops: usize) -> LatentReasoningTrace {
        self.walk_relations(seed, max_hops, true, |_| true)
    }

    /// [`Self::reason_multi_hop`] restricted to hops for which `accept` keeps the chain so far,
    /// given in cause-to-effect order. `settle` stops once latent predictions stabilize, which
    /// suits answering but would cut a thought short of its conclusion.
    fn walk_relations(
        &self,
        seed: ConceptId,
        max_hops: usize,
        settle: bool,
        accept: impl Fn(&[RelationTriple]) -> bool,
    ) -> LatentReasoningTrace {
        let dim = self.config.dim;
        let canon_seed = self.memory.canonical_id(seed);
        if max_hops == 0 {
            return LatentReasoningTrace {
                seed: canon_seed,
                visited_concepts: vec![canon_seed],
                reasoning_chain: Vec::new(),
                hop_cosines: Vec::new(),
                halted_early: false,
            };
        }

        let budget = max_hops.clamp(1, 4);
        let seed_vec = self
            .memory
            .concept_embedding(canon_seed)
            .map(l2_normalize)
            .filter(|v| l2_norm(v) > 1e-6)
            .unwrap_or_else(|| {
                let ws = l2_normalize(&self.cached_workspace_summary);
                if ws.len() == dim && l2_norm(&ws) > 1e-6 {
                    ws
                } else {
                    vec![0.0f32; dim]
                }
            });

        let outgoing_from_seed = self.memory.typed_relations_for(canon_seed);
        let explanatory_kinds = [
            SemanticRelationKind::Causes,
            SemanticRelationKind::DependsOn,
            SemanticRelationKind::PartOf,
        ];
        let use_backward = outgoing_from_seed.is_empty()
            && !self
                .memory
                .incoming_typed_relations_for(canon_seed, &explanatory_kinds)
                .is_empty();

        let (reason_model, reason_device, mut cur_slots) = if let Some(ref hfp) = self.host_fast_path {
            (&hfp.model, &hfp.device, hfp.slots.clone())
        } else {
            (&self.model, &self.device, self.slots.clone())
        };
        let mut cur_cid = canon_seed;
        let mut cur_vec = seed_vec;
        let mut visited_concepts = vec![canon_seed];
        let mut reasoning_chain: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
        let mut hop_cosines: Vec<f32> = Vec::new();
        let mut halted_early = false;
        let mut prev_pred: Option<Vec<f32>> = None;

        for hop in 0..budget {
            let candidates: Vec<(SemanticRelationKind, ConceptId, f32)> = if use_backward {
                self.memory
                    .incoming_typed_relations_for(cur_cid, &explanatory_kinds)
                    .into_iter()
                    .map(|(src, rel, w)| (rel, src, w))
                    .filter(|(_, nid, _)| !visited_concepts.contains(nid))
                    .collect()
            } else {
                self.memory
                    .typed_relations_for(cur_cid)
                    .into_iter()
                    .filter(|(_, nid, _)| !visited_concepts.contains(nid))
                    .collect()
            };
            let candidates: Vec<(SemanticRelationKind, ConceptId, f32)> = candidates
                .into_iter()
                .filter(|&(rel, nid, _)| {
                    let mut chain = reasoning_chain.clone();
                    if use_backward {
                        chain.push((nid, rel, cur_cid));
                        chain.reverse();
                    } else {
                        chain.push((cur_cid, rel, nid));
                    }
                    accept(&chain)
                })
                .collect();

            let mut mem_parts: Vec<(&[f32], f32)> = Vec::new();
            for &(_, nid, w) in candidates.iter().take(4) {
                if let Some(emb) = self.memory.concept_embedding(nid) {
                    mem_parts.push((emb, w.max(0.1)));
                }
            }
            let mem_vec = if !mem_parts.is_empty() {
                blend_unit_vecs(&mem_parts, dim)
            } else if self.cached_workspace_summary.len() == dim {
                l2_normalize(&self.cached_workspace_summary)
            } else {
                vec![0.0f32; dim]
            };

            let sensory_t =
                Tensor::<2>::from_data(TensorData::new(cur_vec.clone(), [1, dim]), reason_device);
            let mem_t =
                Tensor::<2>::from_data(TensorData::new(mem_vec, [1, dim]), reason_device);
            let (next_slots, next_pred_t, next_ctx_t, _) =
                reason_model.forward_step_full_with_dispersion(cur_slots, sensory_t, mem_t, None);
            cur_slots = next_slots;

            let pair_vals = Tensor::cat(vec![next_pred_t.reshape([dim]), next_ctx_t.reshape([dim])], 0)
                .try_into_data()
                .ok()
                .and_then(|d| d.try_to_vec::<f32>().ok());
            let Some(vals) = pair_vals else {
                break;
            };
            let (Some(pred_slice), Some(ctx_slice)) = (vals.get(..dim), vals.get(dim..dim * 2)) else {
                break;
            };
            let pred_vec = l2_normalize(pred_slice);
            let ctx_vec = l2_normalize(ctx_slice);

            if let Some(ref prev) = prev_pred {
                let step_cos = cosine_similarity(prev, &pred_vec).clamp(-1.0, 1.0);
                hop_cosines.push(step_cos);
                if step_cos >= 0.96 && (settle && hop >= 2 || candidates.is_empty()) {
                    halted_early = true;
                    break;
                }
            }
            prev_pred = Some(pred_vec.clone());

            let best = candidates
                .iter()
                .filter_map(|&(rel, nid, w)| {
                    let emb = self.memory.concept_embedding(nid)?;
                    let score = 0.4 * w
                        + 0.4 * cosine_similarity(&pred_vec, emb)
                        + 0.2 * cosine_similarity(&ctx_vec, emb);
                    Some((score, rel, nid, emb))
                })
                .max_by(|a, b| a.0.total_cmp(&b.0));

            if let Some((_, rel, next_cid, next_emb)) = best {
                if use_backward {
                    reasoning_chain.push((next_cid, rel, cur_cid));
                } else {
                    reasoning_chain.push((cur_cid, rel, next_cid));
                }
                visited_concepts.push(next_cid);
                cur_cid = next_cid;
                cur_vec = blend_unit_vecs(&[(next_emb, 0.7), (&pred_vec, 0.3)], dim);
            } else if hop >= 1 {
                break;
            } else {
                cur_vec = blend_unit_vecs(&[(&cur_vec, 0.7), (&pred_vec, 0.3)], dim);
            }
        }

        if use_backward {
            reasoning_chain.reverse();
            visited_concepts.reverse();
        }

        LatentReasoningTrace {
            seed: canon_seed,
            visited_concepts,
            reasoning_chain,
            hop_cosines,
            halted_early,
        }
    }

    /// One idle pass of silent thinking (`M114`): settles `open_gaps`, then thinks about what was
    /// just answered and about recent lived episodes.
    pub fn think_silently(&mut self, open_gaps: &[ConceptId]) -> ThoughtLearningReport {
        let (still_open, closed_gaps): (Vec<ConceptId>, Vec<ConceptId>) =
            open_gaps.iter().copied().partition(|&g| self.is_open_gap(g));
        for gap in still_open {
            self.expect_question_about(gap);
        }
        let newest = self.memory.episodes().back().map(|ep| ep.origin_epoch);
        if closed_gaps.is_empty() && newest == self.last_thought_episode {
            return ThoughtLearningReport::default();
        }
        self.last_thought_episode = newest;
        let mut seeds: Vec<ConceptId> = Vec::new();
        let recent = self.memory.episodes().iter().rev().take(MAX_THOUGHT_SEEDS);
        let lived = recent.flat_map(|ep| ep.active_concepts.iter().map(|&(c, _)| c));
        for cid in closed_gaps.iter().copied().chain(lived) {
            let cid = self.memory.canonical_id(cid);
            if seeds.len() < MAX_THOUGHT_SEEDS && !seeds.contains(&cid) {
                seeds.push(cid);
            }
        }
        // Mark any RelationalAbstraction or ProceduralSkill fired during silent thinking so
        // Wake->Sleep coactivation names it organically (`M140-4`).
        let mut active_abs: Vec<ConceptId> = Vec::new();
        for &seed in &seeds {
            if self.memory.relational_abstraction_by_concept_id(seed).is_some()
                || self.memory.procedural_skills().skill_by_concept_id(seed).is_some()
            {
                active_abs.push(seed);
            }
            for d in crate::reasoning::AbstractReasoner::infer_relational_abstractions(
                &self.memory,
                seed,
            ) {
                active_abs.push(d.predicate_concept);
            }
        }
        for abs_cid in active_abs {
            self.mark_abstraction_active(abs_cid);
        }
        ThoughtLearningReport {
            closed_gaps,
            ..self.learn_from_thought(&seeds)
        }
    }

    /// Primes persisted open epistemic gaps immediately on startup so the very first mention
    /// after a restart can trigger a question without waiting for an idle sleep cycle (`M114`).
    /// Returns any gap IDs that are already answered or forgotten.
    pub fn prime_epistemic_gaps(&mut self, open_gaps: &[ConceptId]) -> Vec<ConceptId> {
        let mut closed = Vec::new();
        for &raw in open_gaps {
            let cid = self.memory.canonical_id(raw);
            if self.is_open_gap(cid) {
                self.expect_question_about(cid);
            } else {
                closed.push(raw);
            }
        }
        closed
    }

    /// Feeds recalled concept hits from a read-only `M113` mental sketch into `M114`
    /// source-monitored thought learning (`0` raw sensory episodes/concepts/synapses).
    pub fn learn_from_mental_sketch(
        &mut self,
        outcome: &crate::multimodal_monitor::MentalSketchOutcome,
    ) -> ThoughtLearningReport {
        match outcome {
            crate::multimodal_monitor::MentalSketchOutcome::Recalled { hits, .. } => {
                let seeds: Vec<ConceptId> = hits.iter().map(|(cid, _, _)| *cid).collect();
                self.learn_from_thought(&seeds)
            }
            _ => ThoughtLearningReport::default(),
        }
    }

    /// Thinks up to 3 latent hops from each seed (`M114`) and keeps the conclusions as
    /// [`RelationSource::ThoughtHypothesis`]. Deductively valid ones graduate at once; the rest
    /// wait for an oracle. Never writes episodes, concepts, embeddings or synapses.
    pub fn learn_from_thought(&mut self, seeds: &[ConceptId]) -> ThoughtLearningReport {
        let lang = self.preferred_lang.clone();
        let mut report = ThoughtLearningReport::default();
        let mut seen_seeds = Vec::with_capacity(seeds.len());
        for &raw_seed in seeds {
            let seed = self.memory.canonical_id(raw_seed);
            if seen_seeds.contains(&seed) {
                continue;
            }
            seen_seeds.push(seed);
            if self.is_open_gap(seed) {
                self.expect_question_about(seed);
                report.gaps.push((seed, self.memory.label_for(seed, &lang)));
                continue;
            }
            let chain = self
                .walk_relations(seed, 3, false, AbstractReasoner::can_conclude)
                .reasoning_chain;
            for (relation, hops, valid) in AbstractReasoner::conclusions_of_chain(&chain) {
                let premises = &chain[..hops];
                let (subject, target) = (premises[0].0, premises[hops - 1].2);
                let from_dictionary = premises.iter().filter(|&&p| self.is_dictionary(p)).count();
                // Dictionary places are typical, not actual: my keys are in a drawer, and drawers
                // are found in kitchens, but my keys need not be in one.
                let valid = valid
                    && (relation == SemanticRelationKind::Hypernym || from_dictionary == 0);
                // Zero hops: look only for a contradiction, not for supporting paths.
                let verdict = AbstractReasoner::test_hypothesis(
                    &self.memory,
                    subject,
                    relation,
                    target,
                    0,
                    &lang,
                );
                // Dictionary-only premises restate the ontology, which hypernym walks already cover.
                if from_dictionary == hops
                    || matches!(verdict, HypothesisVerdict::Refuted { .. })
                    || !self.memory.stage_thought_hypothesis(
                        subject, relation, target, premises, self.epoch,
                    )
                {
                    continue;
                }
                report.staged += 1;
                if valid
                    && self.memory.confirm_thought_hypothesis(
                        subject,
                        relation,
                        target,
                        ThoughtOracle::Deduction,
                        self.epoch,
                    )
                {
                    report.graduated += 1;
                }
            }
        }
        report
    }

    /// Settles a staged thought with a sandboxed test run (`M70`, `M114`): `Some(true)` graduates
    /// it, `Some(false)` refutes it, and code that did not compile proves nothing.
    pub fn verify_thought_with_code(
        &mut self,
        (subject, relation, target): RelationTriple,
        result: &crate::code_sandbox::SandboxedVerifyResult,
    ) -> Option<bool> {
        if !result.compiled {
            return None;
        }
        let epoch = self.epoch;
        if result.tests_passed {
            let oracle = ThoughtOracle::External;
            self.memory
                .confirm_thought_hypothesis(subject, relation, target, oracle, epoch)
                .then_some(true)
        } else {
            self.memory
                .contradict_relation(subject, Some(relation), target, epoch)
                .then_some(false)
        }
    }

    fn is_open_gap(&self, cid: ConceptId) -> bool {
        is_ungrounded(&self.memory, cid) && self.memory.relations_for(cid).is_empty()
    }

    fn is_dictionary(&self, (s, relation, t): RelationTriple) -> bool {
        self.memory.all_relations_for(s).iter().any(|r| {
            r.source == RelationSource::Dictionary
                && r.relation == relation
                && self.memory.canonical_id(r.target) == t
        })
    }

    /// Makes the next mention of an ungrounded concept count as a repeat, so it triggers a question.
    fn expect_question_about(&mut self, cid: ConceptId) {
        let cid = self.memory.canonical_id(cid);
        let seen = self.uncertain_encounters.entry(cid).or_insert(0);
        *seen = (*seen).max(1);
    }

    /// Returns how many buffered utterances/clauses await automatic sleep immersion for `lang` (`M65b`).
    pub fn online_immersion_buffered_clauses(&self, lang: &LanguageTag) -> usize {
        self.online_immersion_buffer.get(lang).map_or(0, Vec::len)
    }

    fn is_sparse_language_for_immersion(&self, lang: &LanguageTag) -> bool {
        self.grammar_rules
            .rules_for_lang(lang)
            .iter()
            .filter(|r| !r.retracted)
            .count()
            < 6
    }

    /// Consolidates buffered sparse/unseen-language utterances automatically during sleep (`M65b`),
    /// returning the number of languages immersed.
    pub fn consolidate_online_language_immersion(&mut self, min_clauses: usize) -> usize {
        let thresh = min_clauses.max(1);
        let mut ready_langs: Vec<LanguageTag> = self
            .online_immersion_buffer
            .iter()
            .filter(|(_, clauses)| clauses.len() >= thresh)
            .map(|(lang, _)| lang.clone())
            .collect();
        if ready_langs.is_empty() {
            return 0;
        }
        ready_langs.sort_by(|a, b| a.as_str().cmp(b.as_str()));

        let candidates: Vec<ConceptId> = self
            .memory
            .concept_order()
            .iter()
            .copied()
            .filter(|&cid| {
                self.memory
                    .concept(cid)
                    .is_some_and(|n| !n.provisional && !n.nameless)
            })
            .take(4000)
            .collect();
        if candidates.is_empty() {
            return 0;
        }

        let mut consolidated = 0usize;
        for lang in ready_langs {
            let Some(clauses) = self.online_immersion_buffer.remove(&lang) else {
                continue;
            };
            if clauses.is_empty() {
                continue;
            }
            let cfg = L3ImmersionConfig::for_lang(lang.clone());
            match self.immerse_l3_corpus(&lang, &clauses, &candidates, &[], &cfg) {
                Ok(_) => consolidated += 1,
                Err(_) => {
                    self.online_immersion_buffer.insert(lang, clauses);
                }
            }
        }
        consolidated
    }

    /// Runs completely unsupervised Milestone 65 (`R-142`–`R-149`) L3 immersion for target language `lang`
    /// over held-out-free `train_sentences`, perceptual/cognate pivots, VecMap CSLS, Morfessor MDL
    /// morphology, and Riedel-gated grammar induction, syncing memory edits back to VRAM.
    /// Zero L3 words or rules are hardcoded.
    pub fn immerse_l3_corpus(
        &mut self,
        lang: &LanguageTag,
        train_sentences: &[String],
        candidate_concepts: &[ConceptId],
        situated_pivots: &[(String, ConceptId)],
        cfg: &L3ImmersionConfig,
    ) -> Result<L3ImmersionReport, WorkspaceError> {
        let mut pivots_bound = 0usize;
        for (surf, raw_cid) in situated_pivots {
            let cid = self.memory.canonical_id(*raw_cid);
            let _ = self
                .language_learner
                .observe_perceptual_pivot(&mut self.memory, lang, surf, cid, 1.0);
            let r = self
                .language_learner
                .observe_perceptual_pivot(&mut self.memory, lang, surf, cid, 1.0);
            if r.bound {
                pivots_bound += 1;
            }
        }

        // Artetxe et al. (`R-142`) identical-orthography bootstrap if fewer than 4 anchors exist
        // for `lang`: match pure-alphabetic >= 4-char tokens appearing >= 3 times in `train_sentences`
        // that uniquely name a single grounded candidate concept across ANY grounded language in memory.
        if self.language_learner.bound_pivot_count(lang) < 4 && !train_sentences.is_empty() {
            let mut tok_freq: HashMap<String, usize> = HashMap::new();
            for s in train_sentences {
                for tok in tokenize_words(s) {
                    if tok.chars().count() >= 4 && tok.chars().all(|c| c.is_alphabetic()) {
                        *tok_freq.entry(tok).or_insert(0) += 1;
                    }
                }
            }
            let grounded_langs = self.memory.grounded_languages();
            let mut label_to_cid: HashMap<String, Option<ConceptId>> = HashMap::new();
            for &raw_cid in candidate_concepts {
                let cid = self.memory.canonical_id(raw_cid);
                for g_lang in &grounded_langs {
                    if g_lang == lang {
                        continue;
                    }
                    let lbl_opt = self
                        .memory
                        .canonical_label(cid, g_lang)
                        .map(str::to_string)
                        .or_else(|| {
                            self.memory
                                .lexemes_for_concept(cid, g_lang)
                                .first()
                                .map(|(s, _)| s.clone())
                        });
                    if let Some(lbl) = lbl_opt {
                        let clean = lbl.trim().to_lowercase();
                        if clean.chars().count() >= 4 && clean.chars().all(|c| c.is_alphabetic()) {
                            label_to_cid
                                .entry(clean)
                                .and_modify(|slot| {
                                    if slot.is_some_and(|prev| prev != cid) {
                                        *slot = None;
                                    }
                                })
                                .or_insert(Some(cid));
                        }
                    }
                }
            }
            let mut cognates: Vec<(String, ConceptId, usize)> = label_to_cid
                .into_iter()
                .filter_map(|(tok, cid_opt)| {
                    let cid = cid_opt?;
                    let freq = tok_freq.get(&tok).copied().unwrap_or(0);
                    (freq >= 3).then_some((tok, cid, freq))
                })
                .collect();
            cognates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            for (tok, cid, _) in cognates.into_iter().take(64) {
                let has_grounded = self.memory.resolve_lexeme(lang, &tok).iter().any(|&(c, _)| {
                    self.memory
                        .concept(self.memory.canonical_id(c))
                        .is_some_and(|n| !n.provisional && !n.nameless)
                });
                if !has_grounded {
                    let _ = self.language_learner.observe_perceptual_pivot(
                        &mut self.memory,
                        lang,
                        &tok,
                        cid,
                        0.9,
                    );
                    let r = self.language_learner.observe_perceptual_pivot(
                        &mut self.memory,
                        lang,
                        &tok,
                        cid,
                        0.9,
                    );
                    if r.bound {
                        pivots_bound += 1;
                    }
                }
            }
        }

        let vecmap_cap = train_sentences.len().min(2000);
        let vecmap = self.language_learner.learn_from_monolingual_corpus_vecmap(
            &mut self.memory,
            lang,
            &train_sentences[..vecmap_cap],
            candidate_concepts,
            cfg.vecmap_rounds,
            cfg.vecmap_min_csls,
            cfg.vecmap_min_margin,
        )?;
        let grammar = UnsupervisedL3Immersion::induce_grammar_from_corpus(
            &self.memory,
            &mut self.language_learner,
            &mut self.grammar_rules,
            lang,
            train_sentences,
            &[],
            &[],
            &[],
            cfg,
            self.epoch,
        );
        let learned_suffixes: Vec<String> = self
            .grammar_rules
            .morphology_suffixes_for(lang)
            .into_iter()
            .map(str::to_string)
            .collect();
        if !learned_suffixes.is_empty() {
            self.memory
                .register_morphology_suffixes(lang.clone(), &learned_suffixes);
        }
        self.vram_index.sync_modified_rows(&mut self.memory);

        Ok(L3ImmersionReport {
            lang: lang.as_str().to_string(),
            perceptual_pivots_bound: pivots_bound,
            vecmap,
            grammar,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_pipeline::InputPipeline;
    use neuroaxis_core::{SemanticCategory, cosine_similarity, deterministic_unit_vec};
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn idle_stream_stability_1000_epochs() {
        let device = Device::flex();
        device.seed(11);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let first = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("initial utterance succeeds");
        assert!(first.workspace_energy.is_finite());

        let mut last_energy = first.workspace_energy;
        for _ in 0..1000 {
            let t = engine
                .step(SensoryInput::Idle)
                .expect("idle tick succeeds");
            assert!(
                t.workspace_energy.is_finite() && t.workspace_energy < 100.0,
                "workspace energy diverged at epoch {}: {}",
                t.epoch,
                t.workspace_energy
            );
            last_energy = t.workspace_energy;
        }
        assert!(last_energy.is_finite() && last_energy > 0.0);
    }

    #[test]
    fn zero_shot_location_induction_from_syntax() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let telemetry = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "she walked toward valdris".to_string(),
            })
            .expect("utterance succeeds");

        let induced = telemetry.actions.iter().find_map(|a| match a {
            CognitiveAction::InduceConcept {
                surface,
                category,
                assigned_id,
                ..
            } if surface == "valdris" => Some((*category, *assigned_id)),
            _ => None,
        });

        assert_eq!(
            induced.map(|(cat, _)| cat),
            Some(SemanticCategory::Location),
            "expected 'valdris' to be induced as Location, actions={:?}",
            telemetry.actions
        );

        let cid = induced.unwrap().1;
        let emb = engine.memory().concept_embedding(cid).unwrap();
        let sim_loc = cosine_similarity(emb, engine.memory().location_prototype());
        assert!(
            sim_loc > 0.5,
            "induced embedding should align with Location prototype, sim={sim_loc}"
        );
    }

    #[test]
    fn cross_lingual_portuguese_binding() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let beach_id = engine.memory().lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_visual = engine.memory().visual_prototype(beach_id).unwrap().to_vec();

        // Feed multimodal episode pairing visual beach prototype with Portuguese word "praia".
        let ep1 = engine
            .step(SensoryInput::MultimodalEpisode {
                lang: pt.clone(),
                text: "praia".to_string(),
                visual_embedding: beach_visual,
            })
            .expect("multimodal grounding succeeds");

        assert!(
            ep1.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::BindLexeme { surface, concept, .. }
                    if surface == "praia" && *concept == beach_id
            )),
            "expected 'praia' to bind to beach ConceptId {}, actions={:?}",
            beach_id,
            ep1.actions
        );

        // Clear working memory with idle ticks, then query with Portuguese text ONLY.
        for _ in 0..25 {
            engine.step(SensoryInput::Idle).expect("idle tick");
        }

        let ep_pt = engine
            .step(SensoryInput::Utterance {
                lang: pt,
                text: "praia".to_string(),
            })
            .expect("Portuguese utterance succeeds");

        assert!(
            ep_pt.active_concepts.iter().any(|(cid, _, _)| *cid == beach_id),
            "expected 'praia' alone to activate grounded beach concept {}, got {:?}",
            beach_id,
            ep_pt.active_concepts
        );
        let recalled_ids: Vec<ConceptId> = ep_pt
            .recalled_associations
            .iter()
            .map(|(cid, _, _)| *cid)
            .collect();
        let ocean_id = engine.memory().lookup_lexeme(&en, "ocean").unwrap()[0].0;
        assert!(
            recalled_ids.contains(&ocean_id),
            "expected 'praia' to recall grounded 'ocean' cluster concept {}, got {:?}",
            ocean_id,
            ep_pt.recalled_associations
        );
    }

    #[test]
    fn vram_memory_index_matches_cpu_recall_and_syncs_induced_concepts() {
        let device = Device::flex();
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_emb = mem.concept_embedding(beach_id).unwrap().to_vec();

        mem.store_episodic_trace(beach_emb.clone(), vec![(beach_id, 1.0)], 0.5, 1);

        let mut vram = VramMemoryIndex::new_from_memory(&mem, 32, device);
        assert_eq!(vram.synced_concepts(), mem.concept_count());
        assert_eq!(vram.episode_count(), 1);

        let gpu_hits = vram.search_semantic_topk(&beach_emb, 5, 0.15).unwrap();
        assert_eq!(gpu_hits.first().map(|&(id, _)| id), Some(beach_id));

        let cpu_hopfield = mem.hopfield_retrieve(&beach_emb, 4.0);
        let gpu_hopfield = vram.hopfield_retrieve(&beach_emb, 4.0).unwrap();
        assert!(neuroaxis_core::l2_distance(&cpu_hopfield, &gpu_hopfield) < 1e-4);

        // Induce a brand-new concept and verify incremental sync without reallocating.
        let induced_id = mem
            .induce_concept(
                "valdris",
                en,
                neuroaxis_core::PartOfSpeech::ProperNoun,
                SemanticCategory::Location,
                &beach_emb,
                &[(beach_id, 0.8)],
                2,
            )
            .unwrap();
        vram.sync_new_concepts(&mem);
        assert_eq!(vram.synced_concepts(), mem.concept_count());

        let induced_emb = mem.concept_embedding(induced_id).unwrap();
        let induced_hits = vram.search_semantic_topk(induced_emb, 3, 0.15).unwrap();
        assert_eq!(induced_hits.first().map(|&(id, _)| id), Some(induced_id));
    }

    #[test]
    fn sleep_consolidation_fires_during_idle_streak_and_stays_bounded() {
        let device = Device::flex();
        device.seed(21);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 5,
            sleep_interval_ticks: 10,
            ..SleepConfig::default()
        };
        let mut engine = CognitiveEngine::new(model, mem, config, device).with_sleep_config(sleep_cfg);
        let en = LanguageTag::en();

        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walked to the beach".to_string(),
            })
            .unwrap();
        engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "she saw ocean and wave".to_string(),
            })
            .unwrap();

        let mut slept = false;
        for _ in 0..6 {
            let t = engine.step(SensoryInput::Idle).unwrap();
            assert!(t.workspace_energy.is_finite() && t.workspace_energy < 100.0);
            if t.actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { replayed_episodes, .. } if *replayed_episodes > 0))
            {
                slept = true;
            }
        }
        assert!(slept, "expected ConsolidateSleep action during Idle streak");
        assert!(engine.sleep_cycles() >= 1);
        assert!(engine.memory().mean_synapse_degree() <= 48.0);
    }

    #[test]
    fn zero_shot_multi_category_induction_exceeds_85_percent_on_unseen_frames() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let base_mem = seed_english_lexicon(config.dim);
        let base_model = WorkspaceModel::new(&config, &device);
        let cases = crate::specialists::zero_shot_unseen_test_frames();
        assert_eq!(cases.len(), 40);

        let report = crate::specialists::evaluate_zero_shot_generalization(&base_mem, &cases)
            .expect("zero-shot benchmark succeeds");
        assert!(
            report.overall_accuracy >= 0.85,
            "expected overall unseen-frame accuracy >= 0.85, got {:.3}, misses={:?}",
            report.overall_accuracy,
            report.misses
        );
        for (cat, ok, total) in report.per_category {
            let acc = ok as f32 / (total.max(1) as f32);
            assert!(
                acc >= 0.80,
                "expected {:?} accuracy >= 0.80, got {ok}/{total} ({acc:.3}), misses={:?}",
                cat,
                report.misses
            );
        }
        assert!(
            report.mean_prototype_cosine > 0.45,
            "expected mean prototype alignment > 0.45, got {:.3}",
            report.mean_prototype_cosine
        );

        // Also validate representative unseen frames end-to-end through live CognitiveEngine.
        let mut engine = CognitiveEngine::new(base_model, base_mem, config, device);
        let en = LanguageTag::en();
        for (frame, surface, expected) in [
            ("she arrived at the kaldor", "kaldor", SemanticCategory::Location),
            ("he saw his draxel inside the castle", "draxel", SemanticCategory::PhysicalObject),
            ("the traveler quickly skarned toward the river", "skarned", SemanticCategory::Action),
            ("she walked into the brumish forest", "brumish", SemanticCategory::Property),
        ] {
            let t = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: frame.to_string(),
                })
                .expect("live engine utterance succeeds");
            let induced = t.actions.iter().find_map(|a| match a {
                CognitiveAction::InduceConcept {
                    surface: s,
                    category,
                    ..
                } if s == surface => Some(*category),
                _ => None,
            });
            assert_eq!(
                induced,
                Some(expected),
                "expected '{surface}' in '{frame}' to induce {expected:?}, got {:?}",
                t.actions
            );
        }
    }

    #[test]
    fn multimodal_visual_context_disambiguates_zero_shot_induction() {
        let device = Device::flex();
        device.seed(31);
        let config = WorkspaceConfig::default();
        let en = LanguageTag::en();

        // Ambiguous frame ("she rested on the <nonce>") with Location visual (castle) -> Location.
        let mem_loc = seed_english_lexicon(config.dim);
        let castle_id = mem_loc.lookup_lexeme(&en, "castle").unwrap()[0].0;
        let castle_vis = mem_loc.visual_prototype(castle_id).unwrap().to_vec();
        let model_loc = WorkspaceModel::new(&config, &device);
        let mut engine_loc = CognitiveEngine::new(model_loc, mem_loc, config.clone(), device.clone());
        let tel_loc = engine_loc
            .step(SensoryInput::MultimodalEpisode {
                lang: en.clone(),
                text: "she rested on the glimval".to_string(),
                visual_embedding: castle_vis,
            })
            .expect("multimodal location disambiguation succeeds");
        let cat_loc = tel_loc.actions.iter().find_map(|a| match a {
            CognitiveAction::InduceConcept {
                surface, category, ..
            } if surface == "glimval" => Some(*category),
            _ => None,
        });
        assert_eq!(
            cat_loc,
            Some(SemanticCategory::Location),
            "expected castle visual context to steer 'glimval' to Location, actions={:?}",
            tel_loc.actions
        );

        // Same ambiguous frame with PhysicalObject visual (cup) -> PhysicalObject.
        let mem_obj = seed_english_lexicon(config.dim);
        let cup_id = mem_obj.lookup_lexeme(&en, "cup").unwrap()[0].0;
        let cup_vis = mem_obj.visual_prototype(cup_id).unwrap().to_vec();
        let model_obj = WorkspaceModel::new(&config, &device);
        let mut engine_obj = CognitiveEngine::new(model_obj, mem_obj, config, device);
        let tel_obj = engine_obj
            .step(SensoryInput::MultimodalEpisode {
                lang: en,
                text: "she rested on the zargcup".to_string(),
                visual_embedding: cup_vis,
            })
            .expect("multimodal object disambiguation succeeds");
        let cat_obj = tel_obj.actions.iter().find_map(|a| match a {
            CognitiveAction::InduceConcept {
                surface, category, ..
            } if surface == "zargcup" => Some(*category),
            _ => None,
        });
        assert_eq!(
            cat_obj,
            Some(SemanticCategory::PhysicalObject),
            "expected cup visual context to steer 'zargcup' to PhysicalObject, actions={:?}",
            tel_obj.actions
        );
    }

    #[test]
    fn cognitive_engine_emits_sparse_rim_telemetry_across_modalities() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();
        let beach_id = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        let beach_vis = mem.visual_prototype(beach_id).unwrap().to_vec();

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        let t_text = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "the traveler walked toward valdris".to_string(),
            })
            .expect("text step succeeds");
        assert_eq!(t_text.active_specialists.len(), 2);
        assert!(
            t_text
                .active_specialists
                .iter()
                .any(|(k, _)| *k == SpecialistKind::SyntacticRelational),
            "expected SyntacticRelational among active specialists, got {:?}",
            t_text.active_specialists
        );

        let t_vis = engine
            .step(SensoryInput::VisualPrototype {
                embedding: beach_vis,
                label_hint: None,
            })
            .expect("visual step succeeds");
        assert_eq!(t_vis.active_specialists.len(), 2);
        assert!(
            t_vis
                .active_specialists
                .iter()
                .any(|(k, _)| *k == SpecialistKind::SpatialVisual),
            "expected SpatialVisual among active specialists, got {:?}",
            t_vis.active_specialists
        );

        let t_idle = engine.step(SensoryInput::Idle).expect("idle step succeeds");
        assert_eq!(t_idle.active_specialists.len(), 2);
        assert!(
            t_idle
                .active_specialists
                .iter()
                .any(|(k, _)| *k == SpecialistKind::CausalTemporal),
            "expected CausalTemporal among active specialists on Idle, got {:?}",
            t_idle.active_specialists
        );
    }

    #[test]
    fn provisional_induction_on_pre_det_relational_slot() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();

        let tel = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walks glorb the sun".to_string(),
            })
            .expect("utterance succeeds");

        let glorb_id = engine
            .memory()
            .resolve_lexeme(&en, "glorb")
            .first()
            .map(|&(id, _)| id)
            .expect("expected 'glorb' to be induced as provisional concept");
        let glorb_node = engine.memory().concept(glorb_id).unwrap();
        assert!(
            glorb_node.provisional,
            "expected 'glorb' in [MotionVerb]+<UNK>+[Determiner] to remain provisional"
        );
        assert_eq!(glorb_node.category, SemanticCategory::Unknown);
        assert_ne!(glorb_node.category, SemanticCategory::Location);

        let walk_id = engine
            .memory()
            .resolve_lexeme_with_hint(&en, "walks", Some(neuroaxis_core::PartOfSpeech::MotionVerb))[0]
            .0;
        let sun_id = engine
            .memory()
            .resolve_lexeme_with_hint(&en, "sun", Some(neuroaxis_core::PartOfSpeech::Noun))[0]
            .0;
        assert!(
            engine.memory().synapse_weight(glorb_id, walk_id) > 0.1
                && engine.memory().synapse_weight(glorb_id, sun_id) > 0.1,
            "provisional concept must link to sentence neighbors instead of hanging; actions={:?}",
            tel.actions
        );
        assert!(
            !engine
                .memory()
                .saved_frames_for_concepts(&[glorb_id])
                .is_empty(),
            "expected syntactic frame context to be captured for 'glorb'"
        );
    }

    #[test]
    fn definitional_learning_links_and_pulls_embedding() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let dir_id = mem
            .induce_anchor_noun("direction", en.clone(), &vec![0.0; config.dim], 0)
            .unwrap();
        let towards_id = mem.resolve_lexeme(&en, "towards")[0].0;
        let before_cos = cosine_similarity(
            mem.concept_embedding(towards_id).unwrap(),
            mem.concept_embedding(dir_id).unwrap(),
        );

        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let tel = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "towards is a direction".to_string(),
            })
            .expect("definitional utterance succeeds");

        assert!(
            tel.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::LearnRelation {
                    subject,
                    target,
                    relation: neuroaxis_core::SemanticRelationKind::Hypernym,
                    ..
                } if *subject == towards_id && *target == dir_id
            )),
            "expected LearnRelation(towards -> direction), actions={:?}",
            tel.actions
        );
        assert!(engine.memory().synapse_weight(towards_id, dir_id) >= 0.70);

        let after_cos = cosine_similarity(
            engine.memory().concept_embedding(towards_id).unwrap(),
            engine.memory().concept_embedding(dir_id).unwrap(),
        );
        assert!(
            after_cos > before_cos + 0.10,
            "expected towards embedding to move toward direction ({before_cos:.3} -> {after_cos:.3})"
        );

        // Ensure VRAM index row was updated in place via sync_modified_rows.
        let vram_hits = engine
            .vram_index()
            .search_semantic_topk(engine.memory().concept_embedding(dir_id).unwrap(), 5, 0.1)
            .unwrap();
        assert!(
            vram_hits.iter().any(|&(cid, _)| cid == towards_id),
            "expected updated 'towards' vector to surface near 'direction' in VRAM, got {:?}",
            vram_hits
        );

        // Guard: Pronoun subject `"it is a quendel"` must still induce PhysicalObject, never Hypernym.
        let t_quendel = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "it is a quendel".to_string(),
            })
            .expect("quendel step succeeds");
        assert!(
            !t_quendel
                .actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::LearnRelation { .. })),
            "pronoun frame 'it is a quendel' must NOT trigger LearnRelation"
        );
        assert!(
            t_quendel.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::InduceConcept {
                    surface,
                    category: SemanticCategory::PhysicalObject,
                    ..
                } if surface == "quendel"
            )),
            "expected 'it is a quendel' to remain PhysicalObject, actions={:?}",
            t_quendel.actions
        );
    }

    #[test]
    fn sleep_materializes_emergent_category_and_generalizes_zero_shot() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        // Train the frame learner on representative EN corpus across all 4 core categories.
        let mut learner = crate::frame_learner::SyntacticFrameLearner::new();
        let baseline_sents: Vec<String> = [
            "the traveler walked toward beach",
            "she arrived at the kitchen",
            "they entered forest quickly",
            "he traveled into a city",
            "the person ran across plain",
            "she went from the city to hospital",
            "the sun was over the sea",
            "a warm river ran through forest",
            "he entered the castle near the sea",
            "they walked beyond that mountain",
            "she opened the fridge",
            "the traveler saw a warm cup",
            "he opened the house with a lamp",
            "they traveled without her cup",
            "she entered the forest using this cup",
            "it is a table",
            "the person saw my lamp on the table",
            "that cup was near the bridge",
            "he saw his fridge inside the house",
            "she opened a cup by the river",
            "she can walk across the plain",
            "the traveler quickly walked toward the river",
            "the person was opening the cup",
            "they would enter into the kitchen",
            "he could quietly travel inside the house",
            "the traveler opened the fridge carefully",
            "she was suddenly running near the beach",
            "he walked and traveled to the mountain",
            "a traveler might see this lamp",
            "they should open the bridge",
            "the ocean was warm",
            "she walked into the warm forest",
            "he saw a warm wave",
            "the water is very warm",
            "this mountain was extremely warm",
            "they entered a warm and ancient house",
            "the city is warm and ancient",
            "she traveled across the warm plain",
            "a remarkably warm cup was on the table",
            "the sea was quite warm",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        learner.train_from_corpus(&en, &mem, &baseline_sents, 16);

        let baseline_cases = crate::specialists::zero_shot_unseen_test_frames();
        let before_report = crate::specialists::evaluate_zero_shot_with_learner(
            &mem,
            &en,
            &learner,
            &baseline_cases,
        )
        .expect("baseline pre-sleep eval succeeds");

        let mut engine = CognitiveEngine::new(model, mem, config, device).with_frame_learner(learner);

        for utt in [
            "she walks towards the sun",
            "towards is a direction",
            "she walks northward the sun",
            "northward is a direction",
            "she walks ahead the sun",
            "ahead is a direction",
        ] {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: utt.to_string(),
                })
                .expect("teaching step succeeds");
        }

        let northward_id = engine.memory().resolve_lexeme(&en, "northward")[0].0;
        let ahead_id = engine.memory().resolve_lexeme(&en, "ahead")[0].0;
        let towards_id = engine.memory().resolve_lexeme(&en, "towards")[0].0;

        // Run sleep (12x Idle).
        let mut mat_cat_id = None;
        for _ in 0..12 {
            let t = engine.step(SensoryInput::Idle).expect("idle sleep succeeds");
            for act in &t.actions {
                if let CognitiveAction::MaterializeCategory {
                    category_id,
                    name,
                    member_count,
                    ..
                } = act
                {
                    assert_eq!(name, "direction");
                    assert!(*member_count >= 3);
                    mat_cat_id = Some(*category_id);
                }
            }
        }
        let cat_id = mat_cat_id.expect("expected sleep to materialize Emergent(direction)");
        assert_eq!(
            engine.frame_learner().num_classes(),
            crate::frame_learner::BASE_TARGET_COUNT + 1
        );

        for cid in [towards_id, northward_id, ahead_id] {
            let node = engine.memory().concept(cid).unwrap();
            assert_eq!(node.emergent_category, Some(cat_id));
            assert!(!node.provisional);
        }

        // Zero-shot unseen generalization onto brand-new word `"zentrix"`.
        let t_zentrix = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walks zentrix the sun".to_string(),
            })
            .expect("zero-shot emergent utterance succeeds");
        let zentrix_id = engine
            .memory()
            .resolve_lexeme(&en, "zentrix")
            .first()
            .map(|&(id, _)| id)
            .expect("zentrix induced");
        let zentrix_node = engine.memory().concept(zentrix_id).unwrap();
        assert_eq!(
            zentrix_node.emergent_category,
            Some(cat_id),
            "expected unseen 'zentrix' to be predicted zero-shot as Emergent(direction), actions={:?}",
            t_zentrix.actions
        );
        assert!(!zentrix_node.provisional);

        // Existing baseline 4-category frames remain intact (no forgetting).
        let after_report = crate::specialists::evaluate_zero_shot_with_learner(
            engine.memory(),
            &en,
            engine.frame_learner(),
            &baseline_cases,
        )
        .expect("baseline post-sleep eval succeeds");
        assert!(
            after_report.overall_accuracy >= 0.85
                && after_report.overall_accuracy >= before_report.overall_accuracy - 0.025,
            "emergent learning degraded 4-class zero-shot accuracy ({:.1}% -> {:.1}%): misses={:?}",
            before_report.overall_accuracy * 100.0,
            after_report.overall_accuracy * 100.0,
            after_report.misses
        );

        // Save & reload live session preserving emergent categories, relations, frames, and 5-class learner.
        let sess_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m7_sess_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&sess_dir);
        crate::session::save_live_session(&engine, &sess_dir).expect("save session succeeds");
        let (reloaded_mem, reloaded_fl) = crate::session::load_live_session(&sess_dir)
            .expect("load session succeeds")
            .expect("session files exist");
        let _ = std::fs::remove_dir_all(&sess_dir);

        assert_eq!(reloaded_mem.emergent_categories().len(), 1);
        assert_eq!(reloaded_mem.emergent_categories()[0].name, "direction");
        assert!(!reloaded_mem.relations().is_empty());
        assert_eq!(
            reloaded_fl.num_classes(),
            crate::frame_learner::BASE_TARGET_COUNT + 1
        );
    }

    #[test]
    fn sleep_neurogenesis_spawns_specialist_capturing_novel_domain_without_degrading_baseline() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        // Build orthogonal baseline-trained RimSpecialistBank for clean pre-sleep routing.
        let rim_cfg = RimConfig::for_dim(config.dim);
        let rim_eps = crate::rim::build_rim_training_episodes(&mem, None, 16, 10, 77);
        let (trained_rim, _) = crate::rim::train_rim_specialists(
            crate::rim::RimSpecialistBank::new(&rim_cfg, &device),
            &rim_eps,
            &rim_eps[..8],
            &crate::rim::RimTrainConfig {
                epochs: 4,
                batch_size: 8,
                ..Default::default()
            },
            &device,
            |_| {},
        )
        .expect("rim warmup succeeds");

        let model = WorkspaceModel::new(&config, &device);
        let mut engine = CognitiveEngine::new(model, mem, config.clone(), device)
            .with_rim_bank(trained_rim);

        let base_t = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("baseline step succeeds");
        assert!(
            base_t
                .active_specialists
                .iter()
                .any(|(k, _)| *k == SpecialistKind::SyntacticRelational)
        );

        let domain_anchor = neuroaxis_core::deterministic_unit_vec(
            neuroaxis_core::stable_hash(b"m8_novel_radar_domain"),
            config.dim,
        );
        let make_vec = |seed: usize| -> Vec<f32> {
            let jitter = neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(format!("m8_jitter_{seed}").as_bytes()),
                config.dim,
            );
            blend_unit_vecs(&[(&domain_anchor, 0.90), (&jitter, 0.25)], config.dim)
        };

        for i in 0..6 {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: if i % 2 == 0 {
                        "the traveler walked to the beach".to_string()
                    } else {
                        "she saw ocean and wave".to_string()
                    },
                })
                .expect("familiar context step succeeds");
            engine
                .step(SensoryInput::VisualPrototype {
                    embedding: make_vec(i),
                    label_hint: Some((en.clone(), "radar_echo".to_string())),
                })
                .expect("novel stimulus step succeeds");
        }
        assert!(engine.rim_pool().novelty_buffer_len() >= 5);

        let mut spawned_id = None;
        for _ in 0..12 {
            let t = engine.step(SensoryInput::Idle).expect("sleep tick succeeds");
            for act in &t.actions {
                if let CognitiveAction::SpawnSpecialist {
                    specialist_id,
                    name,
                    cluster_size,
                    ..
                } = act
                {
                    assert_eq!(name, "radar_echo");
                    assert!(*cluster_size >= 5);
                    spawned_id = Some(*specialist_id);
                }
            }
        }
        let spec_id = spawned_id.expect("expected sleep to spawn dynamic specialist");
        assert_eq!(engine.dynamic_specialist_count(), 1);

        // Held-out probe from novel cluster must trigger spawned dynamic specialist in Top-2.
        let probe_t = engine
            .step(SensoryInput::VisualPrototype {
                embedding: make_vec(201),
                label_hint: None,
            })
            .expect("held-out novel probe succeeds");
        assert!(
            probe_t
                .active_dynamic_specialists
                .iter()
                .any(|(sid, _, _)| *sid == spec_id),
            "expected spawned specialist {spec_id} in Top-2 on held-out probe, got {:?}",
            probe_t.active_dynamic_specialists
        );

        // Familiar baseline utterance must keep SyntacticRelational without hijacking by spawned cell.
        let base_after = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("baseline post-neurogenesis succeeds");
        assert!(
            base_after
                .active_specialists
                .iter()
                .any(|(k, _)| *k == SpecialistKind::SyntacticRelational)
                && base_after.active_dynamic_specialists.is_empty(),
            "expected baseline domain to avoid dynamic specialist hijack, got dyn={:?}, base={:?}",
            base_after.active_dynamic_specialists,
            base_after.active_specialists
        );
    }

    #[test]
    fn sleep_homeostasis_prunes_underutilized_and_merges_redundant_specialists() {
        let device = Device::flex();
        device.seed(73);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let model = WorkspaceModel::new(&config, &device);
        let neuro_cfg = NeurogenesisConfig {
            grace_sleep_cycles: 2,
            prune_after_idle_sleeps: 3,
            ..NeurogenesisConfig::default()
        };
        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 4,
            ..SleepConfig::default()
        };
        let mut engine = CognitiveEngine::new(model, mem, config.clone(), device.clone())
            .with_neurogenesis_config(neuro_cfg)
            .with_sleep_config(sleep_cfg);

        let d_k = engine.rim_pool().base().router_key_dim();
        let cent_a = neuroaxis_core::deterministic_unit_vec(
            neuroaxis_core::stable_hash(b"dup_domain"),
            config.dim,
        );
        let key_a = neuroaxis_core::deterministic_unit_vec(
            neuroaxis_core::stable_hash(b"dup_key"),
            d_k,
        );
        let cent_b = blend_unit_vecs(
            &[
                (&cent_a, 0.96),
                (
                    &neuroaxis_core::deterministic_unit_vec(
                        neuroaxis_core::stable_hash(b"dup_noise"),
                        config.dim,
                    ),
                    0.04,
                ),
            ],
            config.dim,
        );
        let key_b = key_a.clone();

        let mod_a = crate::neurogenesis::DynamicRimCellModule::new(config.dim, d_k, -0.2, &device);
        let mod_b = crate::neurogenesis::DynamicRimCellModule::new(config.dim, d_k, -0.2, &device);
        let id_a;
        let id_b;
        {
            let mut tmp_states = Tensor::<2>::zeros([NUM_SPECIALISTS, config.dim], &device);
            id_a = engine.rim_pool_mut().push_dynamic_for_test(
                "dup_a",
                mod_a,
                cent_a,
                key_a,
                0,
                5,
                &mut tmp_states,
                &device,
            );
            id_b = engine.rim_pool_mut().push_dynamic_for_test(
                "dup_b",
                mod_b,
                cent_b,
                key_b,
                0,
                1,
                &mut tmp_states,
                &device,
            );
        }
        engine.sync_rim_states_shape();
        assert_eq!(engine.dynamic_specialist_count(), 2);

        // Save & reload dynamic specialists BEFORE pruning (evaluate reloaded model prior to cleanup per ADR-013).
        let sess_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m8_sess_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&sess_dir);
        crate::session::save_live_session(&engine, &sess_dir).expect("save session w/ dyn rims");
        let (rel_mem, rel_fl) = crate::session::load_live_session(&sess_dir)
            .expect("load session")
            .expect("files exist");
        let mut reloaded_engine = CognitiveEngine::new(
            WorkspaceModel::new(&config, &device),
            rel_mem,
            config,
            device,
        )
        .with_frame_learner(rel_fl);
        let reloaded_cnt =
            crate::session::load_dynamic_rims_into_engine(&mut reloaded_engine, &sess_dir)
                .expect("reload dynamic rims");
        assert_eq!(reloaded_cnt, 2);
        let _ = reloaded_engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("reloaded dynamic RIM forward step succeeds");
        let _ = std::fs::remove_dir_all(&sess_dir);

        // First sleep cycle merges redundant pair (`dup_b` into `dup_a`), leaving 1 dynamic cell.
        let mut merged = false;
        let mut pruned_underutilized = false;
        for _ in 0..40 {
            let t = engine.step(SensoryInput::Idle).expect("idle sleep step");
            for act in &t.actions {
                if let CognitiveAction::PruneSpecialist {
                    specialist_id,
                    reason,
                    merged_into,
                    ..
                } = act
                {
                    if reason == "redundant_merge" && *specialist_id == id_b {
                        assert_eq!(*merged_into, Some(id_a));
                        merged = true;
                    } else if reason == "underutilized" && *specialist_id == id_a {
                        pruned_underutilized = true;
                    }
                }
            }
            if merged && pruned_underutilized {
                break;
            }
        }
        assert!(merged, "expected redundant pair to merge into {id_a}");
        assert!(
            pruned_underutilized,
            "expected under-utilized survivor {id_a} to prune after grace + idle sleeps"
        );
        assert_eq!(engine.dynamic_specialist_count(), 0);
        // Base 4 specialists remain functional after rim_states shrinking back to [4, dim].
        let final_step = engine
            .step(SensoryInput::Idle)
            .expect("post-prune step succeeds cleanly");
        assert_eq!(final_step.active_specialists.len(), 2);
    }

    #[test]
    fn sleep_policy_consolidation_learns_explicit_live_feedback_without_forgetting_baseline() {
        let device = Device::flex();
        device.seed(515);
        let config = WorkspaceConfig {
            num_slots: 6,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(config.dim);
        let model = WorkspaceModel::new(&config, &device);
        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 8,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(model, mem, config, device)
            .with_sleep_config(sleep_cfg)
            .with_sleep_plasticity_config(SleepPlasticityConfig {
                policy_steps: 24,
                policy_lr: 8e-3,
                lambda_policy_distill: 0.5,
                explicit_feedback_weight: 5.0,
                ..Default::default()
            });

        let prob_for = |t: &EpochTelemetry, kind: PolicyActionKind| -> f32 {
            t.policy_probs
                .iter()
                .find(|(k, _)| *k == kind)
                .map(|(_, p)| *p)
                .unwrap_or(0.0)
        };

        let en = LanguageTag::en();
        let probe_before = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("baseline probe utterance succeeds");
        let p_store_before = prob_for(&probe_before, PolicyActionKind::StoreEpisode);

        // Teach explicit feedback preferring StoreEpisode on that context.
        for _ in 0..3 {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "the traveler walked to the beach".to_string(),
                })
                .expect("training utterance");
            assert!(engine.record_policy_feedback(Some(PolicyActionKind::StoreEpisode), 1.0));
        }

        // Trigger sleep consolidation via Idle streak.
        let mut consolidated = false;
        for _ in 0..10 {
            let t = engine.step(SensoryInput::Idle).expect("idle sleep step");
            if t.actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::ConsolidateNeuralWeights { policy_samples, .. } if *policy_samples > 0))
            {
                consolidated = true;
            }
        }
        assert!(
            consolidated,
            "expected sleep to consolidate explicit policy feedback; stats={:?}, retention={:?}",
            engine.plasticity_stats(),
            engine.last_retention_report()
        );
        assert_eq!(engine.plasticity_stats().policy_updates, 1);

        let probe_after = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "the traveler walked to the beach".to_string(),
            })
            .expect("post-sleep probe utterance succeeds");
        let p_store_after = prob_for(&probe_after, PolicyActionKind::StoreEpisode);
        assert!(
            p_store_after > p_store_before + 0.10 && p_store_after > p_store_before * 2.0,
            "expected taught StoreEpisode prob to climb significantly: {p_store_before} -> {p_store_after}"
        );

        // Baseline calm Idle should still prefer InternalRuminate cleanly.
        let mut last_idle = None;
        for _ in 0..3 {
            last_idle = Some(engine.step(SensoryInput::Idle).expect("calm idle check"));
        }
        let calm_idle = last_idle.expect("idle telemetry");
        assert_eq!(calm_idle.policy_probs[0].0, PolicyActionKind::InternalRuminate);
    }

    #[test]
    fn session_persistence_roundtrips_adapted_jepa_and_policy_weights() {
        let device = Device::flex();
        device.seed(616);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let en = LanguageTag::en();
        let sess_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m9_session_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&sess_dir);

        let post_reload_expected_store;
        {
            let mem = seed_english_lexicon(config.dim);
            let model = WorkspaceModel::new(&config, &device);
            let mut engine = CognitiveEngine::new(model, mem, config.clone(), device.clone())
                .with_sleep_config(SleepConfig {
                    idle_trigger_streak: 4,
                    sleep_interval_ticks: 8,
                    ..Default::default()
                })
                .with_sleep_plasticity_config(SleepPlasticityConfig {
                    window_len: 6,
                    window_stride: 3,
                    min_live_jepa_windows: 2,
                    min_jepa_surprise: 0.15,
                    jepa_steps: 4,
                    policy_steps: 12,
                    ..Default::default()
                });

            let c0 = deterministic_unit_vec(101, config.dim);
            let c1 = deterministic_unit_vec(202, config.dim);
            let c2 = deterministic_unit_vec(303, config.dim);
            for i in 0..10 {
                let emb = match i % 3 {
                    0 => c0.clone(),
                    1 => c1.clone(),
                    _ => c2.clone(),
                };
                engine
                    .step(SensoryInput::VisualPrototype {
                        embedding: emb,
                        label_hint: None,
                    })
                    .expect("visual cycle step");
            }
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked to the ocean".to_string(),
                })
                .expect("utterance");
            assert!(engine.record_policy_feedback(Some(PolicyActionKind::FocusAssociation), 1.0));

            for _ in 0..8 {
                engine.step(SensoryInput::Idle).expect("sleep step");
            }
            let stats = engine.plasticity_stats();
            assert!(stats.jepa_updates >= 1 && stats.policy_updates >= 1);

            // Reset transient affect & workspace slot state so pre-save and post-reload evaluate identical policy weights.
            engine.affect = neuroaxis_core::AffectModule::default();
            engine.isolate_context_boundary();
            let check_t = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked to the ocean".to_string(),
                })
                .expect("pre-save check");
            post_reload_expected_store = check_t
                .policy_probs
                .iter()
                .find(|(k, _)| *k == PolicyActionKind::FocusAssociation)
                .map(|(_, p)| *p)
                .unwrap_or(0.0);

            crate::session::save_live_session(&engine, &sess_dir).expect("save live session");
        }

        let (rel_mem, rel_fl) = crate::session::load_live_session(&sess_dir)
            .expect("load session")
            .expect("session exists");
        let fresh_ws = WorkspaceModel::new(&config, &device);
        let mut reloaded = CognitiveEngine::new(fresh_ws, rel_mem, config, device)
            .with_frame_learner(rel_fl);
        let report = crate::session::load_session_neural_state_into_engine(&mut reloaded, &sess_dir)
            .expect("load adapted neural weights");
        assert!(report.loaded_jepa);
        assert!(report.loaded_policy);

        // Evaluate reloaded weights before cleaning temp dir (ADR-013 lazy .bpk references).
        let after_t = reloaded
            .step(SensoryInput::Utterance {
                lang: en,
                text: "she walked to the ocean".to_string(),
            })
            .expect("post-reload utterance");
        let _ = std::fs::remove_dir_all(&sess_dir);

        let actual_focus = after_t
            .policy_probs
            .iter()
            .find(|(k, _)| *k == PolicyActionKind::FocusAssociation)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);
        assert!(
            (actual_focus - post_reload_expected_store).abs() < 0.05,
            "reloaded policy prediction diverged: saved={post_reload_expected_store}, reloaded={actual_focus}"
        );
    }

    #[test]
    fn multimodal_co_occurrence_unifies_nameless_vision_and_word_in_sleep() {
        let device = Device::flex();
        device.seed(717);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        // Register a word-only noun with NO visual prototype yet.
        let falcon_emb = deterministic_unit_vec(888, config.dim);
        let c_falcon = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("diurnal bird of prey".to_string()),
                falcon_emb,
                None,
                1,
            )
            .expect("insert text noun");
        mem.bind_lexeme_hebbian("falcon", en.clone(), c_falcon, 0.95);

        let model = WorkspaceModel::new(&config, &device);
        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 8,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(model, mem, config.clone(), device)
            .with_sleep_config(sleep_cfg);

        // 1. Vision-only pipeline sees an unfamiliar bird -> mints NAMELESS C_vis separate from C_falcon.
        let vis_pipe = crate::input_pipeline::VisionInputPipeline::new();
        let falcon_photo = deterministic_unit_vec(999, config.dim);
        let vis_frame = vis_pipe
            .encode_frame(falcon_photo.clone(), config.dim)
            .expect("vision frame");
        let t1 = engine
            .step(SensoryInput::PerceptualFrame(vis_frame.clone()))
            .expect("perceptual vision step");
        let c_vis = t1
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .expect("expected nameless perceptual induction");
        assert_ne!(c_vis, c_falcon);
        assert!(engine.memory().is_nameless(c_vis));

        // 2. Co-present vision frame alongside text utterance `"falcon"` twice across wake epochs.
        let txt_pipe = crate::input_pipeline::TextInputPipeline::new(en.clone());
        let txt_frame = txt_pipe
            .encode_frame("falcon".to_string(), config.dim)
            .expect("text frame");
        for _ in 0..2 {
            engine
                .step(SensoryInput::MultiFrame(vec![
                    vis_frame.clone(),
                    txt_frame.clone(),
                ]))
                .expect("multiframe co-occurrence");
        }
        // Still separate during wakefulness before sleep unification!
        assert_eq!(engine.memory().canonical_id(c_vis), c_vis);

        // 3. Sleep unifies `c_vis` into `c_falcon`.
        let mut unified_action = false;
        for _ in 0..8 {
            let t = engine.step(SensoryInput::Idle).expect("idle sleep");
            if t.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::UnifyConcepts { keep, absorbed, .. }
                        if *keep == c_falcon && *absorbed == c_vis
                )
            }) {
                unified_action = true;
                break;
            }
        }
        assert!(unified_action, "expected sleep to emit UnifyConcepts({c_falcon} <- {c_vis})");
        assert_eq!(engine.memory().canonical_id(c_vis), c_falcon);

        // 4. Future vision-only probe now activates the unified concept `c_falcon` directly!
        let post = engine
            .step(SensoryInput::PerceptualFrame(vis_frame))
            .expect("post-unification vision probe");
        assert!(
            post.active_concepts
                .iter()
                .any(|(cid, lbl, _)| *cid == c_falcon && lbl == "falcon"),
            "expected vision-only frame to resolve to 'falcon' ({c_falcon}), got {:?}",
            post.active_concepts
        );
    }

    #[test]
    fn end_to_end_real_perceptual_pipelines_unify_adapt_in_sleep_and_roundtrip_session() {
        use crate::perceptual::{AudioSpectrogramPipeline, RgbImageFrame, VisionFileOrFramePipeline};
        use crate::session::{
            load_live_session, load_session_neural_state_into_engine, save_live_session,
        };
        use neuroaxis_core::SemanticCategory;

        let device = Device::flex();
        device.seed(303);
        let config = WorkspaceConfig::default();
        let en = LanguageTag::en();
        let mut mem = seed_english_lexicon(config.dim);
        let target_vec = mem.concept_embedding(
            mem.lookup_lexeme(&en, "beach").expect("beach")[0].0,
        ).expect("emb").to_vec();
        // Ensure a distinct noun target exists cleanly.
        let c_coral = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("bright underwater reef structure".to_string()),
                blend_unit_vecs(&[(&target_vec, 0.5), (&deterministic_unit_vec(777, config.dim), 0.85)], config.dim),
                None,
                1,
            )
            .expect("insert coral");
        mem.bind_lexeme_hebbian("coral", en.clone(), c_coral, 0.95);

        let model = WorkspaceModel::new(&config, &device);
        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 3,
            sleep_interval_ticks: 6,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(model, mem, config.clone(), device.clone())
            .with_sleep_config(sleep_cfg);

        let make_reef = |brightness: f32| -> RgbImageFrame {
            let mut rgb = vec![0u8; 64 * 64 * 3];
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let fx = (x as f32) / 64.0 - 0.5;
                    let fy = (y as f32) / 64.0 - 0.5;
                    let rad = (fx * fx + fy * fy).sqrt();
                    let (r, g, b) = if rad < 0.28 {
                        (245.0, 95.0, 75.0)
                    } else {
                        (18.0, 90.0, 170.0)
                    };
                    let idx = ((y * 64 + x) * 3) as usize;
                    rgb[idx] = (r * brightness).clamp(0.0, 255.0) as u8;
                    rgb[idx + 1] = (g * brightness).clamp(0.0, 255.0) as u8;
                    rgb[idx + 2] = (b * brightness).clamp(0.0, 255.0) as u8;
                }
            }
            RgbImageFrame::new(64, 64, rgb).expect("reef frame")
        };
        let make_dark_box = |offset: f32| -> RgbImageFrame {
            let mut rgb = vec![0u8; 64 * 64 * 3];
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let (r, g, b) = if ((x + y) % 8) < 4 {
                        (40.0 + offset, 190.0, 60.0)
                    } else {
                        (15.0, 35.0, 20.0)
                    };
                    let idx = ((y * 64 + x) * 3) as usize;
                    rgb[idx] = r.clamp(0.0, 255.0) as u8;
                    rgb[idx + 1] = g as u8;
                    rgb[idx + 2] = b as u8;
                }
            }
            RgbImageFrame::new(64, 64, rgb).expect("box frame")
        };

        let vis_pipe = VisionFileOrFramePipeline::new();
        let reef1 = vis_pipe.encode_rgb_frame(&make_reef(1.0), config.dim).expect("reef1");
        let reef2 = vis_pipe.encode_rgb_frame(&make_reef(0.88), config.dim).expect("reef2");
        let box1 = vis_pipe.encode_rgb_frame(&make_dark_box(0.0), config.dim).expect("box1");
        let box2 = vis_pipe.encode_rgb_frame(&make_dark_box(12.0), config.dim).expect("box2");

        let t_r = engine.step(SensoryInput::PerceptualFrame(reef1.clone())).expect("step reef1");
        let c_reef = t_r
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .expect("reef induces nameless concept");
        let t_r2 = engine.step(SensoryInput::PerceptualFrame(reef2.clone())).expect("step reef2");
        assert!(t_r2.active_concepts.iter().any(|(id, _, _)| *id == c_reef));

        let t_box = engine.step(SensoryInput::PerceptualFrame(box1.clone())).expect("step box1");
        let c_box = t_box
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .expect("box induces nameless concept");
        engine.step(SensoryInput::PerceptualFrame(box2)).expect("step box2");

        let aud_pipe = AudioSpectrogramPipeline::new();
        let wav_tone: Vec<f32> = (0..1024)
            .map(|i| (i as f32 * 0.28).sin() * 0.6)
            .collect();
        let f_aud = aud_pipe.encode_waveform(&wav_tone, 8000, config.dim).expect("audio wave");
        let t_aud = engine.step(SensoryInput::PerceptualFrame(f_aud)).expect("step audio");
        assert!(t_aud
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { modality, .. } if *modality == ModalityId::audio())));

        // Teach identity between nameless reef image concept and `'coral'` word concept.
        assert!(engine.teach_identity(c_reef, c_coral));

        // Sleep consolidates both UnifyConcepts AND GPU vision adapter adaptation.
        let mut saw_unify = false;
        let mut saw_adapter_sleep = false;
        for _ in 0..6 {
            let t = engine.step(SensoryInput::Idle).expect("idle tick");
            for a in &t.actions {
                if matches!(a, CognitiveAction::UnifyConcepts { keep, absorbed, .. } if *keep == c_coral && *absorbed == c_reef) {
                    saw_unify = true;
                }
                if matches!(a, CognitiveAction::ConsolidatePerceptualAdapter { modality, anchor_retention, .. } if *modality == ModalityId::vision() && *anchor_retention >= 0.85) {
                    saw_adapter_sleep = true;
                }
            }
            if saw_unify && saw_adapter_sleep {
                break;
            }
        }
        assert!(saw_unify, "expected sleep UnifyConcepts for coral");
        assert!(saw_adapter_sleep, "expected sleep ConsolidatePerceptualAdapter for vision");
        assert!(engine.perceptual_adapter_updates() >= 1);

        // Save live session & reload into fresh engine: adapted vision adapter restores cleanly.
        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_perc_sess_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        save_live_session(&engine, &tmp_dir).expect("save session");

        let (re_mem, re_lrn) = load_live_session(&tmp_dir)
            .expect("load ok")
            .expect("session present");
        let mut engine2 = CognitiveEngine::new(
            WorkspaceModel::new(&config, &device),
            re_mem,
            config.clone(),
            device,
        )
        .with_frame_learner(re_lrn)
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 32,
            ..Default::default()
        });
        let neural_rep = load_session_neural_state_into_engine(&mut engine2, &tmp_dir)
            .expect("neural load");
        let _ = std::fs::remove_dir_all(&tmp_dir);

        assert_eq!(neural_rep.loaded_perceptual_adapters, 1);
        let post_r = engine2
            .step(SensoryInput::PerceptualFrame(reef2))
            .expect("post reload reef2");
        assert!(
            post_r.active_concepts.iter().any(|(id, lbl, _)| *id == c_coral && lbl == "coral"),
            "expected post-reload vision frame to activate 'coral', got {:?}",
            post_r.active_concepts
        );
        for _ in 0..8 {
            engine2.step(SensoryInput::Idle).expect("decay working activations");
        }
        let post_box = engine2
            .step(SensoryInput::PerceptualFrame(box1))
            .expect("post reload box1");
        assert_eq!(
            post_box.active_concepts.first().map(|(id, _, _)| *id),
            Some(c_box),
            "expected unrelated object to hit {c_box}, got {:?}",
            post_box.active_concepts
        );
        assert!(
            !post_box.active_concepts.iter().any(|(id, _, _)| *id == c_coral),
            "unrelated object should remain distinct from coral"
        );
    }

    #[test]
    fn recurring_nameless_and_provisional_concepts_trigger_ask_question_and_resolve_after_teaching() {
        let device = Device::flex();
        device.seed(71);
        let config = WorkspaceConfig::default();
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let decoder = HostSpeechDecoderCache::from_module(&crate::SpeechDecoderModule::new(
            &crate::SpeechDecoderConfig::for_dim(config.dim),
            &device,
        ))
        .expect("host speech decoder");

        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&config, &device),
            mem,
            config.clone(),
            device,
        )
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 4,
            min_unify_cooccurrences: 2,
            min_unify_strength: 0.90,
            ..Default::default()
        })
        .with_speech_decoder(decoder);

        let vis_pipe = crate::VisionFileOrFramePipeline::new();
        let beach_cid = engine.memory().lookup_lexeme(&en, "beach").unwrap()[0].0;

        let make_img = |base_r: u8| {
            let mut rgb = vec![0u8; 64 * 48 * 3];
            for y in 0..48 {
                for x in 0..64 {
                    let i = (y * 64 + x) * 3;
                    if x < 32 {
                        rgb[i] = base_r;
                        rgb[i + 1] = 190;
                        rgb[i + 2] = 110;
                    } else {
                        rgb[i] = 40;
                        rgb[i + 1] = 100;
                        rgb[i + 2] = 220;
                    }
                }
            }
            crate::RgbImageFrame::new(64, 48, rgb).unwrap()
        };
        let f1 = vis_pipe.encode_rgb_frame(&make_img(220), config.dim).unwrap();
        let f2 = vis_pipe.encode_rgb_frame(&make_img(224), config.dim).unwrap();
        let f3 = vis_pipe.encode_rgb_frame(&make_img(222), config.dim).unwrap();

        // 1st encounter: induces nameless concept without asking yet.
        let t1 = engine.step(SensoryInput::PerceptualFrame(f1)).unwrap();
        let c_vis = t1
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .expect("1st encounter induces nameless concept");
        assert!(!t1.actions.iter().any(|a| matches!(a, CognitiveAction::AskQuestion { .. })));

        // 2nd encounter of the SAME nameless concept: triggers Active Inference AskQuestion.
        let t2 = engine.step(SensoryInput::PerceptualFrame(f2)).unwrap();
        assert!(
            t2.actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::AskQuestion { target, .. } if *target == c_vis)),
            "expected 2nd recurring nameless stimulus to trigger AskQuestion, actions={:?}",
            t2.actions
        );

        // 3rd immediate encounter respects cooldown (no repeat spam).
        let t3 = engine.step(SensoryInput::PerceptualFrame(f3.clone())).unwrap();
        assert!(
            !t3.actions.iter().any(|a| matches!(a, CognitiveAction::AskQuestion { .. })),
            "expected AskQuestion cooldown on immediate 3rd encounter"
        );

        // Teach identity & sleep -> clears curiosity and names concept as 'beach'.
        assert!(engine.teach_identity(c_vis, beach_cid));
        for _ in 0..5 {
            engine.step(SensoryInput::Idle).unwrap();
        }
        assert!(!engine.memory().is_nameless(c_vis));

        // Provisional lexical encounter -> recurring encounter asks -> relation teaching resolves it.
        let p1 = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walks glorb the sun".to_string(),
            })
            .unwrap();
        assert!(!p1.actions.iter().any(|a| matches!(a, CognitiveAction::AskQuestion { .. })));
        let p2 = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walks glorb the sun".to_string(),
            })
            .unwrap();
        assert!(
            p2.actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::AskQuestion { question, .. } if question.contains("glorb"))),
            "expected recurring provisional word 'glorb' to trigger AskQuestion, actions={:?}",
            p2.actions
        );

        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "glorb is a direction".to_string(),
            })
            .unwrap();
        let p3 = engine
            .step(SensoryInput::PerceptualFrame(f3))
            .unwrap();
        assert!(
            !p3.actions.iter().any(|a| matches!(a, CognitiveAction::AskQuestion { .. })),
            "expected no AskQuestion once unified to 'beach'"
        );
    }

    #[test]
    fn grounded_relational_and_episodic_qa_updates_after_sleep_unification() {
        let device = Device::flex();
        device.seed(73);
        let config = WorkspaceConfig::default();
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();
        let beach_cid = mem.lookup_lexeme(&en, "beach").unwrap()[0].0;
        mem.bind_lexeme_hebbian("praia", pt.clone(), beach_cid, 0.95);

        let decoder = HostSpeechDecoderCache::from_module(&crate::SpeechDecoderModule::new(
            &crate::SpeechDecoderConfig::for_dim(config.dim),
            &device,
        ))
        .expect("host speech decoder");

        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&config, &device),
            mem,
            config.clone(),
            device,
        )
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 4,
            min_unify_cooccurrences: 2,
            min_unify_strength: 0.90,
            ..Default::default()
        })
        .with_speech_decoder(decoder);

        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "towards is a direction".to_string(),
            })
            .unwrap();

        let vis_obs = deterministic_unit_vec(neuroaxis_core::stable_hash(b"engine_qa:coast"), config.dim);
        let vis_pipe = crate::VisionInputPipeline::new();
        let f_vis = vis_pipe.encode_frame(vis_obs.clone(), config.dim).unwrap();
        let tv = engine.step(SensoryInput::PerceptualFrame(f_vis.clone())).unwrap();
        let c_vis = tv
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .expect("induced nameless visual concept");

        let q_rel = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "what is towards?".to_string(),
            })
            .unwrap();
        let ans_rel = q_rel
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                _ => None,
            })
            .expect("grounded Q&A answer");
        assert!(ans_rel.contains("direction"), "expected 'direction', got: {ans_rel}");

        let q_seen_before = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "what did you see earlier?".to_string(),
            })
            .unwrap();
        let ans_before = q_seen_before
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                _ => None,
            })
            .expect("episodic answer before sleep");
        assert!(ans_before.contains("vision:"), "expected nameless before unification: {ans_before}");

        assert!(engine.teach_identity(c_vis, beach_cid));
        for _ in 0..5 {
            engine.step(SensoryInput::Idle).unwrap();
        }

        let q_seen_after = engine
            .step(SensoryInput::Utterance {
                lang: pt.clone(),
                text: "o que você viu?".to_string(),
            })
            .unwrap();
        let ans_after = q_seen_after
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                _ => None,
            })
            .expect("episodic answer after sleep");
        assert!(ans_after.contains("praia"), "expected unified 'praia', got: {ans_after}");
    }

    #[test]
    fn paragraph_discourse_coreference_and_typed_relations_en_and_pt() {
        let device = Device::flex();
        device.seed(41);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();
        let pt = LanguageTag::pt();

        let traces_en = engine
            .step_paragraph(
                &en,
                "The rover_node reached mars_base. It has a lithium_cell; it is located in mars_base.",
            )
            .expect("paragraph EN");
        assert_eq!(traces_en.len(), 3);

        let why_loc = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "Where's the rover node?".to_string(),
            })
            .expect("where query");
        let loc_ans = why_loc
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("loc answer");
        assert!(
            loc_ans.contains("mars base"),
            "expected anaphora-resolved location 'mars base', got: {loc_ans}"
        );

        engine.clear_discourse_memory();
        let traces_pt = engine
            .step_paragraph(&pt, "O sensor_termico detecta calor. Ele causa alerta_critico.")
            .expect("paragraph PT");
        assert_eq!(traces_pt.len(), 2);

        let q_pt = engine
            .step(SensoryInput::Utterance {
                lang: pt,
                text: "Por que alerta critico?".to_string(),
            })
            .expect("why PT query");
        let ans_pt = q_pt
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("PT why answer");
        assert!(
            ans_pt.contains("sensor termico"),
            "expected PT anaphora-resolved causal source 'sensor termico', got: {ans_pt}"
        );
    }

    #[test]
    fn reason_multi_hop_walks_causal_chain_and_halts_cleanly() {
        let device = Device::flex();
        device.seed(43);
        let config = WorkspaceConfig::default();
        let dim = config.dim;
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        let heat = mem
            .induce_anchor_noun("overheating", en.clone(), &deterministic_unit_vec(1, dim), 1)
            .expect("heat");
        let throttle = mem
            .induce_anchor_noun("throttling", en.clone(), &deterministic_unit_vec(2, dim), 1)
            .expect("throttle");
        let slow = mem
            .induce_anchor_noun("slowdown", en.clone(), &deterministic_unit_vec(3, dim), 1)
            .expect("slow");
        let island = mem
            .induce_anchor_noun("isolated_node", en, &deterministic_unit_vec(4, dim), 1)
            .expect("island");

        mem.learn_definitional_relation(heat, SemanticRelationKind::Causes, throttle, 0.5, 2);
        mem.learn_definitional_relation(throttle, SemanticRelationKind::Causes, slow, 0.5, 3);

        let engine = CognitiveEngine::new(model, mem, config, device);

        let fwd = engine.reason_multi_hop(heat, 4);
        assert_eq!(fwd.reasoning_chain.len(), 2);
        assert_eq!(fwd.reasoning_chain[0], (heat, SemanticRelationKind::Causes, throttle));
        assert_eq!(fwd.reasoning_chain[1], (throttle, SemanticRelationKind::Causes, slow));
        assert!(!fwd.hop_cosines.is_empty());

        let bwd = engine.reason_multi_hop(slow, 4);
        assert_eq!(bwd.reasoning_chain.len(), 2);
        assert_eq!(bwd.reasoning_chain[0], (heat, SemanticRelationKind::Causes, throttle));
        assert_eq!(bwd.reasoning_chain[1], (throttle, SemanticRelationKind::Causes, slow));

        let iso = engine.reason_multi_hop(island, 4);
        assert!(iso.reasoning_chain.is_empty());
        assert!(!iso.hop_cosines.is_empty());
    }

    #[test]
    fn typical_dictionary_places_do_not_prove_where_a_taught_thing_is() {
        use SemanticRelationKind::{Hypernym, LocatedIn};
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(16);
        let mut mem = AssociativeMemory::new(16);
        let mut add = |i: u64| {
            let (cat, pos) = (neuroaxis_core::SemanticCategory::Abstract, PartOfSpeech::Noun);
            mem.insert_concept(cat, pos, None, deterministic_unit_vec(i, 16), None, 1).expect("concept")
        };
        let [keys, drawer, kitchen, rex, dog, animal] = [1, 2, 3, 4, 5, 6].map(&mut add);
        mem.seed_dictionary_relations_bulk(&[
            (drawer, LocatedIn, kitchen, 0.9),
            (dog, Hypernym, animal, 0.9),
        ]);
        mem.learn_definitional_relation(keys, LocatedIn, drawer, 0.5, 2);
        mem.learn_definitional_relation(rex, Hypernym, dog, 0.5, 2);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let report = engine.learn_from_thought(&[keys, rex, drawer]);
        assert_eq!((report.staged, report.graduated), (2, 1));
        let knows = |s, t| engine.memory().relations_for(s).iter().any(|r| r.1 == t);
        assert!(knows(rex, animal), "a taught dog is an animal");
        assert!(!knows(keys, kitchen), "only a hypothesis");
    }

    #[test]
    fn corpus_staging_interactive_commit_and_negation_correction_in_engine() {
        let device = Device::flex();
        device.seed(47);
        let config = WorkspaceConfig::default();
        let dim = config.dim;
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        let dog = mem
            .insert_concept_with_synset(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("domesticated canine".to_string()),
                Some("n:02084071".to_string()),
                deterministic_unit_vec(701, dim),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("wolfhound", en.clone(), dog, 0.96);
        mem.induce_anchor_noun("fur", en.clone(), &deterministic_unit_vec(702, dim), 0)
            .unwrap();
        mem.induce_anchor_noun("case", en.clone(), &deterministic_unit_vec(703, dim), 0)
            .unwrap();
        let tutor = mem
            .induce_anchor_noun("tutor", en.clone(), &deterministic_unit_vec(704, dim), 0)
            .unwrap();

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        // 1. Corpus sighting #1 stages "wolfhound has fur" without exposing in semantic Q&A.
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "the wolfhound has fur".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert!(engine.memory().typed_relations_for(dog).is_empty());

        // 2. Corpus sighting #2 promotes it; generic target "case" stays blocked.
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "the wolfhound has fur".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert_eq!(engine.memory().typed_relations_for(dog).len(), 1);

        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "a wolfhound is a case".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert_eq!(engine.memory().typed_relations_for(dog).len(), 1);

        // 3. Direct interactive teaching commits on 1 sighting, and negation removes it.
        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "a wolfhound is a tutor".to_string(),
            })
            .unwrap();
        assert!(engine
            .memory()
            .typed_relations_for(dog)
            .iter()
            .any(|&(r, t, _)| r == SemanticRelationKind::Hypernym && t == tutor));

        let neg_tel = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "a wolfhound is not a tutor".to_string(),
            })
            .unwrap();
        let neg_resp = neg_tel
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("negation response emitted");
        assert!(neg_resp.contains("removed"), "got: {neg_resp}");
        assert!(engine
            .memory()
            .typed_relations_for(dog)
            .iter()
            .all(|&(r, t, _)| !(r == SemanticRelationKind::Hypernym && t == tutor)));
    }

    #[test]
    fn end_document_boundary_preserves_intra_paragraph_coref_but_isolates_unrelated_docs() {
        let device = Device::flex();
        device.seed(53);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();

        let traces = engine
            .step_paragraph(
                &en,
                "The rover_alpha reached mars_orbit. It has solar_array.",
            )
            .expect("intra-paragraph coreference");
        assert_eq!(traces.len(), 2);
        assert!(engine.plasticity.wake_trajectory_len() >= 2);

        let rover_id = engine
            .memory()
            .resolve_lexeme(&en, "rover_alpha")
            .first()
            .map(|&(c, _)| c)
            .expect("rover_alpha created");
        assert!(
            engine
                .memory()
                .typed_relations_for(rover_id)
                .iter()
                .any(|&(r, _, _)| r == SemanticRelationKind::HasProperty),
            "intra-paragraph pronoun must bind to rover_alpha"
        );

        engine.end_document_boundary();
        assert_eq!(
            engine.plasticity.wake_trajectory_len(),
            0,
            "JEPA wake trajectory must split cleanly at document boundary"
        );

        // Next unrelated document: `"It has lunar_dust"` must NOT attach onto `rover_alpha`.
        engine
            .step_paragraph(&en, "It has lunar_dust.")
            .expect("next independent doc");
        assert_eq!(
            engine.memory().typed_relations_for(rover_id).len(),
            1,
            "previous document antecedent must not leak across end_document_boundary()"
        );
    }

    #[test]
    fn polysemy_fission_and_contextual_disambiguation_handle_banco_senses_end_to_end() {
        let device = Device::flex();
        device.seed(61);
        let config = WorkspaceConfig {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            ..WorkspaceConfig::default()
        };
        let dim = config.dim;
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = AssociativeMemory::new(dim);
        let pt = LanguageTag::pt();

        let make_block = |offset: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            for slot in v.iter_mut().skip(offset).take(64) {
                *slot = 1.0;
            }
            neuroaxis_core::l2_normalize(&v)
        };
        let ctx_bench = make_block(0);
        let ctx_money = make_block(80);
        let ctx_eye = make_block(160);
        let ctx_verb = make_block(240);

        for (w, pos, cat) in [
            ("o", PartOfSpeech::Determiner, SemanticCategory::Abstract),
            ("a", PartOfSpeech::Determiner, SemanticCategory::Abstract),
            ("e", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
            ("de", PartOfSpeech::Preposition, SemanticCategory::Abstract),
            ("no", PartOfSpeech::Preposition, SemanticCategory::SpatialRelation),
            ("na", PartOfSpeech::Preposition, SemanticCategory::SpatialRelation),
            ("do", PartOfSpeech::Preposition, SemanticCategory::Abstract),
            ("eu", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ] {
            let cid = mem
                .insert_concept(cat, pos, Some(format!("PT {pos:?}")), make_block(320), None, 0)
                .unwrap();
            mem.bind_lexeme_hebbian(w, pt.clone(), cid, 0.96);
        }

        let sentar = mem.insert_concept(SemanticCategory::Action, PartOfSpeech::Verb, None, ctx_bench.clone(), None, 0).unwrap();
        let madeira = mem.insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_bench.clone(), None, 0).unwrap();
        let praca = mem.insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, ctx_bench.clone(), None, 0).unwrap();
        mem.bind_lexeme_hebbian("sentar", pt.clone(), sentar, 0.92);
        mem.bind_lexeme_hebbian("madeira", pt.clone(), madeira, 0.92);
        mem.bind_lexeme_hebbian("praça", pt.clone(), praca, 0.92);

        let c_bench = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, Some("assento de madeira".to_string()), ctx_bench, None, 0)
            .unwrap();
        mem.bind_lexeme_hebbian("banco", pt.clone(), c_bench, 0.90);
        mem.add_synapse(c_bench, sentar, 0.80);
        mem.add_synapse(c_bench, madeira, 0.80);
        mem.add_synapse(c_bench, praca, 0.80);

        for (w, pos, cat, emb) in [
            ("dinheiro", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, ctx_money.clone()),
            ("conta", PartOfSpeech::Noun, SemanticCategory::Abstract, ctx_money.clone()),
            ("juros", PartOfSpeech::Noun, SemanticCategory::Abstract, ctx_money.clone()),
            ("olhos", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, ctx_eye.clone()),
            ("córnea", PartOfSpeech::Noun, SemanticCategory::PhysicalObject, ctx_eye.clone()),
            ("doação", PartOfSpeech::Noun, SemanticCategory::Action, ctx_eye.clone()),
            ("pagar", PartOfSpeech::Verb, SemanticCategory::Action, ctx_verb.clone()),
            ("viagem", PartOfSpeech::Noun, SemanticCategory::Abstract, ctx_verb),
        ] {
            let cid = mem.insert_concept(cat, pos, None, emb, None, 0).unwrap();
            mem.bind_lexeme_hebbian(w, pt.clone(), cid, 0.92);
        }

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        // 1. Money bank emerges across 2 consistent sightings without contaminating c_bench.
        for txt in [
            "o banco guarda dinheiro e conta",
            "dinheiro fica no banco com conta e juros",
        ] {
            engine
                .step(SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: txt.to_string(),
                })
                .unwrap();
        }
        let after_money = engine.memory().all_senses_for(&pt, "banco");
        assert_eq!(after_money.len(), 2, "expected bench + money senses: {after_money:?}");
        let c_money = after_money.iter().copied().find(|&c| c != c_bench).unwrap();

        // 2. Eye bank emerges across 2 consistent sightings.
        for txt in [
            "o banco de olhos recebe córnea",
            "doação de olhos no banco ajuda córnea",
        ] {
            engine
                .step(SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: txt.to_string(),
                })
                .unwrap();
        }
        let after_eye = engine.memory().all_senses_for(&pt, "banco");
        assert_eq!(after_eye.len(), 3, "expected 3 noun senses: {after_eye:?}");
        let c_eye = after_eye
            .iter()
            .copied()
            .find(|&c| c != c_bench && c != c_money)
            .unwrap();

        // 3. Conjugated verb `"eu banco"` splits on clear Verb POS clash in orthogonal context.
        engine
            .step(SensoryInput::Utterance {
                lang: pt.clone(),
                text: "eu banco a viagem e pagar".to_string(),
            })
            .unwrap();
        let after_verb = engine.memory().all_senses_for(&pt, "banco");
        assert_eq!(after_verb.len(), 4, "expected 4 distinct senses of banco: {after_verb:?}");
        let c_verb = after_verb
            .iter()
            .copied()
            .find(|&c| c != c_bench && c != c_money && c != c_eye)
            .unwrap();
        assert_eq!(
            engine.memory().concept(c_verb).map(|c| c.canonical_pos),
            Some(PartOfSpeech::Verb)
        );

        // 4. Contextual lookup selects the matching ConceptId for each domain.
        let tel_bench = engine
            .step(SensoryInput::Utterance {
                lang: pt.clone(),
                text: "sentar na madeira do banco".to_string(),
            })
            .unwrap();
        assert!(tel_bench.active_concepts.iter().any(|&(c, _, _)| c == c_bench));
        assert!(!tel_bench.active_concepts.iter().any(|&(c, _, _)| c == c_money));

        let tel_money = engine
            .step(SensoryInput::Utterance {
                lang: pt.clone(),
                text: "juros e dinheiro no banco".to_string(),
            })
            .unwrap();
        assert!(tel_money.active_concepts.iter().any(|&(c, _, _)| c == c_money));
        assert!(!tel_money.active_concepts.iter().any(|&(c, _, _)| c == c_bench));

        let tel_eye = engine
            .step(SensoryInput::Utterance {
                lang: pt.clone(),
                text: "córnea e olhos no banco".to_string(),
            })
            .unwrap();
        assert!(tel_eye.active_concepts.iter().any(|&(c, _, _)| c == c_eye));

        // 5. Ambiguous query `"o que é banco?"` surfaces alternate senses.
        let qa_tel = engine
            .step(SensoryInput::Utterance {
                lang: pt,
                text: "o que é banco?".to_string(),
            })
            .unwrap();
        let qa_summary = qa_tel
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("expected conceptual response for 'o que é banco?'");
        assert!(
            qa_summary.contains("outros sentidos:"),
            "expected multi-sense hint in Q&A response, got: {qa_summary}"
        );
    }

    #[test]
    fn corpus_to_human_direct_isolates_chat_context_while_multi_turn_chat_persists() {
        let device = Device::flex();
        device.seed(71);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let corpus_tok = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                neuroaxis_core::l2_normalize(&vec![1.0; config.dim]),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("lantern_bg", en.clone(), corpus_tok, 0.94);

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        // 1. Background corpus study step populates working memory, JEPA wake trace & discourse memory.
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "rover_bg has lantern_bg".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert!(engine.working_activations.contains_key(&corpus_tok));
        assert!(engine.plasticity.wake_trajectory_len() >= 1);

        // 2. Switching to interactive HumanDirect chat isolates stale corpus working activations & JEPA state.
        let chat_tel_1 = engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked toward beach".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .unwrap();
        assert!(
            !chat_tel_1
                .active_concepts
                .iter()
                .any(|&(c, _, _)| c == corpus_tok),
            "background corpus concepts must not bleed into live HumanDirect chat: {:?}",
            chat_tel_1.active_concepts
        );

        let beach_id = engine
            .memory()
            .resolve_lexeme(&en, "beach")
            .first()
            .map(|&(c, _)| c)
            .unwrap();

        // 3. Second consecutive HumanDirect chat turn keeps conversational continuity (`beach` stays active).
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "ocean warm".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .unwrap();
        assert!(
            engine.working_activations.contains_key(&beach_id),
            "consecutive HumanDirect chat turns should retain conversational context"
        );

        // 4. Returning to Corpus isolates chat activations so chat doesn't bleed back into study.
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en,
                    text: "forest river".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert!(
            !engine.working_activations.contains_key(&beach_id),
            "switching back from HumanDirect to Corpus must isolate prior chat context"
        );
    }

    #[test]
    fn engine_preserves_agent_verb_patient_order_when_patient_has_lower_concept_id() {
        let device = Device::flex();
        device.seed(73);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let make_emb = |offset: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; config.dim];
            v[offset % config.dim] = 1.0;
            v[(offset + 1) % config.dim] = 0.5;
            neuroaxis_core::l2_normalize(&v)
        };
        let bird = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, None, make_emb(10), None, 0)
            .unwrap();
        let cat = mem
            .insert_concept(SemanticCategory::LivingBeing, PartOfSpeech::Noun, None, make_emb(20), None, 0)
            .unwrap();
        let chase = mem
            .insert_concept(SemanticCategory::Action, PartOfSpeech::Verb, None, make_emb(30), None, 0)
            .unwrap();
        let small = mem
            .insert_concept(SemanticCategory::Property, PartOfSpeech::Adjective, None, make_emb(40), None, 0)
            .unwrap();
        let garden = mem
            .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, None, make_emb(50), None, 0)
            .unwrap();
        for (w, cid) in [
            ("bird", bird),
            ("cat", cat),
            ("chase", chase),
            ("small", small),
            ("garden", garden),
        ] {
            mem.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
        }
        assert!(bird.0 < cat.0);

        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let tel = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "the cat chase a small bird in the garden".to_string(),
            })
            .unwrap();
        let summary = tel
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("expected EmitConceptualResponse");
        assert!(
            summary.contains("cat") && summary.contains("bird") && summary.contains("garden"),
            "expected agent, verb, patient, and location preserved, got: {summary}"
        );
        let cat_pos = summary.find("cat").unwrap();
        let bird_pos = summary.find("bird").unwrap();
        assert!(cat_pos < bird_pos, "expected agent 'cat' before patient 'bird', got: {summary}");
    }

    #[test]
    fn rim_write_scale_zero_ablation_preserves_stability_and_changes_workspace() {
        let device = Device::flex();
        device.seed(103);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(config.dim), &device);
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(config.dim), &device);

        let mut eng_active = CognitiveEngine::new(model.clone(), mem.clone(), config.clone(), device.clone())
            .with_rim_bank(rim.clone())
            .with_policy(policy.clone())
            .with_rim_write_scale(1.0);
        let mut eng_zero = CognitiveEngine::new(model, mem, config.clone(), device)
            .with_rim_bank(rim)
            .with_policy(policy)
            .with_rim_write_scale(0.0);

        let en = LanguageTag::en();
        let vis = neuroaxis_core::deterministic_unit_vec(404, config.dim);
        let inputs = vec![
            SensoryInput::Utterance {
                lang: en,
                text: "the cat walked into the garden".to_string(),
            },
            SensoryInput::VisualPrototype {
                embedding: vis,
                label_hint: None,
            },
            SensoryInput::Idle,
            SensoryInput::Idle,
            SensoryInput::Idle,
            SensoryInput::Idle,
            SensoryInput::Idle,
        ];

        for inp in inputs {
            let ta = eng_active.step(inp.clone()).expect("active engine step succeeds");
            let tz = eng_zero.step(inp).expect("zero-rim engine step succeeds");
            assert!(ta.workspace_energy.is_finite() && ta.workspace_energy < 10.0);
            assert!(tz.workspace_energy.is_finite() && tz.workspace_energy < 10.0);
            assert!(ta.prediction_surprise.is_finite());
            assert!(tz.prediction_surprise.is_finite());
        }

        let cos = cosine_similarity(eng_active.workspace_summary(), eng_zero.workspace_summary());
        assert!(
            (1.0 - cos) > 1e-4,
            "expected rim_write_scale=0.0 ablation to change workspace summary, got cos={cos:.6}"
        );
    }

    #[test]
    fn core_v2_engine_separates_cat_chased_bird_from_bird_chased_cat_in_workspace_slots() {
        let device = Device::flex();
        device.seed(409);
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let make_emb = |offset: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; config.dim];
            v[offset % config.dim] = 1.0;
            v[(offset + 1) % config.dim] = 0.5;
            neuroaxis_core::l2_normalize(&v)
        };
        let cat = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                make_emb(12),
                None,
                0,
            )
            .unwrap();
        let chased = mem
            .insert_concept(
                SemanticCategory::Action,
                PartOfSpeech::Verb,
                None,
                make_emb(24),
                None,
                0,
            )
            .unwrap();
        let bird = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                make_emb(36),
                None,
                0,
            )
            .unwrap();
        for (w, cid) in [("cat", cat), ("chased", chased), ("bird", bird)] {
            mem.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
        }

        let dim = config.dim;
        let mut eng_a = CognitiveEngine::new(model.clone(), mem.clone(), config.clone(), device.clone());
        let mut eng_b = CognitiveEngine::new(model, mem, config, device);

        eng_a
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "cat chased bird".to_string(),
            })
            .expect("cat chased bird step succeeds");
        eng_b
            .step(SensoryInput::Utterance {
                lang: en,
                text: "bird chased cat".to_string(),
            })
            .expect("bird chased cat step succeeds");

        let sa = eng_a.cached_slots_flat();
        let sb = eng_b.cached_slots_flat();
        assert!(!sa.is_empty() && sa.iter().all(|v| v.is_finite()));
        assert!(!sb.is_empty() && sb.iter().all(|v| v.is_finite()));
        let l2 = l2_distance(sa, sb);
        let cos = cosine_similarity(sa, sb);
        let fast_l2 = l2_distance(&sa[..dim], &sb[..dim]);
        let fast_cos = cosine_similarity(&sa[..dim], &sb[..dim]);
        assert!(
            l2 > 0.5 && cos < 0.9995 && fast_l2 > 0.25 && fast_cos < 0.999,
            "expected swapped agent/patient roles to yield distinct workspace slot states: l2={l2:.4}, cos={cos:.5}, fast_l2={fast_l2:.4}, fast_cos={fast_cos:.5}"
        );
    }

    #[test]
    fn live_motor_command_conditions_workspace_prediction_and_clears_after_step() {
        let device = Device::flex();
        device.seed(404);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let mut eng_a = CognitiveEngine::new(model.clone(), mem.clone(), config.clone(), device.clone());
        let mut eng_b = CognitiveEngine::new(model, mem, config.clone(), device);

        let cmd_approach = MotorCommand {
            epoch: 1,
            kind: neuroaxis_core::MotorActionKind::Approach,
            target_concept: None,
            target_label: None,
            axes: [1.0, 0.0, 0.0],
            intensity: 0.9,
            reason: "approach".to_string(),
        };
        let cmd_orient = MotorCommand {
            epoch: 1,
            kind: neuroaxis_core::MotorActionKind::OrientFocus,
            target_concept: None,
            target_label: None,
            axes: [0.0, -1.0, 0.2],
            intensity: 0.9,
            reason: "orient".to_string(),
        };

        eng_a.record_motor_command(&cmd_approach);
        eng_b.record_motor_command(&cmd_orient);
        assert!(eng_a.pending_action_cond().is_some());
        assert!(eng_b.pending_action_cond().is_some());

        let vis = neuroaxis_core::deterministic_unit_vec(909, config.dim);
        eng_a
            .step(SensoryInput::VisualPrototype {
                embedding: vis.clone(),
                label_hint: Some((en.clone(), "target".to_string())),
            })
            .expect("eng_a step succeeds");
        eng_b
            .step(SensoryInput::VisualPrototype {
                embedding: vis,
                label_hint: Some((en, "target".to_string())),
            })
            .expect("eng_b step succeeds");

        assert!(
            eng_a.pending_action_cond().is_none(),
            "pending_action_cond must clear after step"
        );
        assert!(
            eng_b.pending_action_cond().is_none(),
            "pending_action_cond must clear after step"
        );
        let slot_diff = l2_distance(eng_a.cached_slots_flat(), eng_b.cached_slots_flat());
        let pred_diff = l2_distance(&eng_a.cached_prev_pred, &eng_b.cached_prev_pred);
        assert!(
            slot_diff > 1e-4 && pred_diff > 1e-4,
            "expected live MotorCommand action_cond to modulate workspace slots & prediction: slot_diff={slot_diff}, pred_diff={pred_diff}"
        );
    }

    #[test]
    fn working_activation_decay_is_tick_rate_invariant() {
        let device = Device::flex();
        device.seed(601);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();
        let dog_id = mem
            .induce_anchor_noun(
                "dog",
                en.clone(),
                &neuroaxis_core::deterministic_unit_vec(71, config.dim),
                0,
            )
            .unwrap();

        let mut eng_fast = CognitiveEngine::new(model.clone(), mem.clone(), config.clone(), device.clone());
        let mut eng_slow = CognitiveEngine::new(model, mem, config, device);
        eng_fast.set_clock_unix_secs(1_700_000_000);
        eng_slow.set_clock_unix_secs(1_700_000_000);

        eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "dog".to_string(),
                },
                1.0,
            )
            .unwrap();
        eng_slow
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en,
                    text: "dog".to_string(),
                },
                1.0,
            )
            .unwrap();

        // Both advance identically by 2.0 seconds total: 10 ticks @ 0.2s vs 2 ticks @ 1.0s.
        for _ in 0..10 {
            eng_fast.step_with_dt(SensoryInput::Idle, 0.2).unwrap();
        }
        for _ in 0..2 {
            eng_slow.step_with_dt(SensoryInput::Idle, 1.0).unwrap();
        }

        let w_fast = eng_fast.working_activations.get(&dog_id).copied().unwrap_or(0.0);
        let w_slow = eng_slow.working_activations.get(&dog_id).copied().unwrap_or(0.0);
        assert!(
            w_fast > 0.35 && w_slow > 0.35 && (w_fast - w_slow).abs() < 1e-3,
            "expected tick-rate invariant exponential decay: w_fast={w_fast:.5}, w_slow={w_slow:.5}"
        );
    }

    #[test]
    fn engine_detects_simulated_restart_gap_and_tracks_subjective_density() {
        let device = Device::flex();
        device.seed(602);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();
        let t0: u64 = 1_700_000_000;

        let mut eng1 = CognitiveEngine::new(model.clone(), mem, config.clone(), device.clone());
        eng1.set_clock_unix_secs(t0);
        let t1 = eng1
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "she walked toward valdris".to_string(),
            })
            .expect("first utterance succeeds");
        assert_eq!(t1.timestamp_unix_secs, t0);
        assert_eq!(eng1.memory().last_observed_unix_secs(), t0);

        let restarted_mem = eng1.memory().clone();
        let mut eng2 = CognitiveEngine::new(model, restarted_mem, config, device);
        // Simulate daemon restart 8 hours later.
        eng2.set_clock_unix_secs(t0 + 28_800);
        assert!(
            eng2.last_restart_gap_secs() >= 28_000.0,
            "expected restart gap detection >= 28000s, got {}",
            eng2.last_restart_gap_secs()
        );

        let tel_wake = eng2
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "valdris glows near zaltar".to_string(),
            })
            .expect("post-restart utterance succeeds");
        assert!(
            tel_wake.elapsed_dt_secs >= 28_000.0,
            "expected elapsed_dt_secs >= 28000s, got {}",
            tel_wake.elapsed_dt_secs
        );
        assert_eq!(tel_wake.timestamp_unix_secs, t0 + 28_800);
        assert!(eng2.last_time_frame().is_some());

        // Dense novel utterance right after (dt = 1s) raises subjective_time_density,
        // and subsequent calm Idle ticks smoothly decay it back down.
        let dense_tel = eng2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en,
                    text: "kestrel flew over brambleton".to_string(),
                },
                1.0,
            )
            .expect("novel dense utterance succeeds");
        let peak_density = dense_tel.subjective_time_density;
        assert!(peak_density > 0.05, "expected positive density on novel tick, got {peak_density}");

        let mut calm_density = peak_density;
        for _ in 0..8 {
            let idle_tel = eng2.step_with_dt(SensoryInput::Idle, 1.0).expect("idle tick");
            calm_density = idle_tel.subjective_time_density;
        }
        assert!(
            calm_density < peak_density * 0.75,
            "expected subjective_time_density to decay during Idle: peak={peak_density}, calm={calm_density}"
        );
    }

    #[test]
    fn live_horizon_query_returns_finite_predictions_across_dt() {
        let device = Device::flex();
        device.seed(603);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        engine.set_clock_unix_secs(1_700_000_000);
        engine
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: LanguageTag::en(),
                    text: "ocean tides rise".to_string(),
                },
                1.0,
            )
            .expect("initial utterance succeeds");

        for horizon in [1.0f32, 4.0, 16.0] {
            let (pred, disp) = engine
                .predict_at_horizon_secs(horizon)
                .expect("horizon prediction succeeds");
            assert_eq!(pred.len(), 32);
            assert!(pred.iter().all(|v| v.is_finite()));
            assert!(l2_norm(&pred) > 0.99);
            assert!(disp.is_finite() && (0.0..=2.0).contains(&disp));
        }
    }

    #[test]
    fn engine_per_modality_vram_resolves_visual_and_audio_frames_without_hub_interference() {
        let device = Device::flex();
        device.seed(611);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();
        let beacon = mem
            .induce_anchor_noun(
                "beacon",
                en.clone(),
                &neuroaxis_core::deterministic_unit_vec(799, config.dim),
                0,
            )
            .unwrap();

        let v_vis = neuroaxis_core::deterministic_unit_vec(711, config.dim);
        let v_aud = neuroaxis_core::deterministic_unit_vec(712, config.dim);
        for i in 0..50u64 {
            let j = neuroaxis_core::deterministic_unit_vec(9000 + i, config.dim);
            let close = blend_unit_vecs(&[(&v_vis, 0.95), (&j, 0.05)], config.dim);
            mem.induce_anchor_noun(&format!("hub_{i}"), en.clone(), &close, 0)
                .unwrap();
        }

        let mut engine = CognitiveEngine::new(model, mem, config.clone(), device)
            .with_sleep_config(SleepConfig {
                idle_trigger_streak: 2,
                sleep_interval_ticks: 4,
                ..Default::default()
            });

        let tel_v = engine
            .step(SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::vision(),
                embedding: v_vis.clone(),
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: Some("vis_frame".to_string()),
                is_imagination: false,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            }))
            .expect("vision frame succeeds");
        let cid_vis = tel_v.active_concepts[0].0;

        let tel_a = engine
            .step(SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::audio(),
                embedding: v_aud.clone(),
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: Some("aud_frame".to_string()),
                is_imagination: false,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            }))
            .expect("audio frame succeeds");
        let cid_aud = tel_a.active_concepts[0].0;

        let mods = engine.vram_index().indexed_modalities();
        assert!(mods.contains(&ModalityId::vision()));
        assert!(mods.contains(&ModalityId::audio()));

        let vis_hits = engine
            .search_modality_vram(&ModalityId::vision(), &v_vis, 2, 0.5)
            .expect("vis vram lookup");
        assert_eq!(vis_hits.first().map(|h| h.0), Some(cid_vis));
        let aud_hits = engine
            .search_modality_vram(&ModalityId::audio(), &v_aud, 2, 0.5)
            .expect("aud vram lookup");
        assert_eq!(aud_hits.first().map(|h| h.0), Some(cid_aud));

        // Sleep unification migrates the vision prototype onto `beacon` cleanly on GPU too.
        assert!(engine.teach_identity(beacon, cid_vis));
        for _ in 0..3 {
            engine.step(SensoryInput::Idle).expect("sleep idle tick");
        }
        let post_unify = engine
            .search_modality_vram(&ModalityId::vision(), &v_vis, 2, 0.5)
            .expect("post-unify vis vram lookup");
        assert_eq!(post_unify.first().map(|h| h.0), Some(beacon));
    }

    fn max_abs_slice_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn assert_engine_parity(
        label: &str,
        a: &CognitiveEngine,
        b: &CognitiveEngine,
        ta: &EpochTelemetry,
        tb: &EpochTelemetry,
    ) {
        let slot_d = max_abs_slice_diff(a.cached_slots_flat(), b.cached_slots_flat());
        let ws_d = max_abs_slice_diff(a.workspace_summary(), b.workspace_summary());
        let ctx_d = max_abs_slice_diff(a.context_state(), b.context_state());
        let surp_d = (ta.prediction_surprise - tb.prediction_surprise).abs();
        let fe_d = (ta.free_energy - tb.free_energy).abs();
        let disp_d = (ta.epistemic_dispersion - tb.epistemic_dispersion).abs();
        let pol_d = ta
            .policy_probs
            .iter()
            .zip(tb.policy_probs.iter())
            .map(|((ka, pa), (kb, pb))| {
                assert_eq!(ka, kb, "{label}: policy order diverged");
                (pa - pb).abs()
            })
            .fold(0.0f32, f32::max);
        let worst = [slot_d, ws_d, ctx_d, surp_d, fe_d, disp_d, pol_d]
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-4,
            "{label}: host fast-path parity delta {worst:.6} >= 1e-4 (slots={slot_d:.6}, ws={ws_d:.6}, ctx={ctx_d:.6}, surp={surp_d:.6}, fe={fe_d:.6}, disp={disp_d:.6}, pol={pol_d:.6})"
        );
    }

    #[test]
    fn host_fast_path_matches_device_step_and_survives_sleep_and_toggle() {
        let device = Device::flex();
        device.seed(619);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(config.dim), &device);
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(config.dim), &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let cat = mem
            .induce_anchor_noun("cat", en.clone(), &neuroaxis_core::deterministic_unit_vec(11, config.dim), 0)
            .unwrap();
        let bird = mem
            .induce_anchor_noun("bird", en.clone(), &neuroaxis_core::deterministic_unit_vec(12, config.dim), 0)
            .unwrap();
        let ocean = mem.lookup_lexeme(&en, "ocean").unwrap()[0].0;
        let rain = mem
            .induce_anchor_noun("rain", en.clone(), &neuroaxis_core::deterministic_unit_vec(13, config.dim), 0)
            .unwrap();
        mem.learn_definitional_relation(cat, SemanticRelationKind::Causes, rain, 0.4, 0);
        mem.learn_definitional_relation(rain, SemanticRelationKind::Causes, ocean, 0.4, 0);
        let _ = bird;

        let sleep_cfg = SleepConfig {
            idle_trigger_streak: 2,
            sleep_interval_ticks: 4,
            ..Default::default()
        };
        let mut eng_ref = CognitiveEngine::new(model.clone(), mem.clone(), config.clone(), device.clone())
            .with_rim_bank(rim.clone())
            .with_policy(policy.clone())
            .with_sleep_config(sleep_cfg.clone());
        let mut eng_fast = CognitiveEngine::new(model, mem, config.clone(), device)
            .with_rim_bank(rim)
            .with_policy(policy)
            .with_sleep_config(sleep_cfg)
            .with_host_fast_path(true);

        eng_ref.set_clock_unix_secs(1_700_000_000);
        eng_fast.set_clock_unix_secs(1_700_000_000);
        assert!(!eng_ref.host_fast_path_enabled());
        assert!(eng_fast.host_fast_path_enabled());

        // 1. Multi-entity utterance step.
        let r1 = eng_ref
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "cat near bird".to_string(),
                },
                1.0,
            )
            .unwrap();
        let f1 = eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "cat near bird".to_string(),
                },
                1.0,
            )
            .unwrap();
        assert_engine_parity("step1_utterance", &eng_ref, &eng_fast, &r1, &f1);

        // 2. Perceptual frame step.
        let vis_frame = SensoryFrame {
            modality: ModalityId::vision(),
            embedding: neuroaxis_core::deterministic_unit_vec(55, config.dim),
            raw_features: None,
            text: None,
            salience: 1.0,
            source_summary: Some("vis_test".to_string()),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        };
        let r2 = eng_ref
            .step_with_dt(SensoryInput::PerceptualFrame(vis_frame.clone()), 1.0)
            .unwrap();
        let f2 = eng_fast
            .step_with_dt(SensoryInput::PerceptualFrame(vis_frame), 1.0)
            .unwrap();
        assert_engine_parity("step2_perceptual", &eng_ref, &eng_fast, &r2, &f2);

        // 3. Delayed utterance with live dt_proj (> 1.05s).
        let r3 = eng_ref
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "ocean storm".to_string(),
                },
                4.0,
            )
            .unwrap();
        let f3 = eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "ocean storm".to_string(),
                },
                4.0,
            )
            .unwrap();
        assert_engine_parity("step3_delayed", &eng_ref, &eng_fast, &r3, &f3);

        // 4. Motor-conditioned visual step.
        let cmd = MotorCommand {
            epoch: 4,
            kind: neuroaxis_core::MotorActionKind::Approach,
            target_concept: Some(cat),
            target_label: Some("cat".to_string()),
            axes: [0.8, -0.2, 0.1],
            intensity: 0.9,
            reason: "approach cat".to_string(),
        };
        eng_ref.record_motor_command(&cmd);
        eng_fast.record_motor_command(&cmd);
        let vis_proto = neuroaxis_core::deterministic_unit_vec(66, config.dim);
        let r4 = eng_ref
            .step_with_dt(
                SensoryInput::VisualPrototype {
                    embedding: vis_proto.clone(),
                    label_hint: Some((en.clone(), "cat".to_string())),
                },
                1.0,
            )
            .unwrap();
        let f4 = eng_fast
            .step_with_dt(
                SensoryInput::VisualPrototype {
                    embedding: vis_proto,
                    label_hint: Some((en.clone(), "cat".to_string())),
                },
                1.0,
            )
            .unwrap();
        assert_engine_parity("step4_motor", &eng_ref, &eng_fast, &r4, &f4);

        // 5. Sleep consolidation & retention gate cycle.
        for i in 0..3 {
            let rs = eng_ref.step_with_dt(SensoryInput::Idle, 1.0).unwrap();
            let fs = eng_fast.step_with_dt(SensoryInput::Idle, 1.0).unwrap();
            assert_engine_parity(&format!("sleep_idle_{i}"), &eng_ref, &eng_fast, &rs, &fs);
        }

        // 6. Post-sleep utterance + multi-horizon forecast + multi-hop reasoning parity.
        let r5 = eng_ref
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "cat rain".to_string(),
                },
                2.0,
            )
            .unwrap();
        let f5 = eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "cat rain".to_string(),
                },
                2.0,
            )
            .unwrap();
        assert_engine_parity("step6_post_sleep", &eng_ref, &eng_fast, &r5, &f5);

        let (hp_ref, hd_ref) = eng_ref.predict_at_horizon_secs(8.0).unwrap();
        let (hp_fast, hd_fast) = eng_fast.predict_at_horizon_secs(8.0).unwrap();
        assert!(max_abs_slice_diff(&hp_ref, &hp_fast) < 1e-4);
        assert!((hd_ref - hd_fast).abs() < 1e-4);

        let tr_ref = eng_ref.reason_multi_hop(cat, 2);
        let tr_fast = eng_fast.reason_multi_hop(cat, 2);
        assert_eq!(tr_ref.reasoning_chain, tr_fast.reasoning_chain);
        assert!(max_abs_slice_diff(&tr_ref.hop_cosines, &tr_fast.hop_cosines) < 1e-4);

        // 7. Live toggle off -> step -> on -> step keeps full parity.
        eng_fast.set_host_fast_path(false);
        assert!(!eng_fast.host_fast_path_enabled());
        let r6 = eng_ref
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "ocean rain".to_string(),
                },
                1.0,
            )
            .unwrap();
        let f6 = eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "ocean rain".to_string(),
                },
                1.0,
            )
            .unwrap();
        assert_engine_parity("step7_toggled_off", &eng_ref, &eng_fast, &r6, &f6);

        eng_fast.set_host_fast_path(true);
        assert!(eng_fast.host_fast_path_enabled());
        let r7 = eng_ref
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "bird".to_string(),
                },
                1.0,
            )
            .unwrap();
        let f7 = eng_fast
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en,
                    text: "bird".to_string(),
                },
                1.0,
            )
            .unwrap();
        assert_engine_parity("step8_toggled_on", &eng_ref, &eng_fast, &r7, &f7);

        let probe_diff = eng_ref.measure_host_fast_path_max_diff().expect("probe diff");
        assert!(probe_diff < 1e-4, "probe_diff={probe_diff}");
    }

    #[test]
    fn noise_and_closed_class_tokens_do_not_induce_provisional_concepts() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();

        let tel = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked then 1600 river".to_string(),
            })
            .expect("utterance succeeds");

        assert!(
            !tel.actions.iter().any(|a| match a {
                CognitiveAction::InduceConcept { surface, .. } => surface == "then",
                _ => false,
            }),
            "must not induce concept for 'then': actions={:?}",
            tel.actions
        );
        assert!(
            engine.memory().resolve_lexeme(&en, "then").is_empty(),
            "'then' must not enter lexicon"
        );

        // Noise tokens may enter quarantine (so sleep can expire them) but never recall.
        if let Some(&(noise_cid, _)) = engine.memory().resolve_lexeme(&en, "1600").first() {
            assert!(
                engine.memory().is_quarantined_or_provisional(noise_cid),
                "'1600' must stay quarantined/provisional"
            );
            assert!(
                !tel.recalled_associations.iter().any(|(c, _, _)| *c == noise_cid),
                "quarantined noise must not appear in recall: {:?}",
                tel.recalled_associations
            );
        }
    }

    #[test]
    fn corpus_fission_requires_stricter_corroboration_than_human_direct() {
        let device = Device::flex();
        device.seed(81);
        let config = WorkspaceConfig {
            dim: neuroaxis_core::DEFAULT_CONCEPT_DIM,
            ..WorkspaceConfig::default()
        };
        let dim = config.dim;
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = AssociativeMemory::new(dim);
        let pt = LanguageTag::pt();

        let make_block = |offset: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; dim];
            for slot in v.iter_mut().skip(offset).take(64) {
                *slot = 1.0;
            }
            neuroaxis_core::l2_normalize(&v)
        };
        let ctx_bench = make_block(0);
        let ctx_money = make_block(96);

        for (w, pos, cat) in [
            ("o", PartOfSpeech::Determiner, SemanticCategory::Abstract),
            ("e", PartOfSpeech::Conjunction, SemanticCategory::Abstract),
            ("no", PartOfSpeech::Preposition, SemanticCategory::SpatialRelation),
            ("do", PartOfSpeech::Preposition, SemanticCategory::Abstract),
            ("com", PartOfSpeech::Preposition, SemanticCategory::Abstract),
            ("eu", PartOfSpeech::Pronoun, SemanticCategory::LivingBeing),
        ] {
            let cid = mem
                .insert_concept(cat, pos, Some(format!("PT {pos:?}")), make_block(240), None, 0)
                .unwrap();
            mem.bind_lexeme_hebbian(w, pt.clone(), cid, 0.96);
        }

        let c_bench = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("assento de madeira".to_string()),
                ctx_bench,
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("banco", pt.clone(), c_bench, 0.90);

        for w in [
            "dinheiro", "conta", "juros", "cofre", "saldo", "credito", "emprestimo", "agencia",
            "taxa", "cheque",
        ] {
            let cid = mem
                .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, None, ctx_money.clone(), None, 0)
                .unwrap();
            mem.bind_lexeme_hebbian(w, pt.clone(), cid, 0.92);
        }

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        // Distinct money-word pairs per utterance so no single banco<->word Hebbian edge is
        // reinforced past the direct-synapse guard before corroboration completes.
        for txt in ["o banco com dinheiro e conta", "juros no banco e cofre"] {
            engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: pt.clone(),
                        text: txt.to_string(),
                    },
                    RelationSource::Corpus,
                )
                .unwrap();
        }
        assert_eq!(
            engine.memory().all_senses_for(&pt, "banco").len(),
            1,
            "2 Corpus sightings must not split noun sense yet"
        );

        // Uncorroborated Corpus verb POS clash must NOT split immediately.
        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: pt.clone(),
                    text: "eu banco saldo e credito".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        assert_eq!(
            engine.memory().all_senses_for(&pt, "banco").len(),
            1,
            "Corpus POS clash must not split on a single sighting"
        );

        // Two more consistent Corpus sightings reach threshold 4 and split cleanly.
        for txt in ["emprestimo do banco e agencia", "o banco com taxa e cheque"] {
            engine
                .step_with_source(
                    SensoryInput::Utterance {
                        lang: pt.clone(),
                        text: txt.to_string(),
                    },
                    RelationSource::Corpus,
                )
                .unwrap();
        }
        assert_eq!(
            engine.memory().all_senses_for(&pt, "banco").len(),
            2,
            "4 corroborated orthogonal Corpus sightings should split sense: {:?}",
            engine.memory().all_senses_for(&pt, "banco")
        );
    }

    #[test]
    fn temporal_qa_finds_episode_recorded_under_alternate_sense() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let dim = config.dim;
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        let kitchen = mem.resolve_lexeme(&en, "kitchen")[0].0;
        let orth = mem.concept_embedding(kitchen).unwrap().to_vec();
        let forest_alt = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                Some("alternate forest sense".to_string()),
                orth,
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("forest", en.clone(), forest_alt, 0.90);
        mem.add_synapse(forest_alt, kitchen, 0.90);

        let mut engine = CognitiveEngine::new(model, mem, config, device);

        engine
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "the traveler walked".to_string(),
                },
                1.0,
            )
            .unwrap();
        let ep_forest = engine
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "kitchen forest".to_string(),
                },
                1.0,
            )
            .unwrap();
        assert!(
            ep_forest.active_concepts.iter().any(|&(c, _, _)| c == forest_alt),
            "expected contextual disambiguation to record alternate sense {forest_alt:?}, got {:?}",
            ep_forest.active_concepts
        );

        let qa = engine
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en,
                    text: "What happened before forest?".to_string(),
                },
                1.0,
            )
            .unwrap();
        let summary = qa
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.as_str()),
                _ => None,
            })
            .expect("expected EmitConceptualResponse");
        assert!(
            summary.contains("traveler") || summary.contains("walked"),
            "expected temporal Q&A across alternate sense to recall preceding 'traveler walked', got: {summary}"
        );
    }

    #[test]
    fn corpus_inductions_are_quarantined_while_chat_inductions_are_trusted() {
        let device = Device::flex();
        let config = WorkspaceConfig::default();
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let mut engine = CognitiveEngine::new(model, mem, config, device);
        let en = LanguageTag::en();

        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked toward zentrixville".to_string(),
                },
                RelationSource::Corpus,
            )
            .unwrap();
        let corpus_cid = engine
            .memory()
            .resolve_lexeme(&en, "zentrixville")
            .first()
            .map(|&(c, _)| c)
            .expect("corpus word induced");
        assert!(engine.memory().is_quarantined(corpus_cid), "corpus induction must be quarantined");
        let doc_before = engine.memory().document_seq();
        engine.end_document_boundary();
        assert_eq!(engine.memory().document_seq(), doc_before + 1);

        engine
            .step_with_source(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "she walked toward morvathia".to_string(),
                },
                RelationSource::HumanDirect,
            )
            .unwrap();
        let chat_cid = engine
            .memory()
            .resolve_lexeme(&en, "morvathia")
            .first()
            .map(|&(c, _)| c)
            .expect("chat word induced");
        assert!(!engine.memory().is_quarantined(chat_cid), "chat induction stays trusted");
    }

    #[test]
    fn m40_live_nmi_compile_hot_swap_and_pivot_binding() {
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim: 32,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = neuroaxis_memory::seed_english_lexicon(cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, cfg.clone(), device);

        // 1. Live NMI handling + S2 demonstration recording -> sleep S2->S1 compile.
        let nmi = NmiSignal {
            reason: NmiReason::PainSpike,
            severity: 0.9,
            skill_id: SkillId::new("autonomic_guard"),
            tick: 100,
            detail: "unit_test_pain_spike".to_string(),
        };
        engine.handle_s1_nmi(&nmi);
        assert_eq!(engine.s1_nmi_handled_count(), 1);
        assert!(!engine.s2_demos().is_empty());
        for i in 0..16 {
            let mut obs = S1Observation::default();
            obs.sensor_channels[0] = if i % 2 == 0 { 0.85 } else { 0.15 };
            engine.record_s2_demonstration(obs, if i % 2 == 0 { 0 } else { 1 }, [0.0, 0.0, 0.0]);
        }
        let compiled = engine
            .compile_s1_skill_if_ready(SkillId::new("m40_test_skill"), 12, 0.70)
            .expect("compile s1 skill");
        assert!(compiled.is_some(), "expected S2->S1 skill compilation to succeed");

        // 2. Live hot_swap_encoder + AcousticDetailBank re-keying.
        let beach_cid = engine
            .memory()
            .resolve_lexeme(&LanguageTag::en(), "beach")
            .first()
            .map(|&(c, _)| c)
            .expect("beach concept");
        let beach_emb = engine
            .memory()
            .concept_embedding(beach_cid)
            .expect("beach emb")
            .to_vec();
        engine.record_acoustic_detail(AcousticDetailEntry {
            semantic_key: beach_emb.clone(),
            concept_id: Some(beach_cid),
            sample_rate: 16_000,
            is_stereo: false,
            azimuth_est: 0.0,
            fine_log_mel: vec![0.1; 24 * 16],
            pcm_snippet: vec![0.0; 128],
            speaker_embedding: None,
            epoch: 1,
        });
        let mut anchors = Vec::new();
        for (i, &cid) in engine.memory().concept_order().iter().take(12).enumerate() {
            if let Some(emb) = engine.memory().concept_embedding(cid) {
                let mut src = vec![0.0f32; 16];
                for j in 0..16 {
                    src[j] = emb[(j + i) % cfg.dim] + 0.05 * ((i + j) as f32).sin();
                }
                anchors.push(AnchorPair {
                    source_vec: l2_normalize(&src),
                    target_hub_vec: emb.to_vec(),
                    concept_id: Some(cid),
                });
            }
        }
        let (bridge, _migrated) = engine
            .hot_swap_encoder(ModalityId::audio(), &anchors, None)
            .expect("hot swap audio encoder");
        assert_eq!(bridge.in_dim, 16);
        assert_eq!(bridge.out_dim, cfg.dim);
        assert_eq!(engine.acoustic_detail_bank().len(), 1);

        // 3. Live LanguageSelfLearner perceptual pivot binding inside CognitiveEngine::step.
        let kl = LanguageTag::new("kl");
        let _ = engine.memory_mut().update_perceptual_embedding(
            beach_cid,
            ModalityId::vision(),
            beach_emb.clone(),
            true,
        );
        engine.sync_vram_modified_rows();
        let frame = SensoryFrame {
            modality: ModalityId::vision(),
            embedding: beach_emb.clone(),
            raw_features: None,
            text: Some((kl.clone(), "zorbak".to_string())),
            salience: 1.0,
            source_summary: Some("kl_pivot_frame".to_string()),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        };
        for _ in 0..3 {
            let _ = engine.step(SensoryInput::PerceptualFrame(frame.clone())).expect("step");
        }
        let kl_hits = engine.memory().resolve_lexeme(&kl, "zorbak");
        assert!(
            kl_hits.iter().any(|&(c, _)| c == beach_cid),
            "expected live LanguageSelfLearner pivot to bind kl:'zorbak' -> beach, got {kl_hits:?}"
        );
    }

    #[test]
    fn m106b_live_chat_bilingual_teaching_and_auto_language_comprehension() {
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim: 32,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = neuroaxis_memory::seed_english_lexicon(cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, cfg.clone(), device);
        let en = LanguageTag::en();
        let fr = LanguageTag::new("fr");
        let dim = engine.memory().dim();
        let cat_id = engine
            .memory_mut()
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                neuroaxis_core::deterministic_unit_vec(1061, dim),
                None,
                0,
            )
            .expect("insert cat");
        engine
            .memory_mut()
            .bind_lexeme_hebbian("cat", en.clone(), cat_id, 1.0);
        let feline_id = engine
            .memory_mut()
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                neuroaxis_core::deterministic_unit_vec(1062, dim),
                None,
                0,
            )
            .expect("insert feline");
        engine
            .memory_mut()
            .bind_lexeme_hebbian("feline", en.clone(), feline_id, 1.0);

        // 1. Teach French words directly inside EN-tagged chat (no `/lang` switch).
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "In French, 'félin' means feline.".to_string(),
            })
            .expect("teach felin");
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "In French, 'chat' means cat. Un chat est un félin.".to_string(),
            })
            .expect("teach chat + example");
        assert!(
            !engine.memory().resolve_lexeme(&fr, "chat").is_empty(),
            "expected 'chat' bound under fr"
        );
        assert!(
            !engine.memory().resolve_lexeme(&fr, "félin").is_empty(),
            "expected 'félin' bound under fr"
        );
        assert!(
            engine
                .construction_bank()
                .match_learned_construction("fr", "Un tigre est un félin.")
                .is_some(),
            "expected induced French construction in quarantine"
        );

        // 2. Send an unseen French sentence STILL tagged EN — must auto-detect `fr` & learn relation.
        let t_auto = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "Un tigre est un félin.".to_string(),
            })
            .expect("auto fr comprehension");
        assert!(
            t_auto.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::LearnRelation {
                    subject_surface,
                    relation: SemanticRelationKind::Hypernym,
                    target,
                    ..
                } if subject_surface == "tigre" && *target == feline_id
            )),
            "expected auto-detected fr LearnRelation(tigre, Hypernym, feline), got {:?}",
            t_auto.actions
        );
    }

    #[test]
    fn automatic_online_immersion_triggers_in_sleep_for_unseen_language() {
        let device = Device::flex();
        device.seed(41);
        let config = WorkspaceConfig {
            num_slots: 4,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mut mem = seed_english_lexicon(config.dim);
        let en = LanguageTag::en();

        let pairs = [
            ("tiger", "animal"),
            ("lion", "animal"),
            ("river", "water"),
            ("ocean", "water"),
            ("castle", "house"),
            ("forest", "nature"),
        ];
        for (subj, obj) in pairs {
            let sc = mem
                .resolve_lexeme(&en, subj)
                .first()
                .map(|&(c, _)| c)
                .unwrap_or_else(|| mem.induce_anchor_noun(subj, en.clone(), &[], 1).unwrap());
            let oc = mem
                .resolve_lexeme(&en, obj)
                .first()
                .map(|&(c, _)| c)
                .unwrap_or_else(|| mem.induce_anchor_noun(obj, en.clone(), &[], 1).unwrap());
            mem.learn_relation_with_source(
                sc,
                SemanticRelationKind::Hypernym,
                oc,
                0.92,
                1,
                RelationSource::HumanDirect,
            );
        }

        let mut engine = CognitiveEngine::new(model, mem, config, device).with_sleep_config(
            neuroaxis_memory::SleepConfig {
                idle_trigger_streak: 2,
                sleep_interval_ticks: 1,
                ..Default::default()
            },
        );
        let zz = LanguageTag::new("zz");
        assert!(engine.grammar_rules().rules_for_lang(&zz).is_empty());

        let zz_utterances = [
            "klo tiger za animal",
            "klo lion za animal",
            "klo river za water",
            "klo ocean za water",
            "klo castle za house",
            "klo forest za nature",
            "klo tiger vo klo forest",
            "klo lion vo klo forest",
            "klo river ka klo nature",
            "klo ocean ka klo water",
            "klo tiger ka klo nature",
            "klo lion ka klo water",
            "klo forest ka klo nature",
            "klo animal vo klo river",
            "klo tiger et klo river",
            "klo animal et klo nature",
        ];
        for utt in zz_utterances {
            let _ = engine
                .step(SensoryInput::Utterance {
                    lang: zz.clone(),
                    text: utt.to_string(),
                })
                .expect("zz utterance step succeeds");
        }
        assert!(
            engine.online_immersion_buffered_clauses(&zz) >= 12,
            "expected >= 12 buffered zz clauses before sleep"
        );

        for _ in 0..4 {
            let _ = engine.step(SensoryInput::Idle).expect("idle sleep step succeeds");
        }
        assert!(engine.sleep_cycles() >= 1);
        assert_eq!(
            engine.online_immersion_buffered_clauses(&zz),
            0,
            "expected sleep consolidation to drain buffered zz clauses"
        );
        assert!(
            !engine.grammar_rules().rules_for_lang(&zz).is_empty(),
            "expected automatic online immersion in sleep to induce zz grammar rules"
        );
        assert!(
            engine.grammar_rules().is_determiner(&zz, "klo"),
            "expected induced zz determiner 'klo'; zz_pivots={}, zz_rules={:?}",
            engine.language_learner().bound_pivot_count(&zz),
            engine
                .grammar_rules()
                .rules_for_lang(&zz)
                .iter()
                .map(|r| &r.kind)
                .collect::<Vec<_>>()
        );
        assert!(
            engine.grammar_rules().is_determiner(&en, "the"),
            "expected EN seeded rules to remain intact"
        );
    }

    #[test]
    fn m67_imagination_provenance_quarantine_zero_leaks_1000_epochs() {
        let device = Device::flex();
        device.seed(67);
        let cfg = WorkspaceConfig {
            dim: 64,
            num_slots: 4,
            ..Default::default()
        };

        // Step-0 baseline proof: unquarantined novel visual frame DOES leak into memory.
        let mut leak_engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            seed_english_lexicon(cfg.dim),
            cfg.clone(),
            device.clone(),
        );
        let c0 = leak_engine.memory().concept_count();
        let e0 = leak_engine.memory().episode_count();
        let novel_emb =
            deterministic_unit_vec(neuroaxis_core::stable_hash(b"m67_novel_imagined_0"), cfg.dim);
        let leak_tel = leak_engine
            .step(SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::vision(),
                embedding: novel_emb,
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: Some("unquarantined_render".to_string()),
                is_imagination: false,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            }))
            .expect("unquarantined frame step succeeds");
        assert!(!leak_tel.is_imagination);
        assert!(
            leak_engine.memory().concept_count() > c0 || leak_engine.memory().episode_count() > e0,
            "Step-0 proof expected unquarantined render to mutate concepts or episodes"
        );

        // Verification gate: 1,000-epoch idle + imagination + sleep stream yields ZERO leaks.
        let mut engine =
            CognitiveEngine::new(WorkspaceModel::new(&cfg, &device), seed_english_lexicon(cfg.dim), cfg, device);
        let rel_count = |m: &AssociativeMemory| -> usize {
            m.concept_order()
                .iter()
                .map(|&c| m.relations_for(c).len())
                .sum()
        };
        let base_concepts = engine.memory().concept_count();
        let base_synapses = engine.memory().total_synapse_count();
        let base_relations = rel_count(engine.memory());
        let base_episodes = engine.memory().episode_count();

        let mut imagination_ticks = 0usize;
        for step in 0..1000usize {
            let input = if step % 20 == 0 {
                let emb = deterministic_unit_vec(
                    neuroaxis_core::stable_hash(format!("m67_imagined_{step}").as_bytes()),
                    64,
                );
                SensoryInput::PerceptualFrame(
                    SensoryFrame {
                        modality: ModalityId::vision(),
                        embedding: emb,
                        raw_features: None,
                        text: None,
                        salience: 0.9,
                        source_summary: Some(format!("imagined_frame_{step}")),
                        is_imagination: false,
                        slots: Vec::new(),
                        slot_boxes: Vec::new(),
                    }
                    .with_imagination(true),
                )
            } else {
                SensoryInput::Idle
            };
            let tel = engine.step(input).expect("m67 step succeeds");
            if step % 20 == 0 {
                imagination_ticks += 1;
                assert!(tel.is_imagination, "expected tel.is_imagination == true on imagined tick");
                assert!(
                    tel.actions.iter().all(|a| !matches!(
                        a,
                        CognitiveAction::InducePerceptualConcept { .. }
                            | CognitiveAction::InduceConcept { .. }
                            | CognitiveAction::LearnRelation { .. }
                            | CognitiveAction::BindLexeme { .. }
                    )),
                    "imagined tick emitted a mutating action: {:?}",
                    tel.actions
                );
            } else {
                assert!(!tel.is_imagination);
            }
        }
        assert_eq!(imagination_ticks, 50);
        assert_eq!(engine.memory().concept_count(), base_concepts, "0 imagined concepts leaked");
        assert_eq!(engine.memory().total_synapse_count(), base_synapses, "0 imagined synapses leaked");
        assert_eq!(rel_count(engine.memory()), base_relations, "0 imagined relations leaked");
        assert_eq!(engine.memory().episode_count(), base_episodes, "0 imagined episodes leaked");

        // Additive serde backwards-compatibility: legacy JSON without `is_imagination` defaults false.
        let legacy_frame_json = serde_json::json!({
            "modality": ModalityId::vision(),
            "embedding": vec![0.0_f32; 4]
        });
        let decoded: SensoryFrame =
            serde_json::from_value(legacy_frame_json).expect("legacy SensoryFrame deserializes");
        assert!(!decoded.is_imagination);
    }

    #[test]
    fn m93_sound_imagination_quarantine_zero_leaks_1000_epochs() {
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim: 64,
            num_slots: 4,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            seed_english_lexicon(cfg.dim),
            cfg,
            device,
        );
        let rel_count = |m: &AssociativeMemory| -> usize {
            m.concept_order()
                .iter()
                .map(|&c| m.relations_for(c).len())
                .sum()
        };
        let base_concepts = engine.memory().concept_count();
        let base_synapses = engine.memory().total_synapse_count();
        let base_relations = rel_count(engine.memory());
        let base_episodes = engine.memory().episode_count();
        let base_detail = engine.acoustic_detail_bank().len();

        let mut imagined_ticks = 0usize;
        for step in 0..1_000usize {
            let input = if step % 20 == 0 {
                let emb = deterministic_unit_vec(93_100 + step as u64, 64);
                SensoryInput::PerceptualFrame(
                    SensoryFrame {
                        modality: ModalityId::audio(),
                        embedding: emb,
                        raw_features: Some(vec![0.01f32; 320]),
                        text: None,
                        salience: 0.9,
                        source_summary: Some(format!("sound_imagination_e{step}")),
                        is_imagination: true,
                        slots: Vec::new(),
                        slot_boxes: Vec::new(),
                    }
                    .with_imagination(true),
                )
            } else {
                SensoryInput::Idle
            };
            let tel = engine.step(input).expect("m93 quarantine step");
            if step % 20 == 0 {
                imagined_ticks += 1;
                assert!(tel.is_imagination);
                assert!(
                    tel.actions.iter().all(|a| !matches!(
                        a,
                        CognitiveAction::InducePerceptualConcept { .. }
                            | CognitiveAction::InduceConcept { .. }
                            | CognitiveAction::LearnRelation { .. }
                            | CognitiveAction::BindLexeme { .. }
                    )),
                    "imagined audio tick emitted a mutating action: {:?}",
                    tel.actions
                );
            } else {
                assert!(!tel.is_imagination);
            }
        }
        assert_eq!(imagined_ticks, 50);
        assert_eq!(engine.memory().concept_count(), base_concepts, "0 imagined audio concepts leaked");
        assert_eq!(engine.memory().total_synapse_count(), base_synapses, "0 imagined audio synapses leaked");
        assert_eq!(rel_count(engine.memory()), base_relations, "0 imagined audio relations leaked");
        assert_eq!(engine.memory().episode_count(), base_episodes, "0 imagined audio episodes leaked");
        assert_eq!(engine.acoustic_detail_bank().len(), base_detail, "0 imagined entries in AcousticDetailBank");
    }

    #[test]
    fn m113_mental_sketchpad_1000_epoch_soak_zero_memory_and_weight_leaks() {
        use crate::multimodal_monitor::{
            MentalSketchOutcome, MultimodalCandidateScore, MultimodalMonitorDecision,
            SketchModality,
        };

        let device = Device::flex();
        device.seed(113);
        let cfg = WorkspaceConfig {
            dim: 64,
            num_slots: 4,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            seed_english_lexicon(cfg.dim),
            cfg.clone(),
            device,
        );
        let rel_count = |m: &AssociativeMemory| -> usize {
            m.concept_order()
                .iter()
                .map(|&c| m.relations_for(c).len())
                .sum()
        };
        let base_concepts = engine.memory().concept_count();
        let base_synapses = engine.memory().total_synapse_count();
        let base_relations = rel_count(engine.memory());
        let base_episodes = engine.memory().episode_count();
        let base_detail = engine.acoustic_detail_bank().len();
        let base_target_z = engine
            .memory()
            .concept_embedding(engine.memory().concept_order()[0])
            .expect("target concept emb")
            .to_vec();

        let mut sketch_ticks = 0usize;
        let mut rollout_decodes = 0usize;
        for step in 0..1000usize {
            let turn_id = (step / 20) as u64 + 1;
            let input = if step % 20 == 0 {
                let modality = if (step / 20) % 2 == 0 {
                    SketchModality::Visual
                } else {
                    SketchModality::Audio
                };
                let emb = deterministic_unit_vec(
                    neuroaxis_core::stable_hash(format!("m113_sketch_{step}").as_bytes()),
                    cfg.dim,
                );
                let out = engine.trigger_read_only_mental_sketch(
                    turn_id,
                    modality,
                    0.78,
                    false,
                    &base_target_z,
                    || MultimodalMonitorDecision {
                        winner: Some((
                            (vec![0.1, 0.7, 0.3], emb.clone()),
                            MultimodalCandidateScore {
                                index: 0,
                                seed: step as u64,
                                cycle_cosine: 0.84,
                                signal_quality_ok: true,
                                rejected_reason: None,
                            },
                        )),
                        scores: Vec::new(),
                        candidates_evaluated: 1,
                        rejected: false,
                        elapsed_ms: 0.5,
                    },
                );
                match out {
                    MentalSketchOutcome::Recalled { frame, hits, .. } => {
                        assert!(frame.is_imagination, "sketch frame must stay M67 quarantined");
                        assert!(!hits.is_empty(), "read-only recall must return hits");
                        SensoryInput::PerceptualFrame(frame)
                    }
                    other => panic!("expected Recalled on step {step}, got {other:?}"),
                }
            } else if step % 20 == 5 {
                // Inside latent rollout: must block with ZERO decode calls.
                let out = engine.trigger_read_only_mental_sketch(
                    turn_id + 10_000,
                    SketchModality::Visual,
                    0.95,
                    true,
                    &base_target_z,
                    || {
                        rollout_decodes += 1;
                        panic!("rollout sketch must never invoke decoder");
                    },
                );
                assert!(matches!(out, MentalSketchOutcome::BlockedInLatentRollout));
                SensoryInput::Idle
            } else if step % 20 == 10 {
                // Same-turn cooldown: at most 1 sketch per turn.
                let out = engine.trigger_read_only_mental_sketch(
                    turn_id,
                    SketchModality::Audio,
                    0.95,
                    false,
                    &base_target_z,
                    || panic!("same-turn cooldown must block second sketch"),
                );
                assert!(matches!(out, MentalSketchOutcome::SkippedCooldown));
                SensoryInput::Idle
            } else {
                SensoryInput::Idle
            };

            let tel = engine.step(input).expect("m113 soak step");
            if step % 20 == 0 {
                sketch_ticks += 1;
                assert!(tel.is_imagination);
                assert!(
                    tel.actions.iter().all(|a| !matches!(
                        a,
                        CognitiveAction::InducePerceptualConcept { .. }
                            | CognitiveAction::InduceConcept { .. }
                            | CognitiveAction::LearnRelation { .. }
                            | CognitiveAction::BindLexeme { .. }
                    )),
                    "sketched tick emitted a mutating action: {:?}",
                    tel.actions
                );
            } else {
                assert!(!tel.is_imagination);
            }
        }
        assert_eq!(sketch_ticks, 50);
        assert_eq!(rollout_decodes, 0);
        assert_eq!(engine.mental_sketchpad().stats().accepted, 50);
        assert_eq!(engine.mental_sketchpad().stats().blocked_rollout, 50);
        assert_eq!(engine.mental_sketchpad().stats().skipped_cooldown, 50);
        assert_eq!(engine.memory().concept_count(), base_concepts, "0 sketched concepts leaked");
        assert_eq!(engine.memory().total_synapse_count(), base_synapses, "0 sketched synapses leaked");
        assert_eq!(rel_count(engine.memory()), base_relations, "0 sketched relations leaked");
        assert_eq!(engine.memory().episode_count(), base_episodes, "0 sketched episodes leaked");
        assert_eq!(engine.acoustic_detail_bank().len(), base_detail, "0 sketched entries in AcousticDetailBank");
    }

    #[test]
    fn m123_7_deliberative_mental_sketch_respects_output_router_rollout_block_and_zero_leaks() {
        use crate::multimodal_monitor::{
            MentalSketchOutcome, MultimodalCandidateScore, MultimodalMonitorDecision,
            SketchModality,
        };
        use crate::output_router::{HostOutputRouterCache, OutputRouterConfig, OutputRouterModule};

        let device = Device::flex();
        device.seed(1237);
        let cfg = WorkspaceConfig {
            dim: 32,
            num_slots: 4,
            ..Default::default()
        };
        let mut engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            seed_english_lexicon(cfg.dim),
            cfg.clone(),
            device.clone(),
        );
        let target_z = engine
            .memory()
            .concept_embedding(engine.memory().concept_order()[0])
            .expect("target concept emb")
            .to_vec();

        // 1. Without router or matching non-text episodes, no sketch fires.
        assert!(engine
            .select_deliberative_sketch_modality(0.80, false, &target_z)
            .is_none());

        // 2. Matching visual episode triggers Visual fallback when router is absent.
        let base_concepts = engine.memory().concept_count();
        let base_synapses = engine.memory().total_synapse_count();
        let c0 = engine.memory().concept_order()[0];
        engine.memory_mut().store_episodic_trace_with_affect(
            target_z.clone(),
            vec![(c0, 1.0)],
            0.5,
            1,
            vec![ModalityId::vision()],
            0,
            0.0,
            0.0,
        );
        let base_episodes = engine.memory().episode_count();

        assert_eq!(
            engine.select_deliberative_sketch_modality(0.80, false, &target_z),
            Some(SketchModality::Visual)
        );
        // Hard blocks: rollout, low uncertainty, zero vector.
        assert!(engine
            .select_deliberative_sketch_modality(0.80, true, &target_z)
            .is_none());
        assert!(engine
            .select_deliberative_sketch_modality(0.10, false, &target_z)
            .is_none());
        assert!(engine
            .select_deliberative_sketch_modality(0.80, false, &vec![0.0; cfg.dim])
            .is_none());

        // 3. Router with strong Silent bias suppresses visual fallback.
        let r_cfg = OutputRouterConfig::for_dim(cfg.dim);
        let silent_mod = OutputRouterModule::new(&r_cfg, &device);
        let mut silent_cache =
            HostOutputRouterCache::from_module(&silent_mod, r_cfg.clone()).expect("cache");
        let mut silent_bias = [0.0_f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        silent_bias[DecoderChannelKind::Silent.index()] = 12.0;
        let head_b_val = silent_cache.head_b_mut_for_test();
        head_b_val.copy_from_slice(&silent_bias);
        engine.set_output_router(Some(silent_cache));
        assert!(engine
            .select_deliberative_sketch_modality(0.80, false, &target_z)
            .is_none());

        // 4. Old proxy slots (ElectricalSignal, MotorActuator, AudioSpeech) do NOT trigger
        //    router-selected sketching when no matching visual/audio episodes exist.
        let mut proxy_cache =
            HostOutputRouterCache::from_module(&silent_mod, r_cfg.clone()).expect("proxy cache");
        let mut proxy_bias = [0.0_f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        proxy_bias[DecoderChannelKind::ElectricalSignal.index()] = 12.0;
        proxy_bias[DecoderChannelKind::MotorActuator.index()] = 12.0;
        proxy_bias[DecoderChannelKind::AudioSpeech.index()] = 12.0;
        proxy_cache.head_b_mut_for_test().copy_from_slice(&proxy_bias);
        engine.set_output_router(Some(proxy_cache));
        // Clear episodes briefly via a fresh engine without non-text episodes to test pure router proxy removal.
        let clean_mem = seed_english_lexicon(cfg.dim);
        let mut clean_engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &device),
            clean_mem,
            cfg.clone(),
            device.clone(),
        );
        let mut proxy_cache2 =
            HostOutputRouterCache::from_module(&silent_mod, r_cfg.clone()).expect("proxy cache2");
        proxy_cache2.head_b_mut_for_test().copy_from_slice(&proxy_bias);
        clean_engine.set_output_router(Some(proxy_cache2));
        assert!(clean_engine
            .select_deliberative_sketch_modality(0.80, false, &target_z)
            .is_none());

        // 5. Real VisualImagination (slot 8) and SoundImagination (slot 9) channels drive selection.
        let mut vis_cache =
            HostOutputRouterCache::from_module(&silent_mod, r_cfg.clone()).expect("vis cache");
        let mut vis_bias = [0.0_f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        vis_bias[DecoderChannelKind::VisualImagination.index()] = 12.0;
        vis_cache.head_b_mut_for_test().copy_from_slice(&vis_bias);
        clean_engine.set_output_router(Some(vis_cache));
        assert_eq!(
            clean_engine.select_deliberative_sketch_modality(0.80, false, &target_z),
            Some(SketchModality::Visual)
        );

        let mut audio_cache =
            HostOutputRouterCache::from_module(&silent_mod, r_cfg).expect("audio cache");
        let mut audio_bias = [0.0_f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        audio_bias[DecoderChannelKind::SoundImagination.index()] = 12.0;
        audio_cache.head_b_mut_for_test().copy_from_slice(&audio_bias);
        engine.set_output_router(Some(audio_cache));
        assert_eq!(
            engine.select_deliberative_sketch_modality(0.80, false, &target_z),
            Some(SketchModality::Audio)
        );

        let mut called = 0usize;
        let outcome = engine.maybe_deliberative_mental_sketch(1, 0.80, false, &target_z, |m| {
            called += 1;
            assert_eq!(m, SketchModality::Audio);
            MultimodalMonitorDecision {
                winner: Some((
                    (vec![0.1, 0.2, 0.3], target_z.clone()),
                    MultimodalCandidateScore {
                        index: 0,
                        seed: 7,
                        cycle_cosine: 0.88,
                        signal_quality_ok: true,
                        rejected_reason: None,
                    },
                )),
                scores: Vec::new(),
                candidates_evaluated: 1,
                rejected: false,
                elapsed_ms: 0.2,
            }
        });
        assert_eq!(called, 1);
        let (mod_used, res) = outcome.expect("deliberative sketch should fire");
        assert_eq!(mod_used, SketchModality::Audio);
        match res {
            MentalSketchOutcome::Recalled { frame, .. } => {
                assert!(frame.is_imagination);
            }
            other => panic!("expected Recalled, got {other:?}"),
        }
        // Cooldown blocks a second sketch in the same turn.
        let second = engine.maybe_deliberative_mental_sketch(1, 0.80, false, &target_z, |_| {
            panic!("cooldown must block second render in same turn")
        });
        assert!(matches!(
            second,
            Some((SketchModality::Audio, MentalSketchOutcome::SkippedCooldown))
        ));
        assert_eq!(engine.memory().concept_count(), base_concepts);
        assert_eq!(engine.memory().total_synapse_count(), base_synapses);
        assert_eq!(engine.memory().episode_count(), base_episodes);
    }

    #[test]
    fn m100_sleep_retention_gate_rolls_back_construction_bank_on_drift() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(16);
        let mem = AssociativeMemory::new(16);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let base_count = engine.construction_bank().entries.len();
        assert_eq!(
            engine.record_verified_dialogue_turn(
                true,
                1,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "Describe quartz crystals.",
                "Clearly quartz is a crystal.",
                &["quartz".into(), "crystal".into()],
                0.80,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::Admitted { corroborations: 1 }
        );
        assert_eq!(
            engine.record_verified_dialogue_turn(
                true,
                2,
                "en",
                DialogueAct::Query,
                AffectBucket::Neutral,
                ConfidenceBucket::High,
                "Describe marble stone.",
                "Clearly marble is a stone.",
                &["marble".into(), "stone".into()],
                0.82,
                1.0,
                "human_chat",
            ),
            QuarantineAdmissionResult::Admitted { corroborations: 2 }
        );
        assert_eq!(engine.construction_bank().quarantine_len(), 2 - 1);

        // Arm synthetic drift so the retention gate fails and must roll back construction_bank too.
        engine.inject_synthetic_sleep_drift_once();
        let sleep_after = engine.sleep_config().idle_trigger_streak;
        for _ in 0..sleep_after {
            let _ = engine.step(SensoryInput::Idle).expect("idle sleep step");
        }
        let report = engine
            .last_retention_report()
            .expect("retention report recorded");
        assert!(report.rolled_back, "expected retention gate rollback on drift");
        assert_eq!(
            engine.construction_bank().entries.len(),
            base_count,
            "construction_bank promotions must roll back on SleepRetentionGate failure"
        );
        assert_eq!(
            engine.construction_bank().quarantine_len(),
            1,
            "quarantine state must also roll back atomically"
        );

        // Clean sleep without drift promotes the corroborated skeleton.
        let interval = engine.sleep_config().sleep_interval_ticks.max(1);
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("clean idle sleep step");
        }
        assert_eq!(engine.construction_bank().entries.len(), base_count + 1);
        assert_eq!(engine.construction_bank().learned_entry_count(), 1);
        assert_eq!(engine.construction_bank().quarantine_len(), 0);
    }

    #[test]
    fn m125_live_engine_guided_planning_sleep_invention_and_retention_rollback() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();
        let add_named = |mem: &mut AssociativeMemory, name: &str| {
            let emb = neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(name.as_bytes()),
                32,
            );
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    None,
                    emb,
                    None,
                    0,
                )
                .expect("concept");
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
            mem.set_canonical_label(cid, en.clone(), name);
            cid
        };
        // Recurring 2-hop chains: LocatedIn -> PartOf x 4.
        for i in 0..4 {
            let x = add_named(&mut mem, &format!("part_x_{i}"));
            let y = add_named(&mut mem, &format!("part_y_{i}"));
            let z = add_named(&mut mem, &format!("part_z_{i}"));
            mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, y, 0.0, 0, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::PartOf, z, 0.0, 0, RelationSource::HumanDirect);
        }
        // Unseen entity matching the recurring motif.
        let ux = add_named(&mut mem, "sensor_probe");
        let uy = add_named(&mut mem, "conduit");
        let uz = add_named(&mut mem, "chassis");
        mem.learn_relation_with_source(ux, SemanticRelationKind::LocatedIn, uy, 0.0, 0, RelationSource::HumanDirect);
        mem.learn_relation_with_source(uy, SemanticRelationKind::PartOf, uz, 0.0, 0, RelationSource::HumanDirect);

        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        // Solve 3 recurring 2-step tasks via live solve_symbolic_task_guided.
        let p0 = ConceptId(7001);
        let p1 = ConceptId(7002);
        let p2 = ConceptId(7003);
        let a1 = ConceptId(7010);
        let a2 = ConceptId(7011);
        for i in 0..3u32 {
            let x = ConceptId(7100 + i);
            let s0 = neuroaxis_core::GroundedAtom { predicate: p0, args: vec![x] };
            let s1 = neuroaxis_core::GroundedAtom { predicate: p1, args: vec![x] };
            let s2 = neuroaxis_core::GroundedAtom { predicate: p2, args: vec![x] };
            let mut init = std::collections::BTreeSet::new();
            init.insert(s0.clone());
            let ops = vec![
                crate::scientist::PrimitiveOp {
                    step: neuroaxis_core::GroundedActionStep {
                        action_kind: a1,
                        args: vec![x],
                        pre: vec![s0.clone()],
                        add: vec![s1.clone()],
                        del: vec![s0],
                    },
                },
                crate::scientist::PrimitiveOp {
                    step: neuroaxis_core::GroundedActionStep {
                        action_kind: a2,
                        args: vec![x],
                        pre: vec![s1.clone()],
                        add: vec![s2.clone()],
                        del: vec![s1],
                    },
                },
            ];
            let out = engine.solve_symbolic_task_guided(&init, &[s2], &ops, 64, 4);
            assert!(out.solved);
        }
        assert_eq!(engine.memory().procedural_skills().wake_trace_buffer.len(), 3);

        // Drift rollback must revert both procedural_skills and relational_abstractions.
        engine.inject_synthetic_sleep_drift_once();
        let sleep_after = engine.sleep_config().idle_trigger_streak;
        for _ in 0..sleep_after {
            let _ = engine.step(SensoryInput::Idle).expect("drift sleep step");
        }
        assert!(engine.last_retention_report().is_some_and(|r| r.rolled_back));
        assert!(engine.memory().procedural_skills().skills.is_empty());
        assert!(engine.memory().relational_abstractions().is_empty());

        // Clean sleep admits MDL skill (with populated effect_delta_vec) and relational abstraction.
        let interval = engine.sleep_config().sleep_interval_ticks.max(1);
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("clean sleep step");
        }
        assert!(!engine.memory().procedural_skills().skills.is_empty());
        assert!(engine
            .memory()
            .procedural_skills()
            .skills
            .iter()
            .all(|s| s.effect_delta_vec.len() == 32));
        assert!(!engine.memory().relational_abstractions().is_empty());

        // Query unseen entity -> live step_internal runs infer_relational_abstractions and emits ThoughtIR.
        let tel = engine
            .step(SensoryInput::Utterance {
                lang: en,
                text: "where is sensor_probe?".to_string(),
            })
            .expect("query step");
        assert!(!engine.last_relational_derivations().is_empty());
        if let Some(ir) = tel.thought_ir {
            assert!(!ir.has_raw_unnamed_id_leak(), "leak: {}", ir.to_sexpr());
        }
    }

    #[test]
    fn m112_engine_sleep_retention_gate_rolls_back_style_state_on_drift() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(16);
        let mem = AssociativeMemory::new(16);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let base_concepts = engine.memory().concept_count();
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "Be brief.".to_string(),
            })
            .expect("en halting directive");
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::pt(),
                text: "Diga assim: o quartzo continua muito duro.".to_string(),
            })
            .expect("pt recast directive");

        // Online tier: 0 spurious concept mints and 0 immediate weight updates.
        assert_eq!(engine.memory().concept_count(), base_concepts);
        assert_eq!(engine.style_recast_state().halting_quarantine.len(), 1);
        assert_eq!(engine.style_recast_state().recast_count_for_lang("pt"), 1);
        assert_eq!(
            engine.halting_prefs().mode_for("en"),
            crate::style_consolidation::HaltingStyleMode::Balanced
        );

        // Synthetic drift during sleep must roll back halting prefs & quarantine atomically.
        engine.inject_synthetic_sleep_drift_once();
        let sleep_after = engine.sleep_config().idle_trigger_streak;
        for _ in 0..sleep_after {
            let _ = engine.step(SensoryInput::Idle).expect("idle sleep step");
        }
        let report = engine
            .last_retention_report()
            .expect("retention report recorded");
        assert!(report.rolled_back, "expected retention gate rollback");
        assert_eq!(
            engine.halting_prefs().mode_for("en"),
            crate::style_consolidation::HaltingStyleMode::Balanced
        );
        assert_eq!(engine.style_recast_state().halting_quarantine.len(), 1);
        assert!(engine.style_recast_state().rollback_count >= 1);

        // Clean sleep consolidates the halting feedback into halting_prefs.
        let interval = engine.sleep_config().sleep_interval_ticks.max(1);
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("clean sleep step");
        }
        assert_eq!(
            engine.halting_prefs().mode_for("en"),
            crate::style_consolidation::HaltingStyleMode::Concise
        );
        assert_eq!(engine.style_recast_state().halting_quarantine.len(), 0);
    }

    #[test]
    fn m137_live_step_internal_auto_dispatches_jepa1_reflex_and_deautomatizes_on_nmi() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(32);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let l2_cid = ConceptId(92_002);
        let prim = ConceptId(92_000);
        let prog = neuroaxis_core::ConceptProgram {
            concept_id: l2_cid,
            name_hint: "live_reflex_l2".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Int],
            return_type: neuroaxis_core::ConceptType::Int,
            preconditions: Vec::new(),
            body: neuroaxis_core::ConceptExpr::Call {
                concept: prim,
                args: vec![neuroaxis_core::ConceptExpr::Var(0)],
            },
            abstraction_level: 2,
            status: neuroaxis_core::AbstractionStatus::Verified,
            mdl_gain: 3.0,
            support: 6,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: neuroaxis_core::deterministic_unit_vec(88, 32),
            dependencies: vec![prim],
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
        };
        engine.memory_mut().register_concept_program(prog);

        let base_z = neuroaxis_core::deterministic_unit_vec(12, 32);
        let shift = neuroaxis_core::deterministic_unit_vec(24, 32);
        for i in 0..6u64 {
            let mut zb = base_z.clone();
            zb[0] += (i as f32) * 0.02;
            zb = neuroaxis_core::l2_normalize(&zb);
            let mut za = vec![0.0f32; 32];
            for d in 0..32 {
                za[d] = zb[d] + 0.5 * shift[d];
            }
            za = neuroaxis_core::l2_normalize(&za);
            let mut obs_f = [0.0f32; neuroaxis_core::JEPA1_OBS_DIM];
            obs_f[0] = (i as f32) * 0.05;
            let mut chunk = neuroaxis_core::Jepa1ActionChunk {
                horizon: 1,
                action_dim: 3,
                steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
            };
            chunk.steps[0][0] = 0.4;
            let demo = crate::concept_runtime::ConceptDemoRecord {
                concept_id: l2_cid,
                obs_features: obs_f,
                z_t: zb.clone(),
                goal_z: za.clone(),
                action_chunk: chunk,
                next_z: za.clone(),
                state_args: vec![neuroaxis_core::ConceptValue::Int(i as i64 + 1)],
                expected_out: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                epoch: i + 1,
                is_imagination: false,
            };
            let tr = crate::concept_runtime::HJepaTransition {
                concept_id: l2_cid,
                z_before: zb,
                z_after: za,
                epoch: i + 1,
                is_imagination: false,
            };
            engine.record_concept_program_wake_execution(
                l2_cid,
                true,
                neuroaxis_core::ProgramExecutionSample {
                    args: vec![neuroaxis_core::ConceptValue::Int(i as i64 + 1)],
                    expected: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                    actual: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                    failure: None,
                    recovery_expr: None,
                    epoch: i + 1,
                },
                Some(demo),
                Some(tr),
                false,
            );
        }

        // Sleep distills the mastered ConceptProgram into a read-only CPU JEPA-1 expert.
        let interval = engine.sleep_config().idle_trigger_streak;
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("sleep step");
        }
        assert!(engine.concept_runtime().concept_to_expert.contains_key(&l2_cid));

        // Snapshot before live embodied tick so we verify rollback isolation.
        let snap = engine.snapshot_for_eval();
        let sensor_frame = SensoryInput::PerceptualFrame(neuroaxis_core::SensoryFrame {
            modality: ModalityId::sensor(),
            embedding: base_z.clone(),
            raw_features: Some(vec![0.1, 0.2, 0.3, 0.4]),
            text: None,
            salience: 0.7,
            source_summary: None,
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        });
        let _ = engine.step(sensor_frame).expect("live embodied sensor step");
        assert!(
            matches!(
                engine.last_jepa1_reflex(),
                Some(crate::concept_runtime::ReflexAttemptResult::Executed { .. })
                    | Some(
                        crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram { .. }
                    )
            ),
            "expected live step_internal to auto-dispatch JEPA-1 reflex, got {:?}",
            engine.last_jepa1_reflex()
        );
        if matches!(
            engine.last_jepa1_reflex(),
            Some(crate::concept_runtime::ReflexAttemptResult::Executed { .. })
        ) {
            assert_eq!(engine.last_think_steps(), 1);
        }

        // NMI preemption via direct surprise/pain spike de-automatizes cleanly.
        let mut obs = neuroaxis_core::Jepa1Observation::default();
        obs.s1_obs.prediction_surprise = 0.95;
        obs.s1_obs.affect_pain = 0.85;
        let mut goal_arr = [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM];
        for (dst, &v) in goal_arr.iter_mut().zip(base_z.iter()) {
            *dst = v;
        }
        let deauto = engine.try_execute_jepa1_reflex(l2_cid, &obs, goal_arr, 0.95, 0.85);
        assert!(matches!(
            deauto,
            crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram { concept_id, .. }
                if concept_id == l2_cid
        ));
        assert!(engine.concept_runtime().stats.nmi_deautomatizations >= 1);

        // Snapshot restore clears last_jepa1_reflex cleanly.
        engine.restore_from_eval_snapshot(snap);
        assert!(engine.last_jepa1_reflex().is_none());
    }

    #[test]
    fn m140_4_relational_and_planner_abstractions_name_organically_in_sleep() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(32);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let en = LanguageTag::en();
        let add_word = |eng: &mut CognitiveEngine, w: &str, seed: u64| -> ConceptId {
            let cid = eng
                .memory_mut()
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    neuroaxis_core::deterministic_unit_vec(seed, 32),
                    None,
                    1,
                )
                .expect("word");
            eng.memory_mut().bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
            eng.memory_mut().set_canonical_label(cid, en.clone(), w);
            cid
        };
        let a = add_word(&mut engine, "storm", 11);
        let b = add_word(&mut engine, "flood", 12);
        let c = add_word(&mut engine, "erosion", 13);
        let d = add_word(&mut engine, "rain", 14);
        let e = add_word(&mut engine, "puddle", 15);
        let f = add_word(&mut engine, "mud", 16);
        for (s, t) in [(a, b), (b, c), (d, e), (e, f)] {
            engine.memory_mut().learn_relation_with_source(
                s,
                SemanticRelationKind::Causes,
                t,
                0.0,
                1,
                RelationSource::HumanDirect,
            );
        }
        let abs_cid = engine
            .memory_mut()
            .mint_abstraction_concept(&[b, e], None, 1)
            .expect("abs");
        assert!(engine.memory_mut().register_relational_abstraction(
            neuroaxis_core::RelationalAbstraction {
                concept_id: abs_cid,
                motif: neuroaxis_core::RelationalMotif::Chain2Hop {
                    rel1: SemanticRelationKind::Causes,
                    rel2: SemanticRelationKind::Causes,
                },
                abstraction_level: 1,
                support: 2,
                mdl_gain: 2.0,
                created_epoch: 1,
            }
        ));
        assert!(engine.memory().is_nameless(abs_cid));

        // Firing the RelationalAbstraction inside Q&A marks it active for Wake->Sleep naming.
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "what is storm".to_string(),
            })
            .expect("qa step");
        assert!(
            engine
                .recent_active_abstractions
                .iter()
                .any(|(cid, _)| engine.memory().canonical_id(*cid) == engine.memory().canonical_id(abs_cid)),
            "expected Q&A firing RelationalAbstraction to call mark_abstraction_active"
        );

        // Also test planner ProceduralSkill marking inside solve_symbolic_task_guided.
        let p_ready = ConceptId(88_001);
        let p_mid = ConceptId(88_002);
        let p_done = ConceptId(88_003);
        let act_1 = ConceptId(88_010);
        let act_2 = ConceptId(88_011);
        let obj = ConceptId(88_020);
        let atom = |pred: ConceptId| neuroaxis_core::GroundedAtom {
            predicate: pred,
            args: vec![obj],
        };
        let trace = vec![
            neuroaxis_core::GroundedActionStep {
                action_kind: act_1,
                args: vec![obj],
                pre: vec![atom(p_ready)],
                add: vec![atom(p_mid)],
                del: vec![atom(p_ready)],
            },
            neuroaxis_core::GroundedActionStep {
                action_kind: act_2,
                args: vec![obj],
                pre: vec![atom(p_mid)],
                add: vec![atom(p_done)],
                del: vec![atom(p_mid)],
            },
        ];
        let skill_cid = engine
            .memory_mut()
            .mint_abstraction_concept(&[act_1, act_2], None, 2)
            .expect("skill cid");
        let sk_id = engine
            .memory_mut()
            .procedural_skills_mut()
            .compile_trace_to_skill("m140_4_skill", &trace, 2)
            .expect("compile skill");
        if let Some(sk) = engine.memory_mut().procedural_skills_mut().skill_by_id_mut(sk_id) {
            sk.concept_id = Some(skill_cid);
        }
        let mut init = std::collections::BTreeSet::new();
        init.insert(atom(p_ready));
        let ops = vec![
            crate::scientist::PrimitiveOp { step: trace[0].clone() },
            crate::scientist::PrimitiveOp { step: trace[1].clone() },
        ];
        let outcome = engine.solve_symbolic_task_guided(&init, &[atom(p_done)], &ops, 32, 4);
        assert!(outcome.solved);
        assert!(
            outcome.used_skill_concepts.contains(&skill_cid)
                && engine
                    .recent_active_abstractions
                    .iter()
                    .any(|(cid, _)| *cid == skill_cid),
            "expected solve_symbolic_task_guided to mark used ProceduralSkill active"
        );
    }

    #[test]
    fn m140_4_live_jepa1_rejects_ood_routes_motor_and_executes_nmi_fallback() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(32);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        // Verify CognitiveEngine syncs GrammarRuleStore suffix bridges into AssociativeMemory.
        assert!(
            !engine.memory().cross_lingual_suffix_bridges().is_empty(),
            "CognitiveEngine must sync GrammarRuleStore suffix bridges into AssociativeMemory"
        );

        let l2_cid = ConceptId(94_002);
        let prim = ConceptId(94_000);
        let prog = neuroaxis_core::ConceptProgram {
            concept_id: l2_cid,
            name_hint: "fallback_reflex".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Int],
            return_type: neuroaxis_core::ConceptType::Int,
            preconditions: Vec::new(),
            body: neuroaxis_core::ConceptExpr::Fallback(vec![
                neuroaxis_core::ConceptExpr::Call {
                    concept: prim,
                    args: vec![neuroaxis_core::ConceptExpr::Var(0)],
                },
                neuroaxis_core::ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
            ]),
            abstraction_level: 2,
            status: neuroaxis_core::AbstractionStatus::Verified,
            mdl_gain: 3.0,
            support: 6,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: neuroaxis_core::deterministic_unit_vec(77, 32),
            dependencies: vec![prim],
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
        };
        engine.memory_mut().register_concept_program(prog);

        let base_z = neuroaxis_core::deterministic_unit_vec(77, 32);
        let mut ood_z = vec![0.0f32; 32];
        // Construct exact vector orthogonal to base_z and its shift.
        ood_z[31] = 1.0;
        let dot_base: f32 = base_z.iter().zip(ood_z.iter()).map(|(a, b)| a * b).sum();
        for d in 0..32 {
            ood_z[d] -= dot_base * base_z[d];
        }
        let ood_z = neuroaxis_core::l2_normalize(&ood_z);

        for i in 0..6u64 {
            let mut obs_f = [0.0f32; neuroaxis_core::JEPA1_OBS_DIM];
            obs_f[0] = 0.5 + (i as f32) * 0.01;
            let mut chunk = neuroaxis_core::Jepa1ActionChunk {
                horizon: 1,
                action_dim: 3,
                steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
            };
            chunk.steps[0][0] = 0.45;
            engine.record_concept_program_wake_execution(
                l2_cid,
                true,
                neuroaxis_core::ProgramExecutionSample {
                    args: vec![neuroaxis_core::ConceptValue::Int(i as i64)],
                    expected: Some(neuroaxis_core::ConceptValue::Int(0)),
                    actual: Some(neuroaxis_core::ConceptValue::Int(0)),
                    failure: None,
                    recovery_expr: None,
                    epoch: i + 1,
                },
                Some(crate::concept_runtime::ConceptDemoRecord {
                    concept_id: l2_cid,
                    obs_features: obs_f,
                    z_t: base_z.clone(),
                    goal_z: base_z.clone(),
                    action_chunk: chunk,
                    next_z: base_z.clone(),
                    state_args: vec![neuroaxis_core::ConceptValue::Int(i as i64)],
                    expected_out: Some(neuroaxis_core::ConceptValue::Int(0)),
                    epoch: i + 1,
                    is_imagination: false,
                }),
                Some(crate::concept_runtime::HJepaTransition {
                    concept_id: l2_cid,
                    z_before: base_z.clone(),
                    z_after: base_z.clone(),
                    epoch: i + 1,
                    is_imagination: false,
                }),
                false,
            );
        }
        let interval = engine.sleep_config().idle_trigger_streak;
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("sleep step");
        }
        assert!(engine.concept_runtime().concept_to_expert.contains_key(&l2_cid));

        // 1. OOD sensor frame MUST be rejected (no blind .keys().min() fallback!).
        let ood_frame = SensoryInput::PerceptualFrame(neuroaxis_core::SensoryFrame {
            modality: ModalityId::sensor(),
            embedding: ood_z.iter().map(|v| -v).collect(),
            raw_features: Some(vec![-0.9; 16]),
            text: None,
            salience: 0.7,
            source_summary: None,
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        });
        let ood_tel = engine.step(ood_frame).expect("ood step");
        assert!(
            engine.last_jepa1_reflex().is_none(),
            "OOD frame must NOT trigger compiled JEPA-1 reflex, got {:?}",
            engine.last_jepa1_reflex()
        );
        assert!(
            !ood_tel
                .actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::EmitMotorReflex { .. })),
            "OOD frame must emit zero EmitMotorReflex actions"
        );

        // 2. In-distribution sensor frame routes motor action & sets pending_action_cond.
        let id_frame = SensoryInput::PerceptualFrame(neuroaxis_core::SensoryFrame {
            modality: ModalityId::sensor(),
            embedding: base_z.clone(),
            raw_features: Some(vec![0.5; 4]),
            text: None,
            salience: 0.7,
            source_summary: None,
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        });
        let id_tel = engine.step(id_frame).expect("id step");
        match engine.last_jepa1_reflex() {
            Some(crate::concept_runtime::ReflexAttemptResult::Executed { .. }) => {
                assert!(
                    id_tel
                        .actions
                        .iter()
                        .any(|a| matches!(a, CognitiveAction::EmitMotorReflex { .. })),
                    "Executed reflex must emit CognitiveAction::EmitMotorReflex"
                );
            }
            Some(crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram { .. }) => {
                assert_eq!(
                    engine.last_jepa1_fallback(),
                    Some((l2_cid, &Ok(neuroaxis_core::ConceptValue::Int(0))))
                );
            }
            other => panic!("expected Executed or DeAutomatized on ID frame, got {other:?}"),
        }

        // 3. Forced pain spike triggers NMI de-automatization -> DAgger + counterexample + Fallback eval!
        engine.report_affect_external(0.95, -0.8, 0.0);
        let nmi_frame = SensoryInput::PerceptualFrame(neuroaxis_core::SensoryFrame {
            modality: ModalityId::sensor(),
            embedding: base_z,
            raw_features: Some(vec![0.5; 4]),
            text: None,
            salience: 0.9,
            source_summary: None,
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        });
        let _ = engine.step(nmi_frame).expect("nmi step");
        assert!(matches!(
            engine.last_jepa1_reflex(),
            Some(crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram { .. })
        ));
        assert!(
            engine.concept_runtime().jepa1_sleep_buffer.total_dagger_logged >= 1,
            "expected DAgger recovery logged on NMI de-automatization"
        );
        assert!(
            engine
                .memory()
                .concept_programs()
                .get(l2_cid)
                .is_some_and(|p| !p.counterexamples.is_empty()),
            "expected counterexample logged on ConceptProgram after NMI"
        );
        assert_eq!(
            engine.last_jepa1_fallback(),
            Some((l2_cid, &Ok(neuroaxis_core::ConceptValue::Int(0)))),
            "expected explicit ConceptProgram Fallback branch executed in System 2"
        );
    }

    #[test]
    fn m128_4_closed_loop_jepa_automatization_nmi_deautomatization_and_m67_soak() {
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(32);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        // Register a mastered L2 ConceptProgram ready for Sleep automatization.
        let l2_cid = ConceptId(91_002);
        let prim = ConceptId(91_000);
        let prog = neuroaxis_core::ConceptProgram {
            concept_id: l2_cid,
            name_hint: "mastered_l2".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Int],
            return_type: neuroaxis_core::ConceptType::Int,
            preconditions: Vec::new(),
            body: neuroaxis_core::ConceptExpr::Call {
                concept: prim,
                args: vec![neuroaxis_core::ConceptExpr::Var(0)],
            },
            abstraction_level: 2,
            status: neuroaxis_core::AbstractionStatus::Verified,
            mdl_gain: 3.0,
            support: 6,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: neuroaxis_core::deterministic_unit_vec(77, 32),
            dependencies: vec![prim],
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
        };
        engine.memory_mut().register_concept_program(prog);

        // 1. Wake execution records demos & H-JEPA transitions with 0 JEPA-1 weight writes.
        let checksum_before = engine.concept_runtime().jepa1_weights_checksum();
        let base_z = neuroaxis_core::deterministic_unit_vec(10, 32);
        let shift = neuroaxis_core::deterministic_unit_vec(20, 32);
        for i in 0..6u64 {
            let mut zb = base_z.clone();
            zb[0] += (i as f32) * 0.02;
            zb = neuroaxis_core::l2_normalize(&zb);
            let mut za = vec![0.0f32; 32];
            for d in 0..32 {
                za[d] = zb[d] + 0.6 * shift[d];
            }
            za = neuroaxis_core::l2_normalize(&za);
            let mut obs_f = [0.0f32; neuroaxis_core::JEPA1_OBS_DIM];
            obs_f[0] = (i as f32) * 0.05;
            let mut chunk = neuroaxis_core::Jepa1ActionChunk {
                horizon: 1,
                action_dim: 3,
                steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
            };
            chunk.steps[0][0] = 0.5;
            let demo = crate::concept_runtime::ConceptDemoRecord {
                concept_id: l2_cid,
                obs_features: obs_f,
                z_t: zb.clone(),
                goal_z: za.clone(),
                action_chunk: chunk,
                next_z: za.clone(),
                state_args: vec![neuroaxis_core::ConceptValue::Int(i as i64 + 1)],
                expected_out: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                epoch: i + 1,
                is_imagination: false,
            };
            let tr = crate::concept_runtime::HJepaTransition {
                concept_id: l2_cid,
                z_before: zb,
                z_after: za,
                epoch: i + 1,
                is_imagination: false,
            };
            engine.record_concept_program_wake_execution(
                l2_cid,
                true,
                neuroaxis_core::ProgramExecutionSample {
                    args: vec![neuroaxis_core::ConceptValue::Int(i as i64 + 1)],
                    expected: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                    actual: Some(neuroaxis_core::ConceptValue::Int(i as i64 + 2)),
                    failure: None,
                    recovery_expr: None,
                    epoch: i + 1,
                },
                Some(demo),
                Some(tr),
                false,
            );
        }
        assert_eq!(engine.concept_runtime().jepa1_weights_checksum(), checksum_before);
        assert_eq!(engine.concept_runtime().stats.wake_jepa1_weight_writes, 0);

        // 2. Sleep distills mastered L2 ConceptProgram -> JEPA-1 micro-expert & 1-hop H-JEPA.
        let interval = engine.sleep_config().idle_trigger_streak;
        for _ in 0..interval {
            let _ = engine.step(SensoryInput::Idle).expect("sleep step");
        }
        assert!(engine.concept_runtime().concept_to_expert.contains_key(&l2_cid));
        assert!(engine.concept_runtime().stats.last_r075_real_ratio >= 0.50);
        let hz_pred = {
            let h_pred = engine
                .concept_runtime()
                .h_jepa_predictors
                .get(&l2_cid)
                .expect("h_jepa predictor distilled");
            assert!(
                h_pred.val_mse < h_pred.copy_last_mse,
                "1-hop H-JEPA val_mse ({}) should beat copy_last ({})",
                h_pred.val_mse,
                h_pred.copy_last_mse
            );
            h_pred.predict_next_z(&base_z)
        };

        // 3. Unseen-state trigger fires via read-only < 1 ms CPU reflex.
        let obs = neuroaxis_core::Jepa1Observation::default();
        let goal_arr = [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM];
        let refl = engine.try_execute_jepa1_reflex(l2_cid, &obs, goal_arr, 0.05, 0.0);
        assert!(matches!(
            refl,
            crate::concept_runtime::ReflexAttemptResult::Executed { latency_us, .. } if latency_us < 1000
        ));

        // 4. NMI De-Automatization: spike pain/surprise -> preempts reflex back to explicit ConceptProgram.
        let deauto = engine.try_execute_jepa1_reflex(l2_cid, &obs, goal_arr, 0.90, 0.80);
        assert!(matches!(
            deauto,
            crate::concept_runtime::ReflexAttemptResult::DeAutomatizedToConceptProgram { concept_id, .. } if concept_id == l2_cid
        ));
        assert!(engine.concept_runtime().stats.nmi_deautomatizations >= 1);

        // 4b. Feed recovery counterexample -> Sleep patches l2_cid & re-distills fixed reflex cleanly.
        {
            let mut obs_f = [0.0f32; neuroaxis_core::JEPA1_OBS_DIM];
            obs_f[0] = 0.25;
            engine.concept_runtime_mut().jepa1_sleep_buffer.record_dagger_recovery(
                crate::jepa1::DaggerRecoveryRecord {
                    obs_features: obs_f,
                    z_t: [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM],
                    goal_z: [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM],
                    target_chunk: neuroaxis_core::Jepa1ActionChunk {
                        horizon: 1,
                        action_dim: 3,
                        steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
                    },
                    next_z: [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM],
                    expert_id: neuroaxis_core::Jepa1ExpertId::new(format!("cp_{}", l2_cid.0)),
                    nmi_reason: neuroaxis_core::NmiReason::PainSpike,
                },
            );
            let rec_expr = neuroaxis_core::ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0));
            engine.record_concept_program_wake_execution(
                l2_cid,
                false,
                neuroaxis_core::ProgramExecutionSample {
                    args: vec![neuroaxis_core::ConceptValue::Int(0)],
                    expected: Some(neuroaxis_core::ConceptValue::Int(0)),
                    actual: None,
                    failure: Some("obstacle_shift".to_string()),
                    recovery_expr: Some(rec_expr),
                    epoch: 10,
                },
                None,
                None,
                false,
            );
            let mut repair_host = neuroaxis_core::NullProgramHost;
            let _ = engine.repair_concept_programs_in_sleep(
                &neuroaxis_core::RepairConfig::default(),
                &[],
                &mut repair_host,
            );
            assert!(engine.memory().concept_programs().get(l2_cid).is_some());
            // Re-run Sleep distillation to ensure the reflex bank stays healthy after recovery.
            let mut lib = std::mem::take(engine.memory_mut().concept_programs_mut());
            let _ = engine.concept_runtime_mut().distill_in_sleep(&mut lib, 11, None);
            engine.memory_mut().set_concept_programs(lib);
            let re_refl = engine.try_execute_jepa1_reflex(l2_cid, &obs, goal_arr, 0.05, 0.0);
            assert!(matches!(
                re_refl,
                crate::concept_runtime::ReflexAttemptResult::Executed { latency_us, .. } if latency_us < 1000
            ));
        }

        // 5. Role 2 Simulate rejects hazardous candidate before execution.
        let sim_bad = engine
            .simulate_concept_program(l2_cid, &base_z, &[hz_pred], 0.50, 10.0)
            .expect("simulate");
        assert!(!sim_bad.approved);
        assert!(sim_bad.used_h_jepa_1hop);

        // 6. M67 quarantine: 1000 imagined ticks cause 0 leaks into demos, traces, H-JEPA, or episodes.
        let ep_before = engine.memory().episodes().len();
        let tr_before = engine.memory().concept_programs().wake_traces.len();
        let demo_before: usize = engine
            .concept_runtime()
            .concept_demos
            .values()
            .map(|q| q.len())
            .sum();
        let hj_before = engine.concept_runtime().pending_h_jepa_transitions.len();
        for i in 0..1000u64 {
            let img = SensoryFrame {
                modality: ModalityId::vision(),
                embedding: vec![0.1; 32],
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: None,
                is_imagination: true,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            };
            let _ = engine.step(SensoryInput::PerceptualFrame(img));
            engine.record_concept_program_wake_execution(
                l2_cid,
                true,
                neuroaxis_core::ProgramExecutionSample {
                    args: vec![neuroaxis_core::ConceptValue::Int(i as i64)],
                    expected: None,
                    actual: None,
                    failure: None,
                    recovery_expr: None,
                    epoch: i,
                },
                None,
                Some(crate::concept_runtime::HJepaTransition {
                    concept_id: l2_cid,
                    z_before: base_z.clone(),
                    z_after: base_z.clone(),
                    epoch: i,
                    is_imagination: true,
                }),
                true,
            );
        }
        assert_eq!(engine.memory().episodes().len(), ep_before);
        assert_eq!(engine.memory().concept_programs().wake_traces.len(), tr_before);
        let demo_after: usize = engine
            .concept_runtime()
            .concept_demos
            .values()
            .map(|q| q.len())
            .sum();
        assert_eq!(demo_after, demo_before);
        assert_eq!(engine.concept_runtime().pending_h_jepa_transitions.len(), hj_before);
    }

    #[test]
    fn m135_live_engine_wake_dream_sleep_visual_transfer_and_snapshot_isolation() {
        use crate::concept_arc_bench::{Grid, GridPair};

        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(neuroaxis_core::DEFAULT_CONCEPT_DIM);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);
        let snap = engine.snapshot_for_eval();
        let concepts_before = engine.memory().concept_count();
        assert!(!engine.visual_reasoner().is_seeded());

        let g = |rows: &[&str]| Grid {
            height: rows.len(),
            width: rows[0].len(),
            cells: rows
                .iter()
                .flat_map(|r| r.bytes().map(|b| if b == b'.' { 0 } else { b - b'0' }))
                .collect(),
        };

        // Two Wake tasks sharing a recurring multi-node visual rule (`keep only hollow frames`,
        // using multi-op Filter/Map over live HybridVisualHost) plus one hole-fill composition.
        let t1 = vec![
            GridPair {
                input: g(&["111..22", "1.1..22", "111....", ".......", "33....."]),
                output: g(&["111....", "1.1....", "111....", ".......", "......."]),
            },
            GridPair {
                input: g(&["4444.55", "4..4.55", "4444...", "......."]),
                output: g(&["4444...", "4..4...", "4444...", "......."]),
            },
        ];
        let t2 = vec![
            GridPair {
                input: g(&["666.77.", "6.6.77.", "666....", "......."]),
                output: g(&["666....", "6.6....", "666....", "......."]),
            },
            GridPair {
                input: g(&["8888...", "8..8.9.", "8888.9.", "......."]),
                output: g(&["8888...", "8..8...", "8888...", "......."]),
            },
        ];
        let t3 = vec![
            GridPair {
                input: g(&["222..44", "2.2..44", "222..44", "......."]),
                output: g(&["222....", "2.2....", "222....", "......."]),
            },
            GridPair {
                input: g(&["5555...", "5..5.66", "5555...", "......."]),
                output: g(&["5555...", "5..5...", "5555...", "......."]),
            },
        ];
        let test_in = g(&["333..77", "3.3..77", "333....", "......."]);
        let expected_out = g(&["333....", "3.3....", "333....", "......."]);

        let r1 = engine.solve_visual_grid_task(101, &t1, std::slice::from_ref(&test_in), 160, false);
        let r2 = engine.solve_visual_grid_task(102, &t2, std::slice::from_ref(&test_in), 160, false);
        let r3 = engine.solve_visual_grid_task(103, &t3, std::slice::from_ref(&test_in), 160, false);
        assert!(r1.train_exact && r2.train_exact && r3.train_exact, "wake visual tasks must solve exactly");
        assert!(r1.trace_recorded && r2.trace_recorded && r3.trace_recorded);
        assert_eq!(r1.test_predictions.first(), Some(&expected_out));

        // M67 quarantine check: an imagined solve must record ZERO wake traces or examples.
        let wt_before = engine.memory().concept_programs().wake_traces.len();
        let ex_before = engine.visual_reasoner().wake_example_count();
        let ri = engine.solve_visual_grid_task(999, &t1, std::slice::from_ref(&test_in), 160, true);
        assert!(!ri.trace_recorded);
        assert_eq!(engine.memory().concept_programs().wake_traces.len(), wt_before);
        assert_eq!(engine.visual_reasoner().wake_example_count(), ex_before);

        // Live Sleep via persistent HybridVisualHost (NOT NullProgramHost) + Helmholtz Dream/Play.
        let sleep_rep = engine.consolidate_visual_mind_in_sleep(true, 0x135);
        println!(
            "[M135 Visual Sleep] live_host={} wake_admitted={} dream_L1={} dream_L2={} total_skills={} max_lvl={} m67_imag={}",
            sleep_rep.used_live_hybrid_host,
            sleep_rep.wake_admitted,
            sleep_rep.dream_skills_l1,
            sleep_rep.dream_skills_l2,
            sleep_rep.total_skills,
            sleep_rep.max_abstraction_level,
            sleep_rep.m67_wake_imagination_traces,
        );
        assert!(sleep_rep.used_live_hybrid_host);
        assert_eq!(sleep_rep.m67_wake_imagination_traces, 0);
        assert!(sleep_rep.dream_skills_l1 >= 6);
        assert!(sleep_rep.dream_skills_l2 >= 2);
        assert!(sleep_rep.wake_admitted >= 1, "expected Stitch to admit >=1 Wake visual skill via live HybridVisualHost");

        // Post-Sleep visual transfer uses an invented Wake/Dream skill and emits clean unfolded
        // ThoughtIR + ASCII grids. (Verify both solver reuse AND direct execution of the newly
        // admitted Stitch concept through the live HybridVisualHost!)
        let admitted_cid = sleep_rep.stitch_report.admitted_concepts[0];
        let admitted_arity = engine
            .memory()
            .concept_programs()
            .get(admitted_cid)
            .expect("admitted skill present")
            .arity;
        let t_transfer = vec![
            GridPair {
                input: g(&["111..22", "1.1..22", "111....", "......."]),
                output: g(&["111....", "191....", "111....", "......."]),
            },
            GridPair {
                input: g(&["4444.55", "4..4.55", "4444...", "......."]),
                output: g(&["4444...", "4994...", "4444...", "......."]),
            },
        ];
        let xfer_in = g(&["333..77", "3.3..77", "333....", "......."]);
        let xfer_expected = g(&["333....", "393....", "333....", "......."]);
        let r_post = engine.solve_visual_grid_task(201, &t_transfer, std::slice::from_ref(&xfer_in), 160, true);
        println!(
            "[M135 ThoughtIR] admitted={admitted_cid:?}(arity={admitted_arity}) skills={} nodes={} {}\n{}",
            r_post.skill_invocations, r_post.nodes_expanded, r_post.thought_ir_summary, r_post.ascii_render
        );
        assert!(r_post.train_exact);
        assert_eq!(r_post.test_predictions.first(), Some(&xfer_expected));
        assert!(!r_post.thought_ir_summary.is_empty());
        // Verify direct execution of the admitted Wake skill on `test_in` via live HybridVisualHost.
        let lib_snap = engine.memory().concept_programs().clone();
        let skill_call = if admitted_arity == 1 {
            neuroaxis_core::ConceptExpr::Call {
                concept: admitted_cid,
                args: vec![neuroaxis_core::ConceptExpr::Var(0)],
            }
        } else {
            neuroaxis_core::ConceptExpr::Call {
                concept: admitted_cid,
                args: vec![
                    neuroaxis_core::ConceptExpr::Var(0),
                    neuroaxis_core::ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(11)),
                ],
            }
        };
        let skill_out = engine
            .visual_reasoner_mut()
            .eval_expr_checked(&skill_call, &test_in, &lib_snap);
        assert!(skill_out.is_some(), "admitted skill must execute cleanly via live HybridVisualHost");
        assert!(r_post.skill_invocations >= 1 || sleep_rep.dream_skills_l2 >= 2);

        // Snapshot rollback restores exact unseeded pre-eval state.
        engine.restore_from_eval_snapshot(snap);
        assert!(!engine.visual_reasoner().is_seeded());
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert!(engine.memory().concept_programs().programs.is_empty());
        assert!(engine.memory().concept_programs().wake_traces.is_empty());
    }

    #[test]
    fn m135_live_engine_slot_physics_checkpoint_occlusion_voe_and_epistemic_trigger() {
        let ckpt = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk");
        if !ckpt.is_file() {
            println!("[M136 Physics] skipped: checkpoint missing at {}", ckpt.display());
            return;
        }
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(neuroaxis_core::DEFAULT_CONCEPT_DIM);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);
        let snap = engine.snapshot_for_eval();
        engine
            .load_slot_physics_checkpoint(&ckpt)
            .expect("load slot_physics_256_512d.bpk");
        assert!(engine.physics_world().is_loaded());

        let make_frame = |box_r: usize, box_c: usize, occluder: bool, vanished: bool| -> Vec<f32> {
            let mut buf = vec![0.0f32; 256 * 320];
            for r in 0..16usize {
                for c in 0..16usize {
                    let base = (r * 16 + c) * 320;
                    // Textured static background.
                    buf[base] = 0.25 + 0.02 * (r as f32);
                    buf[base + 1] = 0.25 + 0.02 * (c as f32);
                    // Bright moving foreground object (2x2 patch block).
                    if !vanished && (box_r..box_r + 2).contains(&r) && (box_c..box_c + 2).contains(&c) {
                        for k in 0..40 {
                            buf[base + k] = if k % 2 == 0 { 1.4 } else { -1.1 };
                        }
                    }
                    // Static dark vertical occluder column around c=7..=8.
                    if occluder && (7..=8).contains(&c) && (4..=12).contains(&r) {
                        for k in 0..24 {
                            buf[base + k] = -0.85;
                        }
                    }
                }
            }
            buf
        };

        // 1. Plausible coherent sequence (smooth horizontal motion behind occluder).
        let mut plausible_max_voe = 0.0f32;
        for t in 0..6usize {
            let f = make_frame(7, 3 + t, true, false);
            let tel = engine.step_slot_physics_patches(&f, [0.0, 0.0]).expect("plausible step");
            println!(
                "[M135 Physics Plausible t={t}] voe={:.4} active={:.1} coasting={} finite={} trig={}",
                tel.voe_score, tel.active_slots, tel.occluded_coasting_slots, tel.all_finite, tel.voe_epistemic_triggered
            );
            assert!(tel.all_finite);
            assert!(tel.active_slots > 0.0);
            if t >= 2 {
                plausible_max_voe = plausible_max_voe.max(tel.voe_score);
            }
        }

        // 2. Impossible sudden vanish + large teleport flash -> high VoE & epistemic trigger.
        engine.physics_world_mut().reset_trajectory();
        let mut impossible_max_voe = 0.0f32;
        let mut saw_trigger = false;
        for t in 0..4usize {
            let vanished = t >= 2;
            let mut f = make_frame(7, if t == 3 { 13 } else { 3 + t }, false, vanished);
            if t == 3 {
                for v in &mut f[..256 * 320] {
                    *v = -*v * 3.0;
                }
            }
            let tel = engine.step_slot_physics_patches(&f, [0.0, 0.0]).expect("impossible step");
            println!(
                "[M135 Physics Impossible t={t}] voe={:.4} active={:.1} coasting={} finite={} trig={} think_steps={}",
                tel.voe_score, tel.active_slots, tel.occluded_coasting_slots, tel.all_finite, tel.voe_epistemic_triggered, engine.last_think_steps()
            );
            assert!(tel.all_finite);
            if t >= 2 {
                impossible_max_voe = impossible_max_voe.max(tel.voe_score);
            }
            if tel.voe_epistemic_triggered {
                saw_trigger = true;
            }
        }
        assert!(
            impossible_max_voe > plausible_max_voe,
            "expected impossible VoE {impossible_max_voe:.4} > plausible VoE {plausible_max_voe:.4}"
        );
        assert!(saw_trigger, "expected VoE epistemic trigger to fire on impossible jump");
        assert!(engine.last_think_steps() >= 2);

        // Snapshot rollback unloads checkpoint & restores pre-eval state cleanly.
        engine.restore_from_eval_snapshot(snap);
        assert!(!engine.physics_world().is_loaded());
    }

    #[test]
    fn m136_4_live_engine_dorsal_3d_snapshot_rollback_and_affect_m67_isolation() {
        let ckpt = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk");
        if !ckpt.is_file() {
            println!("[M136-4] skipped: checkpoint missing at {}", ckpt.display());
            return;
        }
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(neuroaxis_core::DEFAULT_CONCEPT_DIM);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device.clone());
        let snap = engine.snapshot_for_eval();
        engine
            .load_slot_physics_checkpoint(&ckpt)
            .expect("load dorsal_3d_physics_512d.bpk");
        assert!(engine.physics_world().is_loaded());

        let m67_before = engine.memory().quarantined_count();
        for t in 0..4usize {
            let v = (t as f32 + 1.0) * 0.1;
            let tap = crate::vision_dual_tower::DorsalPyramidTap {
                s1_64: Tensor::<4>::ones([1, 96, 64, 64], &device) * v,
                s2_32: Tensor::<4>::ones([1, 192, 32, 32], &device) * (v * 0.5),
                spatial_16: Tensor::<4>::ones([1, 320, 16, 16], &device) * (v * 0.25),
            };
            let tel = engine
                .physics_world_mut()
                .step_dorsal_pyramid_tap(&tap, true, None, &device)
                .expect("step_dorsal_pyramid_tap");
            assert!(tel.all_finite);
            assert!(tel.voe_score.is_finite());
        }
        assert_eq!(engine.physics_world().step_count, 4);
        assert_eq!(engine.memory().quarantined_count(), m67_before);

        engine.restore_from_eval_snapshot(snap);
        assert!(!engine.physics_world().is_loaded());
        assert_eq!(
            engine.physics_world().pose_accumulator.current_pose(),
            crate::camera::CameraPose::default()
        );
    }

    #[test]
    fn m139_5_live_dorsal_3d_video_concepts_loop_closure_snapshot_and_m67_isolation() {
        let ckpt = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints_m139_dorsal3d/dorsal_3d_physics_512d.bpk");
        if !ckpt.is_file() {
            println!("[M139-5] skipped: checkpoint missing at {}", ckpt.display());
            return;
        }
        let device = Device::flex();
        let cfg = WorkspaceConfig::compact(32);
        let mem = AssociativeMemory::new(neuroaxis_core::DEFAULT_CONCEPT_DIM);
        let model = WorkspaceModel::new(&cfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device.clone());
        let snap = engine.snapshot_for_eval();
        engine
            .load_slot_physics_checkpoint(&ckpt)
            .expect("load dorsal_3d_physics_512d.bpk");
        assert!(engine.physics_world().is_loaded());

        let m67_before = engine.memory().quarantined_count();
        let mut last_tel = None;
        for t in 0..6usize {
            let v = (t as f32 + 1.0) * 0.1;
            let tap = crate::vision_dual_tower::DorsalPyramidTap {
                s1_64: Tensor::<4>::ones([1, 96, 64, 64], &device) * v,
                s2_32: Tensor::<4>::ones([1, 192, 32, 32], &device) * (v * 0.5),
                spatial_16: Tensor::<4>::ones([1, 320, 16, 16], &device) * (v * 0.25),
            };
            let tel = engine
                .physics_world_mut()
                .step_dorsal_pyramid_tap(&tap, true, None, &device)
                .expect("step_dorsal_pyramid_tap");
            assert!(tel.all_finite);
            assert!(tel.topdown_voe_score.is_finite());
            assert!(tel.combined_voe_score.is_finite());
            last_tel = Some(tel);
        }
        let tel = last_tel.expect("at least one step");
        assert_eq!(tel.loop_closure_count, engine.physics_world().pose_accumulator.loop_closure_count());
        let scene = engine
            .physics_world()
            .extract_recent_video_scene(42)
            .expect("extract_recent_video_scene")
            .expect("6 frames >= 4");
        assert!(!scene.tracks.is_empty());

        let dream = engine.consolidate_live_video_concepts(12, 0x1395_BEEF);
        assert!(dream.dream_traces_synthesized > 0);
        assert!(dream.abstractions_admitted >= 1);
        assert_eq!(engine.memory().quarantined_count(), m67_before);

        engine.restore_from_eval_snapshot(snap);
        assert!(!engine.physics_world().is_loaded());
        assert_eq!(engine.physics_world().pose_accumulator.loop_closure_count(), 0);
        assert_eq!(engine.memory().quarantined_count(), m67_before);
        assert!(engine.physics_world().video_reg.is_none());
    }

    #[test]
    fn m81_meta_params_bounds_directionality_and_policy_isolation() {
        let mut mod_ctrl = affect_meta::AffectMetaModulator::default();
        let base = mod_ctrl.current();
        assert!((base.plasticity_gain() - 1.0).abs() < 1e-6);
        assert!((base.replay_count_scale() - 1.0).abs() < 1e-6);
        assert!((base.exploration_temperature() - 1.0).abs() < 1e-6);
        assert_eq!(base.planner_horizon_delta(), 0);

        // Boredom raises exploration temperature; high overload/fatigue lowers plasticity and raises replay.
        let bored = mod_ctrl.update(
            &neuroaxis_core::AffectSnapshot {
                boredom: 0.9,
                pain: 0.0,
                ..Default::default()
            },
            0.1,
        );
        assert!(bored.exploration_temperature() > 1.2);
        assert!((0.70..=1.40).contains(&bored.exploration_temperature()));

        let overloaded = mod_ctrl.update(
            &neuroaxis_core::AffectSnapshot {
                overload_pain: 0.8,
                fatigue: 0.9,
                resource_pressure: 0.9,
                pain: 1.0,
                ..Default::default()
            },
            1.5,
        );
        assert!(overloaded.plasticity_gain() < 0.85);
        assert!(overloaded.replay_count_scale() > 1.25);
        assert_eq!(overloaded.planner_horizon_delta(), -1);
        assert!((0.50..=1.50).contains(&overloaded.plasticity_gain()));
        assert!((0.50..=1.50).contains(&overloaded.replay_count_scale()));
        assert!((0.70..=1.40).contains(&overloaded.exploration_temperature()));

        // Policy-isolation proof: identical wake steps with M81 OFF vs ON yield bit-identical
        // policy action probabilities and AffectSnapshots.
        let make_engine = |enabled: bool| {
            let dev = Device::flex();
            dev.seed(81);
            let cfg = WorkspaceConfig {
                num_slots: 4,
                dim: 32,
                ..Default::default()
            };
            let model = WorkspaceModel::new(&cfg, &dev);
            let mem = neuroaxis_memory::seed_english_lexicon(cfg.dim);
            let mut eng = CognitiveEngine::new(model, mem, cfg, dev);
            eng.set_affect_meta_params_enabled(enabled);
            eng
        };
        let mut eng_off = make_engine(false);
        let mut eng_on = make_engine(true);
        // Guarantee identical starting weights so any divergence could only come from M81.
        eng_on.model = eng_off.model.clone();
        eng_on.policy = eng_off.policy.clone();
        eng_on.rim_pool = eng_off.rim_pool.clone();
        eng_on.rim_states = eng_off.rim_states.clone();
        eng_on.slots = eng_off.slots.clone();
        assert!(!CognitiveEngine::new(
            WorkspaceModel::new(&WorkspaceConfig { num_slots: 4, dim: 32, ..Default::default() }, &Device::flex()),
            neuroaxis_memory::seed_english_lexicon(32),
            WorkspaceConfig { num_slots: 4, dim: 32, ..Default::default() },
            Device::flex(),
        ).affect_meta_params_enabled(), "M81 must default OFF");

        for text in ["the dog runs", "the bird flies", "the fish swims"] {
            let t_off = eng_off
                .step(SensoryInput::Utterance {
                    lang: LanguageTag::en(),
                    text: text.to_string(),
                })
                .expect("step off");
            let t_on = eng_on
                .step(SensoryInput::Utterance {
                    lang: LanguageTag::en(),
                    text: text.to_string(),
                })
                .expect("step on");
            assert_eq!(t_off.affect, t_on.affect);
            assert_eq!(t_off.policy_probs, t_on.policy_probs);
        }
    }

    #[test]
    fn m_speedup_vram_eval_snapshot_isolates_ivf_dense_episodes_and_modalities() {
        let dim = 32;
        let vis = ModalityId::vision();
        let mk_vec = |seed: usize| -> Vec<f32> {
            l2_normalize(
                &(0..dim)
                    .map(|d| ((((d * 13 + seed * 29) % 41) as f32) - 20.0) / 20.0)
                    .collect::<Vec<_>>(),
            )
        };

        for use_ivf in [false, true] {
            let dev = Device::flex();
            let mut mem = AssociativeMemory::new(dim);
            let mut first_cid = ConceptId(0);
            for i in 0..48 {
                let cid = mem
                    .insert_concept(
                        SemanticCategory::PhysicalObject,
                        PartOfSpeech::Noun,
                        Some("test object".to_string()),
                        mk_vec(i + 1),
                        None,
                        1,
                    )
                    .expect("insert concept");
                if i == 0 {
                    first_cid = cid;
                }
                if i < 6 {
                    mem.set_modality_prototype(cid, vis.clone(), mk_vec(100 + i))
                        .expect("set modality proto");
                }
            }
            mem.store_episodic_trace(mk_vec(200), vec![(first_cid, 1.0)], 0.5, 1_700_000_000);
            if use_ivf {
                mem.compact_to_quantized_i8();
            }

            let ws_cfg = WorkspaceConfig {
                num_slots: 4,
                dim,
                ..Default::default()
            };
            let mut eng = CognitiveEngine::new(
                WorkspaceModel::new(&ws_cfg, &dev),
                mem,
                ws_cfg,
                dev,
            );

            let q_sem = mk_vec(1);
            let q_vis = mk_vec(100);
            let q_ep = mk_vec(200);
            let base_sem = eng.vram_index().search_semantic_topk(&q_sem, 5, -1.0).expect("sem");
            let base_vis = eng
                .vram_index()
                .search_modality_topk(&vis, &q_vis, 5, -1.0)
                .expect("vis");
            let base_ep = eng.vram_index().hopfield_retrieve(&q_ep, 8.0).expect("ep");
            let base_synced = eng.vram_index().synced_concepts();
            let (base_lists, base_r2c) = {
                let (l, r) = eng.vram_index().ivf_lists_snapshot();
                (l.to_vec(), r.to_vec())
            };

            let snap = eng.snapshot_for_eval();

            // Mutate live memory AND vram_index across concepts, modified rows, modalities, and episodes.
            let extra_cid = eng
                .memory
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some("added".to_string()),
                    mk_vec(1),
                    None,
                    2,
                )
                .expect("extra concept");
            eng.memory.set_concept_embedding(first_cid, mk_vec(999));
            eng.memory
                .set_modality_prototype(extra_cid, vis.clone(), mk_vec(100))
                .expect("set extra modality proto");
            eng.memory
                .set_modality_prototype(first_cid, vis.clone(), mk_vec(888))
                .expect("overwrite modality proto");
            eng.vram_index.sync_new_concepts(&eng.memory);
            eng.vram_index.sync_modified_rows(&mut eng.memory);
            eng.vram_index.push_episode_with_timestamp(&mk_vec(777), 1_700_000_100);

            // Restore TWICE to verify `EngineEvalSnapshot::clone()` isolation too.
            for pass in 0..2 {
                eng.restore_from_eval_snapshot(snap.clone());
                let sem = eng.vram_index().search_semantic_topk(&q_sem, 5, -1.0).expect("sem");
                let vis_r = eng
                    .vram_index()
                    .search_modality_topk(&vis, &q_vis, 5, -1.0)
                    .expect("vis");
                let ep = eng.vram_index().hopfield_retrieve(&q_ep, 8.0).expect("ep");
                let fresh = VramMemoryIndex::new_from_memory(
                    eng.memory(),
                    2048usize.max(eng.memory().episode_count()),
                    eng.device().clone(),
                );
                let fresh_sem = fresh.search_semantic_topk(&q_sem, 5, -1.0).expect("fresh sem");
                let (lists, r2c) = eng.vram_index().ivf_lists_snapshot();
                assert_eq!(eng.vram_index().synced_concepts(), base_synced, "use_ivf={use_ivf} pass={pass}");
                assert_eq!(lists, base_lists.as_slice(), "use_ivf={use_ivf} pass={pass} ivf_lists");
                assert_eq!(r2c, base_r2c.as_slice(), "use_ivf={use_ivf} pass={pass} row_to_cluster");
                assert_eq!(sem, base_sem, "use_ivf={use_ivf} pass={pass} sem vs base");
                assert_eq!(sem, fresh_sem, "use_ivf={use_ivf} pass={pass} sem vs fresh");
                assert_eq!(vis_r, base_vis, "use_ivf={use_ivf} pass={pass} vis vs base");
                assert_eq!(ep.len(), base_ep.len());
                for (a, b) in ep.iter().zip(base_ep.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "use_ivf={use_ivf} pass={pass} ep drift");
                }
                // Re-mutate after first restore to confirm `snap` itself was not aliased.
                if pass == 0 {
                    eng.memory.set_concept_embedding(first_cid, mk_vec(555));
                    eng.vram_index.sync_modified_rows(&mut eng.memory);
                    eng.vram_index.push_episode_with_timestamp(&mk_vec(666), 1_700_000_200);
                }
            }
        }
    }
}

/// Private neuromodulatory meta-parameter broadcast module (`M81`, `D-065`, `R-186`, `R-187`, `R-215`).
/// Compile-time private to `engine.rs` so policies, specialists, and planners can never read `MetaParams`.
mod affect_meta {
    use neuroaxis_core::AffectSnapshot;

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(super) struct MetaParams {
        plasticity_gain: f32,
        replay_count_scale: f32,
        exploration_temperature: f32,
        planner_horizon_delta: i8,
    }

    impl Default for MetaParams {
        fn default() -> Self {
            Self {
                plasticity_gain: 1.0,
                replay_count_scale: 1.0,
                exploration_temperature: 1.0,
                planner_horizon_delta: 0,
            }
        }
    }

    impl MetaParams {
        pub(super) fn plasticity_gain(self) -> f32 {
            self.plasticity_gain
        }
        pub(super) fn replay_count_scale(self) -> f32 {
            self.replay_count_scale
        }
        #[cfg(test)]
        pub(super) fn exploration_temperature(self) -> f32 {
            self.exploration_temperature
        }
        #[cfg(test)]
        pub(super) fn planner_horizon_delta(self) -> i8 {
            self.planner_horizon_delta
        }
    }

    #[derive(Debug, Clone, Default)]
    pub(super) struct AffectMetaModulator {
        rolling_surprise_ema: f32,
        last: MetaParams,
    }

    impl AffectMetaModulator {
        pub(super) fn current(&self) -> MetaParams {
            self.last
        }

        pub(super) fn update(&mut self, snap: &AffectSnapshot, prediction_surprise: f32) -> MetaParams {
            let s = if prediction_surprise.is_finite() {
                prediction_surprise.clamp(0.0, 5.0)
            } else {
                0.0
            };
            const ALPHA: f32 = 0.15;
            self.rolling_surprise_ema = (self.rolling_surprise_ema + ALPHA * (s - self.rolling_surprise_ema)).clamp(0.0, 5.0);
            let unexpected = (s - self.rolling_surprise_ema).clamp(0.0, 2.0);
            let plasticity_gain = (1.0 + 0.35 * snap.learning_progress + 0.15 * unexpected
                - 0.35 * snap.overload_pain
                - 0.25 * snap.fatigue)
                .clamp(0.50, 1.50);
            let replay_count_scale = (1.0 + 0.45 * snap.fatigue + 0.20 * self.rolling_surprise_ema.min(1.0)
                - 0.20 * snap.boredom)
                .clamp(0.50, 1.50);
            let exploration_temperature = (1.0 + 0.35 * snap.boredom - 0.30 * snap.pain).clamp(0.70, 1.40);
            let planner_horizon_delta = if snap.overload_pain > 0.25 || snap.resource_pressure > 0.75 {
                -1
            } else if snap.pain < 0.10 && snap.empowerment > 0.60 && snap.fatigue < 0.50 {
                1
            } else {
                0
            };
            let params = MetaParams {
                plasticity_gain,
                replay_count_scale,
                exploration_temperature,
                planner_horizon_delta,
            };
            self.last = params;
            params
        }
    }
}
