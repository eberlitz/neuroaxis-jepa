//! Continuous real-time background cognitive runtime (`CognitiveRuntime` + `RuntimeHandle`),
//! decoupling the endless internal stream of consciousness from synchronous callers and
//! downstream [`OutputPipeline`](crate::output_pipeline::OutputPipeline) consumers.

use std::collections::{BTreeMap, VecDeque};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use neuroaxis_core::{
    AffectSnapshot, CognitiveAction, ConceptId, EegPacket, LanguageTag, ModalityId, MotorCommand,
    NmiSignal, PartOfSpeech, PolicyActionKind, RuntimeMemoryStats, SensoryFrame, SensoryInput,
    SkillId, ThoughtState,
};

use crate::audio_spatial::AcousticDetailEntry;
use crate::code_sandbox::{
    CodeRealizerPipeline, CodeRealizerStats, CodeSynthesisOutcome, SandboxedCodeVerifier,
    SandboxedVerifyResult,
};
use crate::encoder_alignment::AnchorPair;
use crate::engine::{CognitiveEngine, ThoughtLearningReport};
use crate::model::WorkspaceError;
use crate::output_pipeline::{
    ChannelOutputSubscriber, EegOutputSubscriber, OutputPipeline, OutputSubscriber,
};
use crate::perceptual_adapter::HostAdapterCache;
use crate::session::{
    IncrementalSaveReport, SessionPaths, save_incremental_session, save_live_session,
};
use crate::system1::CompiledS1Skill;
use neuroaxis_memory::{IngestionCursorStore, RelationSource, WalConfig};
use serde::{Deserialize, Serialize};

/// Execution configuration for the autonomous background cognitive stream.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeConfig {
    pub tick_hz: f32,
    pub start_paused: bool,
    pub max_batch_frames: usize,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            tick_hz: 10.0,
            start_paused: false,
            max_batch_frames: 8,
        }
    }
}

/// Live timing and tick counters reported by [`RuntimeHandle::stats`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLoopStats {
    pub total_ticks: u64,
    pub idle_ticks: u64,
    pub stimulus_ticks: u64,
    pub mean_step_ms: f64,
    pub steady_step_ms: f64,
    pub max_step_ms: f64,
    pub paused: bool,
    pub tick_hz: f32,
    pub epoch: u64,
    pub sleep_cycles: u64,
}

/// Serializable summary of one lexical concept for live CLI/IPC inspection (`/inspect`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptInspection {
    pub concept_id: ConceptId,
    pub label: String,
    pub category: String,
    pub pos: String,
    pub provisional: bool,
    pub nameless: bool,
    pub definition: Option<String>,
    pub relations: Vec<(String, ConceptId, String, f32)>,
    pub neighbors: Vec<(ConceptId, String, f32)>,
    #[serde(default)]
    pub alternate_senses: Vec<(ConceptId, String, String)>,
    #[serde(default)]
    pub exercise_count: u32,
    #[serde(default)]
    pub stability: f32,
    #[serde(default)]
    pub entrenchment: f32,
}

/// Serializable snapshot of `CognitiveEngine` memory, plasticity, and per-domain retention state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeEngineSnapshot {
    pub epoch: u64,
    pub sleep_cycles: u64,
    pub preferred_lang: LanguageTag,
    pub concepts: usize,
    pub nameless: usize,
    pub merged: usize,
    pub synapses: usize,
    pub mean_degree: f32,
    pub max_degree: usize,
    pub episodes: usize,
    pub emergent_categories: Vec<(String, usize)>,
    pub dynamic_specialists: usize,
    pub quarantined: usize,
    pub retention_rollbacks: u64,
    pub jepa_updates: u64,
    pub policy_updates: u64,
    pub pending_feedback: usize,
    pub vram_mib: f64,
    pub concept_dim: usize,
    pub has_speech_decoder: bool,
    pub worst_domain_retention: Option<f32>,
    pub worst_domain: Option<String>,
    #[serde(default)]
    pub domain_retentions: BTreeMap<String, f32>,
    #[serde(default)]
    pub perceptual_adapter_updates: u64,
    #[serde(default)]
    pub host_fast_path_enabled: bool,
    #[serde(default)]
    pub has_output_router: bool,
    #[serde(default)]
    pub affect: AffectSnapshot,
    #[serde(default)]
    pub acoustic_detail_entries: usize,
    #[serde(default)]
    pub online_micro_adapt_updates: u64,
    #[serde(default)]
    pub s1_nmi_handled: u64,
    #[serde(default)]
    pub text_detail_entries: usize,
    #[serde(default)]
    pub text_focus_activations: u64,
    #[serde(default)]
    pub grammar_rule_count: usize,
    #[serde(default)]
    pub deep_sleep_cycles: u64,
    #[serde(default)]
    pub distilled_rules_count: usize,
    #[serde(default)]
    pub workspace_profile: String,
    #[serde(default)]
    pub num_slots: usize,
    #[serde(default)]
    pub execution_mode: neuroaxis_core::ExecutionMode,
    #[serde(default)]
    pub last_think_steps: usize,
    #[serde(default)]
    pub has_code_realizer: bool,
    #[serde(default)]
    pub code_realizer_stats: CodeRealizerStats,
    #[serde(default)]
    pub episodic_chapters: usize,
    #[serde(default)]
    pub total_evicted_episodes: u64,
    #[serde(default)]
    pub epistemic_dispersion: f32,
}

type ThoughtReplyTx = mpsc::Sender<Result<ThoughtState, WorkspaceError>>;
type QueuedInput = (SensoryInput, RelationSource, Option<ThoughtReplyTx>);

/// Asynchronous commands accepted by the background cognitive loop.
pub enum RuntimeCommand {
    Input(SensoryInput),
    Frame(SensoryFrame),
    StepAndWait {
        input: SensoryInput,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    },
    StudyStepAndWait {
        input: SensoryInput,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    },
    StepParagraphAndWait {
        lang: LanguageTag,
        text: String,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    },
    StudyStepParagraphAndWait {
        lang: LanguageTag,
        text: String,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    },
    SetCorpusStudyMode(bool),
    EndDocumentBoundary {
        reply: mpsc::Sender<()>,
    },
    TriggerSleep {
        ticks: usize,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    },
    ThinkSilently {
        open_gaps: Vec<ConceptId>,
        reply: mpsc::Sender<ThoughtLearningReport>,
    },
    RehearseInImagination {
        max_rollouts: usize,
        reply: mpsc::Sender<crate::engine::RehearsalReport>,
    },
    ConsolidateStyleAdaptersInSleep {
        ckpt_dir: PathBuf,
        data_root: PathBuf,
        session_dir: PathBuf,
        cfg: crate::style_consolidation::SleepStyleConsolidationConfig,
        reply: mpsc::Sender<
            Result<
                Option<crate::style_consolidation::SleepStyleConsolidationReport>,
                WorkspaceError,
            >,
        >,
    },
    RuminateDiscourseBackground {
        lang: LanguageTag,
        seed_text: String,
        reply: mpsc::Sender<Result<usize, WorkspaceError>>,
    },
    TryMentalSketch {
        turn_id: u64,
        modality: crate::multimodal_monitor::SketchModality,
        uncertainty: f32,
        target_z: Vec<f32>,
        reply: mpsc::Sender<Result<bool, WorkspaceError>>,
    },
    TryDeliberativeMentalSketch {
        turn_id: u64,
        uncertainty: f32,
        target_z: Option<Vec<f32>>,
        reply: mpsc::Sender<Result<bool, WorkspaceError>>,
    },
    SetPreferredLang(LanguageTag),
    BindTranslation {
        source_lang: LanguageTag,
        source_word: String,
        target_lang: LanguageTag,
        target_word: String,
        pos_hint: Option<PartOfSpeech>,
        reply: mpsc::Sender<Option<ConceptId>>,
    },
    TeachIdentity {
        a: ConceptId,
        b: ConceptId,
        reply: mpsc::Sender<bool>,
    },
    ResolveConceptRef {
        query: String,
        reply: mpsc::Sender<Option<ConceptId>>,
    },
    RecordFeedback {
        preferred: Option<PolicyActionKind>,
        reward: f32,
        reply: mpsc::Sender<bool>,
    },
    RecordMotorCommand(MotorCommand),
    RecordAcousticDetail(AcousticDetailEntry),
    HandleS1Nmi(NmiSignal),
    CompileS1SkillIfReady {
        skill_id: SkillId,
        min_demos: usize,
        min_agreement: f32,
        reply: mpsc::Sender<Result<Option<CompiledS1Skill>, WorkspaceError>>,
    },
    HotSwapEncoder {
        modality: ModalityId,
        anchors: Vec<AnchorPair>,
        spectral_rank: Option<usize>,
        reply: mpsc::Sender<Result<usize, WorkspaceError>>,
    },
    QueryVisualLabels {
        reply: mpsc::Sender<Vec<(ConceptId, String)>>,
    },
    QueryVisualPrototype {
        cid: ConceptId,
        reply: mpsc::Sender<Option<Vec<f32>>>,
    },
    QueryConceptEmbedding {
        cid: ConceptId,
        modality: Option<ModalityId>,
        reply: mpsc::Sender<Option<(ConceptId, String, Vec<f32>)>>,
    },
    QueryHostAdapterCache {
        modality: ModalityId,
        reply: mpsc::Sender<Option<HostAdapterCache>>,
    },
    SaveSession {
        session_dir: PathBuf,
        reply: mpsc::Sender<Result<SessionPaths, WorkspaceError>>,
    },
    SaveIncrementalCheckpoint {
        session_dir: PathBuf,
        wal_cfg: WalConfig,
        reply: mpsc::Sender<Result<IncrementalSaveReport, WorkspaceError>>,
    },
    SaveIncrementalCheckpointWithCursors {
        session_dir: PathBuf,
        cursors: IngestionCursorStore,
        wal_cfg: WalConfig,
        reply: mpsc::Sender<Result<IncrementalSaveReport, WorkspaceError>>,
    },
    InspectWord {
        word: String,
        reply: mpsc::Sender<Option<ConceptInspection>>,
    },
    GetEngineSnapshot {
        reply: mpsc::Sender<RuntimeEngineSnapshot>,
    },
    AttachSubscriber(Box<dyn OutputSubscriber>),
    AttachCodeRealizer(Box<CodeRealizerPipeline>),
    SetAgentCommandsEnabled(bool),
    RecordVerifiedDialogueTurn(Box<crate::thought_realizer::VerifiedReplyMeta>),
    VerifyThoughtWithCode {
        triple: neuroaxis_memory::RelationTriple,
        lang_id: String,
        code: String,
        test_harness: String,
        reply: mpsc::Sender<Result<(SandboxedVerifyResult, Option<bool>), WorkspaceError>>,
    },
    SynthesizeCode {
        task_name: String,
        lang: String,
        goal: String,
        template_src: String,
        symbol_table: Vec<String>,
        test_harness: String,
        reply: mpsc::Sender<Result<CodeSynthesisOutcome, WorkspaceError>>,
    },
    RepairCode {
        task_name: String,
        lang: String,
        goal: String,
        broken_code: String,
        symbol_table: Vec<String>,
        test_harness: String,
        reply: mpsc::Sender<Result<CodeSynthesisOutcome, WorkspaceError>>,
    },
    SetPaused(bool),
    SetTickHz(f32),
    SetHostFastPath(bool),
    SetResourcePressure(f32),
    ObserveSpokenAudio {
        speaker_embedding: Vec<f32>,
        pcm: Vec<f32>,
        sample_rate: u32,
        voiced_secs: f32,
    },
    ResetStats {
        reply: mpsc::Sender<()>,
    },
    GetStats {
        reply: mpsc::Sender<RuntimeLoopStats>,
    },
    Shutdown,
}

/// Thread-safe, clonable handle used by CLI, sensors, UI, and actuators to feed inputs into
/// and attach [`OutputPipeline`] subscribers onto a running [`CognitiveRuntime`].
#[derive(Clone)]
pub struct RuntimeHandle {
    tx: mpsc::Sender<RuntimeCommand>,
    running: Arc<AtomicBool>,
}

fn stopped_err() -> WorkspaceError {
    WorkspaceError::InvalidConfig("cognitive runtime worker is stopped".to_string())
}

impl RuntimeHandle {
    /// Returns `true` while the background neural worker thread is alive.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn send_cmd(&self, cmd: RuntimeCommand) -> Result<(), WorkspaceError> {
        self.tx.send(cmd).map_err(|_| stopped_err())
    }

    /// Non-blocking enqueue of any [`SensoryInput`].
    pub fn send_input(&self, input: SensoryInput) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::Input(input))
    }

    /// Non-blocking enqueue of a single [`SensoryFrame`] (automatically coalesced into [`SensoryInput::MultiFrame`] if concurrent frames arrive together).
    pub fn send_frame(&self, frame: SensoryFrame) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::Frame(frame))
    }

    /// Updates preferred verbal output/recall language on the running engine.
    pub fn set_preferred_lang(&self, lang: LanguageTag) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetPreferredLang(lang))
    }

    /// Pauses (`true`) or resumes (`false`) autonomous background `Idle` ticking.
    pub fn set_paused(&self, paused: bool) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetPaused(paused))
    }

    /// Adjusts background ticking cadence (`tick_hz`) live.
    pub fn set_tick_hz(&self, tick_hz: f32) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetTickHz(tick_hz))
    }

    /// Toggles the zero-stall `B=1` host CPU fast-path on the live cognitive worker thread.
    pub fn set_host_fast_path(&self, enabled: bool) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetHostFastPath(enabled))
    }

    /// Updates the smoothed compute-interoception resource pressure in `[0.0, 1.0]` (`M68`).
    pub fn set_resource_pressure(&self, pressure: f32) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetResourcePressure(pressure))
    }

    /// Attaches an already-constructed [`OutputSubscriber`] to the live runtime broadcast.
    pub fn attach_subscriber(&self, sub: Box<dyn OutputSubscriber>) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::AttachSubscriber(sub))
    }

    /// Attaches a decoupled [`OutputPipeline`] and returns its non-blocking `mpsc::Receiver`.
    pub fn attach_pipeline<P: OutputPipeline + 'static>(
        &self,
        pipeline: P,
    ) -> Result<mpsc::Receiver<P::Output>, WorkspaceError> {
        let (tx, rx) = mpsc::channel();
        let sub = Box::new(ChannelOutputSubscriber::new(pipeline, tx));
        self.attach_subscriber(sub)?;
        Ok(rx)
    }

    /// Attaches an [`EegOutputSubscriber`] carrying live graph & telemetry snapshots for UI/tools.
    pub fn attach_eeg_pipeline(&self) -> Result<mpsc::Receiver<EegPacket>, WorkspaceError> {
        let (sub, rx) = EegOutputSubscriber::channel();
        self.attach_subscriber(Box::new(sub))?;
        Ok(rx)
    }

    /// Enqueues an interactive input (`RelationSource::HumanDirect`) and blocks until completed.
    pub fn step_and_wait(&self, input: SensoryInput) -> Result<ThoughtState, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::StepAndWait { input, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Enqueues an unattended study input (`RelationSource::Corpus`) and blocks until completed.
    pub fn study_step_and_wait(&self, input: SensoryInput) -> Result<ThoughtState, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::StudyStepAndWait { input, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Processes a multi-clause interactive paragraph (`RelationSource::HumanDirect`).
    pub fn step_paragraph_and_wait(
        &self,
        lang: LanguageTag,
        text: String,
    ) -> Result<ThoughtState, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::StepParagraphAndWait { lang, text, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Processes a multi-clause unattended corpus study paragraph (`RelationSource::Corpus`).
    pub fn study_step_paragraph_and_wait(
        &self,
        lang: LanguageTag,
        text: String,
    ) -> Result<ThoughtState, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::StudyStepParagraphAndWait { lang, text, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Toggles default unattended corpus provenance mode for queued/idle steps.
    pub fn set_corpus_study_mode(&self, enabled: bool) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetCorpusStudyMode(enabled))
    }

    /// Flushes queued work and resets document-scoped transient state at a topic/document boundary.
    pub fn end_document_boundary(&self) -> Result<(), WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::EndDocumentBoundary { reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Runs `ticks` consecutive `Idle` sleep consolidation steps and returns the final [`ThoughtState`].
    pub fn trigger_sleep(&self, ticks: usize) -> Result<ThoughtState, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::TriggerSleep { ticks, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Runs one idle pass of silent thinking on the live mind (`M114`).
    pub fn think_silently(
        &self,
        open_gaps: Vec<ConceptId>,
    ) -> Result<ThoughtLearningReport, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::ThinkSilently { open_gaps, reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Runs a bounded, quarantined `M114` mental rehearsal pass on the live mind (`P1-B`).
    pub fn rehearse_in_imagination(
        &self,
        max_rollouts: usize,
    ) -> Result<crate::engine::RehearsalReport, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::RehearseInImagination {
            max_rollouts,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Runs `M112` sleep style adapter & halting consolidation on the runtime thread only when
    /// `StyleRecastState` has pending recasts or halting feedback. Returns `Ok(None)` immediately
    /// when nothing is pending (zero overhead, zero disk I/O).
    pub fn consolidate_style_adapters_in_sleep(
        &self,
        ckpt_dir: PathBuf,
        data_root: PathBuf,
        session_dir: PathBuf,
        cfg: crate::style_consolidation::SleepStyleConsolidationConfig,
    ) -> Result<Option<crate::style_consolidation::SleepStyleConsolidationReport>, WorkspaceError>
    {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::ConsolidateStyleAdaptersInSleep {
            ckpt_dir,
            data_root,
            session_dir,
            cfg,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Runs one strictly read-only DMN discourse rumination rollout (`M109`, `is_imagination = true`,
    /// `0` memory/affect mutations). Returns the number of trajectory steps produced.
    pub fn ruminate_discourse_background(
        &self,
        lang: LanguageTag,
        seed_text: String,
    ) -> Result<usize, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::RuminateDiscourseBackground {
            lang,
            seed_text,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Triggers a selective, cooldown-bounded, uncertainty-gated read-only mental sketch (`M113`)
    /// and feeds any accepted recalled concepts into `learn_from_mental_sketch` (`0` raw sensory writes).
    pub fn try_mental_sketch(
        &self,
        turn_id: u64,
        modality: crate::multimodal_monitor::SketchModality,
        uncertainty: f32,
        target_z: Vec<f32>,
    ) -> Result<bool, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::TryMentalSketch {
            turn_id,
            modality,
            uncertainty,
            target_z,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Triggers a System-2 deliberative mental sketch gated by `OutputRouter` / episodic modality
    /// provenance (`M123-7`). When `target_z` is `None`, reads `engine.workspace_summary()`.
    pub fn try_deliberative_mental_sketch(
        &self,
        turn_id: u64,
        uncertainty: f32,
        target_z: Option<Vec<f32>>,
    ) -> Result<bool, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::TryDeliberativeMentalSketch {
            turn_id,
            uncertainty,
            target_z,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Online bilingual lexical binding without duplicates (`bind_translation_online`).
    pub fn bind_translation(
        &self,
        source_lang: LanguageTag,
        source_word: String,
        target_lang: LanguageTag,
        target_word: String,
        pos_hint: Option<PartOfSpeech>,
    ) -> Result<Option<ConceptId>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::BindTranslation {
            source_lang,
            source_word,
            target_lang,
            target_word,
            pos_hint,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Explicitly marks `a` and `b` as identical referents to be unified during sleep.
    pub fn teach_identity(&self, a: ConceptId, b: ConceptId) -> Result<bool, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::TeachIdentity { a, b, reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Resolves a string like `"C4073"` or a word lemma into a canonical [`ConceptId`].
    pub fn resolve_concept_ref(&self, query: &str) -> Result<Option<ConceptId>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::ResolveConceptRef {
            query: query.to_string(),
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Records explicit policy reinforcement feedback for the latest epoch context.
    pub fn record_feedback(
        &self,
        preferred: Option<PolicyActionKind>,
        reward: f32,
    ) -> Result<bool, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::RecordFeedback {
            preferred,
            reward,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Records the latest executed [`MotorCommand`] so the next workspace step receives
    /// live `action_cond` modulation.
    pub fn record_motor_command(&self, cmd: MotorCommand) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::RecordMotorCommand(cmd))
    }

    /// Returns all `(ConceptId, label)` pairs currently having visual prototypes.
    pub fn query_visual_labels(&self) -> Result<Vec<(ConceptId, String)>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::QueryVisualLabels { reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Retrieves a stored normalized visual prototype vector for `cid` if present.
    pub fn query_visual_prototype(&self, cid: ConceptId) -> Result<Option<Vec<f32>>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::QueryVisualPrototype { cid, reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Retrieves canonical ID, preferred-language label, and `dim`-vector for `cid`
    /// (preferring `modality` prototype when supplied and falling back to concept embedding).
    pub fn query_concept_embedding(
        &self,
        cid: ConceptId,
        modality: Option<ModalityId>,
    ) -> Result<Option<(ConceptId, String, Vec<f32>)>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::QueryConceptEmbedding {
            cid,
            modality,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Clones the host CPU mirror of the sleep-consolidated perceptual adapter for `modality`, if initialized.
    pub fn query_host_adapter_cache(
        &self,
        modality: ModalityId,
    ) -> Result<Option<HostAdapterCache>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::QueryHostAdapterCache { modality, reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Atomically saves the live session from the runtime thread.
    pub fn save_session(&self, session_dir: PathBuf) -> Result<SessionPaths, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::SaveSession { session_dir, reply })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Appends an incremental WAL delta checkpoint from the runtime thread without blocking ticks.
    pub fn save_incremental_checkpoint(
        &self,
        session_dir: PathBuf,
        wal_cfg: WalConfig,
    ) -> Result<IncrementalSaveReport, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::SaveIncrementalCheckpoint {
            session_dir,
            wal_cfg,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Appends an incremental WAL delta checkpoint alongside persistent dataset ingestion cursors (`cursors.json`).
    pub fn save_incremental_checkpoint_with_cursors(
        &self,
        session_dir: PathBuf,
        cursors: IngestionCursorStore,
        wal_cfg: WalConfig,
    ) -> Result<IncrementalSaveReport, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::SaveIncrementalCheckpointWithCursors {
            session_dir,
            cursors,
            wal_cfg,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Looks up detailed lexical/relational inspection info for `word` (or `C<id>`).
    pub fn inspect_word(&self, word: &str) -> Result<Option<ConceptInspection>, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::InspectWord {
            word: word.to_string(),
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Captures a serializable snapshot of engine memory, plasticity, and per-domain retention state.
    pub fn engine_snapshot(&self) -> Result<RuntimeEngineSnapshot, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::GetEngineSnapshot { reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Resets cumulative tick and latency counters cleanly on the worker thread.
    pub fn reset_stats(&self) -> Result<(), WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::ResetStats { reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Queries live loop timing and tick statistics.
    pub fn stats(&self) -> Result<RuntimeLoopStats, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::GetStats { reply })?;
        rx.recv().map_err(|_| stopped_err())
    }

    /// Records a Plane-3 [`AcousticDetailEntry`] into the engine's detached detail bank (`M40`).
    pub fn record_acoustic_detail(&self, entry: AcousticDetailEntry) -> Result<(), WorkspaceError> {
        self.tx
            .send(RuntimeCommand::RecordAcousticDetail(entry))
            .map_err(|_| stopped_err())
    }

    /// Identifies/mints a live speaker (`M79`) and updates heard-prosody ToM baseline (`M80`).
    pub fn observe_spoken_audio(
        &self,
        speaker_embedding: Vec<f32>,
        pcm: Vec<f32>,
        sample_rate: u32,
        voiced_secs: f32,
    ) -> Result<(), WorkspaceError> {
        self.tx
            .send(RuntimeCommand::ObserveSpokenAudio {
                speaker_embedding,
                pcm,
                sample_rate,
                voiced_secs,
            })
            .map_err(|_| stopped_err())
    }

    /// Forwards a live System-1 [`NmiSignal`] interrupt into System 2 (`M40`).
    pub fn handle_s1_nmi(&self, nmi: NmiSignal) -> Result<(), WorkspaceError> {
        self.tx
            .send(RuntimeCommand::HandleS1Nmi(nmi))
            .map_err(|_| stopped_err())
    }

    /// Attempts offline S2→S1 skill compilation from buffered demonstrations (`M40`).
    pub fn compile_s1_skill_if_ready(
        &self,
        skill_id: SkillId,
        min_demos: usize,
        min_agreement: f32,
    ) -> Result<Option<CompiledS1Skill>, WorkspaceError> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(RuntimeCommand::CompileS1SkillIfReady {
                skill_id,
                min_demos,
                min_agreement,
                reply: tx,
            })
            .map_err(|_| stopped_err())?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Hot-swaps an external encoder for `modality` without core retraining (`M40`).
    pub fn hot_swap_encoder(
        &self,
        modality: ModalityId,
        anchors: Vec<AnchorPair>,
        spectral_rank: Option<usize>,
    ) -> Result<usize, WorkspaceError> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(RuntimeCommand::HotSwapEncoder {
                modality,
                anchors,
                spectral_rank,
                reply: tx,
            })
            .map_err(|_| stopped_err())?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Attaches an optional unified `136.5M` [`CodeRealizerPipeline`] onto the runtime.
    pub fn attach_code_realizer(&self, pipe: CodeRealizerPipeline) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::AttachCodeRealizer(Box::new(pipe)))
    }

    /// Forwards a verified live dialogue reply for `M100` quarantine (`D-096`).
    pub fn record_verified_dialogue_turn(
        &self,
        meta: crate::thought_realizer::VerifiedReplyMeta,
    ) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::RecordVerifiedDialogueTurn(Box::new(meta)))
    }

    /// Enables or disables sandboxed code hypothesis verification (`verify_thought_with_code`).
    pub fn set_agent_commands_enabled(&self, enabled: bool) -> Result<(), WorkspaceError> {
        self.send_cmd(RuntimeCommand::SetAgentCommandsEnabled(enabled))
    }

    /// Runs `CognitiveEngine::verify_thought_with_code` against `SandboxedCodeVerifier` when
    /// `enable_agent_commands == true` (strictly blocked by default, `M140-1`).
    pub fn verify_thought_with_code(
        &self,
        triple: neuroaxis_memory::RelationTriple,
        lang_id: String,
        code: String,
        test_harness: String,
    ) -> Result<(SandboxedVerifyResult, Option<bool>), WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::VerifyThoughtWithCode {
            triple,
            lang_id,
            code,
            test_harness,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Runs scoped polyglot code synthesis & compiler-guided repair on the attached
    /// [`CodeRealizerPipeline`] (languages from `config/code_langs.json`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_code(
        &self,
        task_name: String,
        lang: String,
        goal: String,
        template_src: String,
        symbol_table: Vec<String>,
        test_harness: String,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::SynthesizeCode {
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Runs zero-hint raw broken-code repair on the attached [`CodeRealizerPipeline`].
    #[allow(clippy::too_many_arguments)]
    pub fn repair_code(
        &self,
        task_name: String,
        lang: String,
        goal: String,
        broken_code: String,
        symbol_table: Vec<String>,
        test_harness: String,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        let (reply, rx) = mpsc::channel();
        self.send_cmd(RuntimeCommand::RepairCode {
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
            reply,
        })?;
        rx.recv().map_err(|_| stopped_err())?
    }

    /// Signals the background loop to exit gracefully.
    pub fn shutdown_signal(&self) {
        let _ = self.tx.send(RuntimeCommand::Shutdown);
    }
}

/// Endless real-time cognitive runtime running [`CognitiveEngine`] on a dedicated background
/// thread while broadcasting [`ThoughtState`] downstream to pluggable [`OutputPipeline`]s.
pub struct CognitiveRuntime {
    handle: RuntimeHandle,
    join_handle: Option<JoinHandle<CognitiveEngine>>,
}

struct RuntimeWorkerState {
    config: RuntimeConfig,
    paused: bool,
    tick_hz: f32,
    next_tick_at: Instant,
    start_time: Instant,
    total_ticks: u64,
    idle_ticks: u64,
    stimulus_ticks: u64,
    total_step_ms: f64,
    steady_ticks: u64,
    steady_step_ms_sum: f64,
    max_step_ms: f64,
    cached_nameless: usize,
    cached_synapses: usize,
    cached_max_deg: usize,
    subscribers: Vec<Box<dyn OutputSubscriber>>,
    code_realizer: Option<CodeRealizerPipeline>,
    enable_agent_commands: bool,
    queued_inputs: VecDeque<QueuedInput>,
    queued_frames: VecDeque<SensoryFrame>,
    last_epistemic_dispersion: f32,
}

impl RuntimeWorkerState {
    fn tick_period(&self) -> Duration {
        if self.tick_hz <= 0.0 || !self.tick_hz.is_finite() {
            Duration::ZERO
        } else {
            let hz = f64::from(self.tick_hz.clamp(0.5, 200.0));
            Duration::from_secs_f64(1.0 / hz)
        }
    }

    fn build_thought_state(
        &mut self,
        engine: &CognitiveEngine,
        telemetry: neuroaxis_core::EpochTelemetry,
        is_idle: bool,
        step_latency_ms: f64,
    ) -> ThoughtState {
        let mem = engine.memory();
        let structural_change = telemetry.actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::UnifyConcepts { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                    | CognitiveAction::InducePerceptualConcept { .. }
                    | CognitiveAction::InduceConcept { .. }
                    | CognitiveAction::LearnRelation { .. }
                    | CognitiveAction::AskQuestion { .. }
                    | CognitiveAction::PruneQuarantine { .. }
                    | CognitiveAction::SleepRetentionCheck { .. }
                    | CognitiveAction::ReviseBelief { .. }
            )
        });
        if mem.concept_count() <= 16_384 || self.total_ticks <= 1 || structural_change {
            self.cached_nameless = mem.nameless_concept_count();
            self.cached_synapses = mem.total_synapse_count();
            self.cached_max_deg = mem.max_synapse_degree();
        }
        let ps = engine.plasticity_stats();
        ThoughtState {
            epoch: engine.epoch(),
            elapsed_ms: self.start_time.elapsed().as_millis() as u64,
            step_latency_ms,
            preferred_lang: engine.preferred_lang().clone(),
            is_idle,
            idle_streak: engine.idle_streak(),
            sleep_cycles: engine.sleep_cycles(),
            telemetry,
            context_state: engine.context_state().to_vec(),
            memory_stats: RuntimeMemoryStats {
                concept_count: mem.concept_count(),
                nameless_count: self.cached_nameless,
                merged_aliases: mem.merged_alias_count(),
                synapse_count: self.cached_synapses,
                max_synapse_degree: self.cached_max_deg,
                episode_count: mem.episode_count(),
                emergent_categories: mem.emergent_categories().len(),
                dynamic_specialists: engine.dynamic_specialist_count(),
                jepa_updates: ps.jepa_updates,
                policy_updates: ps.policy_updates,
                pending_jepa_windows: ps.pending_jepa_windows,
                pending_explicit_feedback: ps.pending_explicit_feedback,
                quarantined_count: mem.quarantined_count(),
                retention_rollbacks: engine.retention_rollbacks(),
            },
        }
    }

    fn record_and_broadcast(
        &mut self,
        engine: &CognitiveEngine,
        telemetry: neuroaxis_core::EpochTelemetry,
        is_idle: bool,
        step_ms: f64,
    ) -> ThoughtState {
        let is_sleep_consolidation = telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }));
        self.total_ticks = self.total_ticks.saturating_add(1);
        if is_idle {
            self.idle_ticks = self.idle_ticks.saturating_add(1);
        } else {
            self.stimulus_ticks = self.stimulus_ticks.saturating_add(1);
        }
        self.total_step_ms += step_ms;
        if !is_sleep_consolidation {
            self.steady_ticks = self.steady_ticks.saturating_add(1);
            self.steady_step_ms_sum += step_ms;
        }
        if step_ms > self.max_step_ms {
            self.max_step_ms = step_ms;
        }
        self.last_epistemic_dispersion = telemetry.epistemic_dispersion;
        let thought = self.build_thought_state(engine, telemetry, is_idle, step_ms);
        for sub in &mut self.subscribers {
            sub.on_epoch(&thought, engine);
        }
        thought
    }

    fn execute_one_step(
        &mut self,
        engine: &mut CognitiveEngine,
        input: SensoryInput,
        source: RelationSource,
        reply: Option<mpsc::Sender<Result<ThoughtState, WorkspaceError>>>,
    ) {
        let is_idle = matches!(&input, SensoryInput::Idle)
            || matches!(&input, SensoryInput::MultiFrame(fs) if fs.is_empty());
        let prev_study = engine.is_corpus_study_mode();
        if source == RelationSource::Corpus {
            engine.set_corpus_study_mode(true);
        }
        let t0 = Instant::now();
        let res = engine.step_with_source(input, source);
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

        match res {
            Ok(telemetry) => {
                let thought = self.record_and_broadcast(engine, telemetry, is_idle, step_ms);
                engine.set_corpus_study_mode(prev_study);
                if let Some(tx) = reply {
                    let _ = tx.send(Ok(thought));
                }
            }
            Err(err) => {
                engine.set_corpus_study_mode(prev_study);
                if let Some(tx) = reply {
                    let _ = tx.send(Err(err));
                }
            }
        }
    }

    fn flush_coalesced_frames(&mut self) {
        let max_batch = self.config.max_batch_frames.max(1);
        while !self.queued_frames.is_empty() {
            let take_n = self.queued_frames.len().min(max_batch);
            let mut batch = Vec::with_capacity(take_n);
            for _ in 0..take_n {
                if let Some(f) = self.queued_frames.pop_front() {
                    batch.push(f);
                }
            }
            if batch.len() == 1 {
                if let Some(f) = batch.into_iter().next() {
                    self.queued_inputs
                        .push_back((SensoryInput::PerceptualFrame(f), RelationSource::HumanDirect, None));
                }
            } else if !batch.is_empty() {
                self.queued_inputs
                    .push_back((SensoryInput::MultiFrame(batch), RelationSource::HumanDirect, None));
            }
        }
    }

    fn execute_paragraph_cmd(
        &mut self,
        engine: &mut CognitiveEngine,
        lang: LanguageTag,
        text: String,
        source: RelationSource,
        reply: mpsc::Sender<Result<ThoughtState, WorkspaceError>>,
    ) {
        self.flush_coalesced_frames();
        while let Some((pending_in, pending_src, pending_reply)) = self.queued_inputs.pop_front() {
            self.execute_one_step(engine, pending_in, pending_src, pending_reply);
        }
        let prev_study = engine.is_corpus_study_mode();
        if source == RelationSource::Corpus {
            engine.set_corpus_study_mode(true);
        }
        let t0 = Instant::now();
        let step_res = if source == RelationSource::HumanDirect {
            engine.step_user_turn(&lang, &text).map(|tel| vec![tel])
        } else {
            engine.step_paragraph_with_source(&lang, &text, source)
        };
        match step_res {
            Ok(telemetries) => {
                if telemetries.is_empty() {
                    self.execute_one_step(
                        engine,
                        SensoryInput::Utterance { lang, text },
                        source,
                        Some(reply),
                    );
                    engine.set_corpus_study_mode(prev_study);
                } else {
                    let per_clause_ms =
                        t0.elapsed().as_secs_f64() * 1000.0 / (telemetries.len() as f64);
                    let mut last_thought = None;
                    for telemetry in telemetries {
                        last_thought = Some(self.record_and_broadcast(
                            engine,
                            telemetry,
                            false,
                            per_clause_ms,
                        ));
                    }
                    engine.set_corpus_study_mode(prev_study);
                    if let Some(t) = last_thought {
                        let _ = reply.send(Ok(t));
                    } else {
                        let _ = reply.send(Err(WorkspaceError::InvalidConfig(
                            "paragraph step produced no thought".to_string(),
                        )));
                    }
                }
            }
            Err(err) => {
                engine.set_corpus_study_mode(prev_study);
                let _ = reply.send(Err(err));
            }
        }
    }

    fn handle_command(
        &mut self,
        engine: &mut CognitiveEngine,
        cmd: RuntimeCommand,
    ) -> ControlFlow<()> {
        match cmd {
            RuntimeCommand::Input(input) => {
                let src = engine.relation_source();
                self.queued_inputs.push_back((input, src, None));
            }
            RuntimeCommand::Frame(frame) => {
                self.queued_frames.push_back(frame);
            }
            RuntimeCommand::StepAndWait { input, reply } => {
                self.flush_coalesced_frames();
                self.queued_inputs
                    .push_back((input, RelationSource::HumanDirect, Some(reply)));
            }
            RuntimeCommand::StudyStepAndWait { input, reply } => {
                self.flush_coalesced_frames();
                self.queued_inputs
                    .push_back((input, RelationSource::Corpus, Some(reply)));
            }
            RuntimeCommand::StepParagraphAndWait { lang, text, reply } => {
                self.execute_paragraph_cmd(engine, lang, text, RelationSource::HumanDirect, reply);
            }
            RuntimeCommand::StudyStepParagraphAndWait { lang, text, reply } => {
                self.execute_paragraph_cmd(engine, lang, text, RelationSource::Corpus, reply);
            }
            RuntimeCommand::SetCorpusStudyMode(enabled) => {
                engine.set_corpus_study_mode(enabled);
            }
            RuntimeCommand::EndDocumentBoundary { reply } => {
                self.flush_coalesced_frames();
                while let Some((pending_in, pending_src, pending_reply)) =
                    self.queued_inputs.pop_front()
                {
                    self.execute_one_step(engine, pending_in, pending_src, pending_reply);
                }
                engine.end_document_boundary();
                let _ = reply.send(());
            }
            RuntimeCommand::TriggerSleep { ticks, reply } => {
                self.flush_coalesced_frames();
                while let Some((pending_in, pending_src, pending_reply)) =
                    self.queued_inputs.pop_front()
                {
                    self.execute_one_step(engine, pending_in, pending_src, pending_reply);
                }
                let n = ticks.max(1);
                let mut last_thought: Option<ThoughtState> = None;
                let mut first_err: Option<WorkspaceError> = None;
                for _ in 0..n {
                    let t0 = Instant::now();
                    match engine.step(SensoryInput::Idle) {
                        Ok(telemetry) => {
                            let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let thought =
                                self.record_and_broadcast(engine, telemetry, true, step_ms);
                            last_thought = Some(thought);
                        }
                        Err(err) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                            break;
                        }
                    }
                }
                if first_err.is_none() {
                    if let Some(pipe) = self.code_realizer.as_mut() {
                        pipe.consolidate_sleep_schemas();
                    }
                }
                if let Some(err) = first_err {
                    let _ = reply.send(Err(err));
                } else if let Some(t) = last_thought {
                    let _ = reply.send(Ok(t));
                } else {
                    let _ = reply.send(Err(WorkspaceError::InvalidConfig(
                        "sleep trigger produced no epoch".to_string(),
                    )));
                }
            }
            RuntimeCommand::SetPreferredLang(lang) => {
                engine.set_preferred_lang(lang);
            }
            RuntimeCommand::BindTranslation {
                source_lang,
                source_word,
                target_lang,
                target_word,
                pos_hint,
                reply,
            } => {
                let res = engine.memory_mut().bind_translation_online(
                    &source_lang,
                    &source_word,
                    &target_lang,
                    &target_word,
                    pos_hint,
                );
                let _ = reply.send(res);
            }
            RuntimeCommand::TeachIdentity { a, b, reply } => {
                let ok = engine.teach_identity(a, b);
                let _ = reply.send(ok);
            }
            RuntimeCommand::ResolveConceptRef { query, reply } => {
                let raw = query.trim();
                let cur_lang = engine.preferred_lang().clone();
                let mut found = None;
                let clean = raw.trim_start_matches('C').trim_start_matches('c');
                if let Ok(num) = clean.parse::<u32>() {
                    let cid = ConceptId(num);
                    if engine.memory().concept(cid).is_some() {
                        found = Some(cid);
                    }
                }
                if found.is_none() && !raw.is_empty() {
                    found = engine
                        .memory()
                        .resolve_lexeme(&cur_lang, raw)
                        .first()
                        .copied()
                        .or_else(|| {
                            engine
                                .memory()
                                .resolve_lexeme(&LanguageTag::en(), raw)
                                .first()
                                .copied()
                        })
                        .map(|(cid, _)| cid);
                }
                let _ = reply.send(found);
            }
            RuntimeCommand::RecordFeedback {
                preferred,
                reward,
                reply,
            } => {
                let ok = engine.record_policy_feedback(preferred, reward);
                let _ = reply.send(ok);
            }
            RuntimeCommand::RecordMotorCommand(cmd) => {
                engine.record_motor_command(&cmd);
            }
            RuntimeCommand::QueryVisualLabels { reply } => {
                let lang = engine.preferred_lang().clone();
                let labels = engine.memory().visual_concept_labels(&lang);
                let _ = reply.send(labels);
            }
            RuntimeCommand::QueryVisualPrototype { cid, reply } => {
                let proto = engine.memory().visual_prototype(cid).map(ToOwned::to_owned);
                let _ = reply.send(proto);
            }
            RuntimeCommand::QueryConceptEmbedding {
                cid,
                modality,
                reply,
            } => {
                let mem = engine.memory();
                let canon = mem.canonical_id(cid);
                let emb_opt = modality
                    .as_ref()
                    .and_then(|m| mem.modality_prototype(canon, m))
                    .or_else(|| mem.concept_embedding(canon));
                let res = emb_opt.map(|emb| {
                    let lbl = mem.label_for(canon, engine.preferred_lang());
                    (canon, lbl, emb.to_vec())
                });
                let _ = reply.send(res);
            }
            RuntimeCommand::QueryHostAdapterCache { modality, reply } => {
                let cache = engine
                    .perceptual_adapters()
                    .get(&modality)
                    .map(|m| m.cache.clone());
                let _ = reply.send(cache);
            }
            RuntimeCommand::SaveSession { session_dir, reply } => {
                let res = save_live_session(engine, &session_dir);
                let _ = reply.send(res);
            }
            RuntimeCommand::SaveIncrementalCheckpoint {
                session_dir,
                wal_cfg,
                reply,
            } => {
                let res = save_incremental_session(engine, &session_dir, None, &wal_cfg);
                let _ = reply.send(res);
            }
            RuntimeCommand::SaveIncrementalCheckpointWithCursors {
                session_dir,
                cursors,
                wal_cfg,
                reply,
            } => {
                let res = save_incremental_session(engine, &session_dir, Some(&cursors), &wal_cfg);
                let _ = reply.send(res);
            }
            RuntimeCommand::InspectWord { word, reply } => {
                let cur_lang = engine.preferred_lang().clone();
                let mem = engine.memory();
                let raw = word.trim();
                let mut cid_opt = None;
                let clean = raw.trim_start_matches('C').trim_start_matches('c');
                if let Ok(num) = clean.parse::<u32>() {
                    let cid = ConceptId(num);
                    if mem.concept(cid).is_some() {
                        cid_opt = Some(mem.canonical_id(cid));
                    }
                }
                if cid_opt.is_none() && !raw.is_empty() {
                    cid_opt = mem
                        .resolve_lexeme(&cur_lang, raw)
                        .first()
                        .copied()
                        .or_else(|| mem.resolve_lexeme(&LanguageTag::en(), raw).first().copied())
                        .or_else(|| mem.resolve_lexeme(&LanguageTag::pt(), raw).first().copied())
                        .map(|(cid, _)| cid);
                }
                let res = cid_opt.map(|cid| {
                    let node = mem.concept(cid);
                    let pos = node
                        .map(|c| format!("{:?}", c.canonical_pos))
                        .unwrap_or_else(|| "Unknown".to_string());
                    let provisional = node.map(|c| c.provisional).unwrap_or(false);
                    let nameless = node.map(|c| c.nameless).unwrap_or(false);
                    let definition = node.and_then(|c| c.definition.clone());
                    let relations = mem
                        .relations_for(cid)
                        .into_iter()
                        .map(|(rk, tgt, w)| {
                            (
                                format!("{rk:?}"),
                                tgt,
                                mem.label_for(tgt, &cur_lang),
                                w,
                            )
                        })
                        .collect();
                    let neighbors = mem.top_neighbors(cid, &cur_lang, 5);
                    let mut alternate_senses: Vec<(ConceptId, String, String)> = Vec::new();
                    let is_explicit_cid = raw.starts_with('C')
                        && raw
                            .get(1..)
                            .is_some_and(|rest| rest.parse::<u32>().is_ok());
                    if !raw.is_empty() && !is_explicit_cid {
                        let mut seen_alt: Vec<ConceptId> = vec![cid];
                        for search_lang in [&cur_lang, &LanguageTag::en()] {
                            for alt_cid in mem.all_senses_for(search_lang, raw) {
                                if seen_alt.contains(&alt_cid) {
                                    continue;
                                }
                                seen_alt.push(alt_cid);
                                let alt_pos = mem
                                    .concept(alt_cid)
                                    .map(|c| format!("{:?}", c.canonical_pos))
                                    .unwrap_or_else(|| "Unknown".to_string());
                                alternate_senses.push((
                                    alt_cid,
                                    mem.category_display_name(alt_cid),
                                    alt_pos,
                                ));
                                if alternate_senses.len() >= 8 {
                                    break;
                                }
                            }
                            if alternate_senses.len() >= 8 {
                                break;
                            }
                        }
                    }
                    let (exercise_count, stability, entrenchment) = mem
                        .concept(cid)
                        .map(|n| (n.exercise_count, n.stability, n.epistemic_entrenchment()))
                        .unwrap_or((0, 1.0, 1.0));
                    ConceptInspection {
                        concept_id: cid,
                        label: mem.label_for(cid, &cur_lang),
                        category: mem.category_display_name(cid),
                        pos,
                        provisional,
                        nameless,
                        definition,
                        relations,
                        neighbors,
                        alternate_senses,
                        exercise_count,
                        stability,
                        entrenchment,
                    }
                });
                let _ = reply.send(res);
            }
            RuntimeCommand::GetEngineSnapshot { reply } => {
                let m = engine.memory();
                let ps = engine.plasticity_stats();
                let (worst_domain_retention, worst_domain, domain_retentions) =
                    match engine.last_retention_report() {
                        Some(rep) => (
                            rep.worst_domain.as_ref().map(|_| rep.worst_domain_retention),
                            rep.worst_domain.clone(),
                            rep.domain_retentions.clone(),
                        ),
                        None => (None, None, BTreeMap::new()),
                    };
                let emergent_categories = m
                    .emergent_categories()
                    .iter()
                    .map(|ec| (ec.name.clone(), ec.members.len()))
                    .collect();
                let snap = RuntimeEngineSnapshot {
                    epoch: engine.epoch(),
                    sleep_cycles: engine.sleep_cycles(),
                    preferred_lang: engine.preferred_lang().clone(),
                    concepts: m.concept_count(),
                    nameless: m.nameless_concept_count(),
                    merged: m.merged_alias_count(),
                    synapses: m.total_synapse_count(),
                    mean_degree: m.mean_synapse_degree(),
                    max_degree: m.max_synapse_degree(),
                    episodes: m.episode_count(),
                    emergent_categories,
                    dynamic_specialists: engine.dynamic_specialist_count(),
                    quarantined: m.quarantined_count(),
                    retention_rollbacks: engine.retention_rollbacks(),
                    jepa_updates: ps.jepa_updates,
                    policy_updates: ps.policy_updates,
                    pending_feedback: ps.pending_explicit_feedback,
                    vram_mib: (engine.vram_index().vram_bytes_estimate() as f64)
                        / (1024.0 * 1024.0),
                    concept_dim: engine.workspace_config().dim,
                    has_speech_decoder: engine.has_speech_decoder(),
                    worst_domain_retention,
                    worst_domain,
                    domain_retentions,
                    perceptual_adapter_updates: engine.perceptual_adapters().total_updates(),
                    host_fast_path_enabled: engine.host_fast_path_enabled(),
                    has_output_router: engine.has_output_router(),
                    affect: engine.affect_snapshot(),
                    acoustic_detail_entries: engine.acoustic_detail_bank().len(),
                    online_micro_adapt_updates: engine.online_micro_adapt_updates(),
                    s1_nmi_handled: engine.s1_nmi_handled_count(),
                    text_detail_entries: engine.text_detail_bank().len(),
                    text_focus_activations: engine.text_focus_activations(),
                    grammar_rule_count: engine.grammar_rules().active_rule_count(),
                    deep_sleep_cycles: engine.deep_sleep_cycles(),
                    distilled_rules_count: engine.distilled_rules_count(),
                    workspace_profile: format!("{:?}", engine.workspace_config().profile),
                    num_slots: engine.workspace_config().num_slots,
                    execution_mode: engine.execution_mode(),
                    last_think_steps: engine.last_think_steps(),
                    has_code_realizer: self.code_realizer.is_some(),
                    code_realizer_stats: self
                        .code_realizer
                        .as_ref()
                        .map(CodeRealizerPipeline::stats)
                        .unwrap_or_default(),
                    episodic_chapters: m.episodic_chapter_count(),
                    total_evicted_episodes: m.total_evicted_episodes(),
                    epistemic_dispersion: self.last_epistemic_dispersion,
                };
                let _ = reply.send(snap);
            }
            RuntimeCommand::AttachSubscriber(sub) => {
                self.subscribers.push(sub);
            }
            RuntimeCommand::AttachCodeRealizer(pipe) => {
                self.code_realizer = Some(*pipe);
            }
            RuntimeCommand::SetAgentCommandsEnabled(enabled) => {
                self.enable_agent_commands = enabled;
            }
            RuntimeCommand::VerifyThoughtWithCode {
                triple,
                lang_id,
                code,
                test_harness,
                reply,
            } => {
                let res = if !self.enable_agent_commands {
                    Err(WorkspaceError::InvalidConfig(
                        "verify_thought_with_code requires enable_agent_commands=true".to_string(),
                    ))
                } else if let Some(ref pipe) = self.code_realizer {
                    Ok(pipe.verify_thought_hypothesis(engine, triple, &lang_id, &code, &test_harness))
                } else {
                    let verifier = SandboxedCodeVerifier::new();
                    let check = verifier.verify_lang_id(&lang_id, &code, &test_harness);
                    let verdict = engine.verify_thought_with_code(triple, &check);
                    Ok((check, verdict))
                };
                let _ = reply.send(res);
            }
            RuntimeCommand::RecordVerifiedDialogueTurn(meta) => {
                let _ = engine.record_verified_dialogue_turn(
                    true,
                    meta.epoch,
                    &meta.lang,
                    meta.act,
                    meta.affect,
                    meta.confidence,
                    &meta.raw_user_text,
                    &meta.rendered_reply,
                    &meta.copy_spans,
                    meta.round_trip_cosine,
                    meta.plane3_fidelity,
                    "daemon_human_chat",
                );
            }
            RuntimeCommand::SynthesizeCode {
                task_name,
                lang,
                goal,
                template_src,
                symbol_table,
                test_harness,
                reply,
            } => {
                let res = match self.code_realizer.as_mut() {
                    None => Err(WorkspaceError::InvalidConfig(
                        "DedicatedNeuralRealizer is not mounted on this daemon".to_string(),
                    )),
                    Some(pipe) => pipe.synthesize_code_with_engine(
                        Some(engine),
                        &task_name,
                        &lang,
                        &goal,
                        &template_src,
                        &symbol_table,
                        &test_harness,
                    ),
                };
                let _ = reply.send(res);
            }
            RuntimeCommand::RepairCode {
                task_name,
                lang,
                goal,
                broken_code,
                symbol_table,
                test_harness,
                reply,
            } => {
                let res = match self.code_realizer.as_mut() {
                    None => Err(WorkspaceError::InvalidConfig(
                        "DedicatedNeuralRealizer is not mounted on this daemon".to_string(),
                    )),
                    Some(pipe) => pipe.repair_code_with_engine(
                        Some(engine),
                        &task_name,
                        &lang,
                        &goal,
                        &broken_code,
                        &symbol_table,
                        &test_harness,
                    ),
                };
                let _ = reply.send(res);
            }
            RuntimeCommand::RecordAcousticDetail(entry) => {
                engine.record_acoustic_detail(entry);
            }
            RuntimeCommand::HandleS1Nmi(nmi) => {
                engine.handle_s1_nmi(&nmi);
            }
            RuntimeCommand::CompileS1SkillIfReady {
                skill_id,
                min_demos,
                min_agreement,
                reply,
            } => {
                let res = engine.compile_s1_skill_if_ready(skill_id, min_demos, min_agreement);
                let _ = reply.send(res);
            }
            RuntimeCommand::HotSwapEncoder {
                modality,
                anchors,
                spectral_rank,
                reply,
            } => {
                let res = engine
                    .hot_swap_encoder(modality, &anchors, spectral_rank)
                    .map(|(_, migrated)| migrated);
                let _ = reply.send(res);
            }
            RuntimeCommand::SetPaused(p) => {
                if self.paused && !p {
                    self.next_tick_at = Instant::now() + self.tick_period();
                }
                self.paused = p;
            }
            RuntimeCommand::SetTickHz(hz) => {
                self.tick_hz = hz;
                self.next_tick_at = Instant::now() + self.tick_period();
            }
            RuntimeCommand::ThinkSilently { open_gaps, reply } => {
                let _ = reply.send(engine.think_silently(&open_gaps));
            }
            RuntimeCommand::RehearseInImagination {
                max_rollouts,
                reply,
            } => {
                let _ = reply.send(engine.rehearse_in_imagination(max_rollouts));
            }
            RuntimeCommand::ConsolidateStyleAdaptersInSleep {
                ckpt_dir,
                data_root: _,
                session_dir,
                cfg,
                reply,
            } => {
                let has_pending = !engine.style_recast_state().pending_recast_langs().is_empty()
                    || !engine.style_recast_state().halting_quarantine.is_empty();
                if !has_pending {
                    let _ = reply.send(Ok(None));
                } else {
                    let mut next_state = engine.style_recast_state().clone();
                    let res = crate::style_consolidation::consolidate_style_in_sleep_with_ckpt(
                        &mut next_state,
                        Some(&ckpt_dir),
                        &session_dir,
                        &cfg,
                    );
                    match res {
                        Ok((rep, committed_packs)) => {
                            if !committed_packs.is_empty() {
                                if let Some(pipe) = self.code_realizer.as_ref() {
                                    if let Ok(mut realizer) = pipe.shared_realizer().lock() {
                                        for (lang, pack) in committed_packs {
                                            let _ = realizer.attach_lora(&lang, pack);
                                        }
                                    }
                                }
                            }
                            engine.set_style_recast_state(next_state);
                            let _ = reply.send(Ok(Some(rep)));
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
            }
            RuntimeCommand::RuminateDiscourseBackground {
                lang,
                seed_text,
                reply,
            } => {
                let res = engine
                    .ruminate_discourse_background(&lang, &seed_text)
                    .map(|t| t.steps.len());
                let _ = reply.send(res);
            }
            RuntimeCommand::TryMentalSketch {
                turn_id,
                modality,
                uncertainty,
                target_z,
                reply,
            } => {
                let slots_flat = engine.cached_slots_flat().to_vec();
                let target_z_clone = target_z.clone();
                let subscribers = &mut self.subscribers;
                let outcome = engine.trigger_read_only_mental_sketch(
                    turn_id,
                    modality,
                    uncertainty,
                    false,
                    &target_z,
                    move || {
                        if neuroaxis_core::l2_norm(&target_z_clone) <= 1e-6 {
                            return crate::multimodal_monitor::MultimodalMonitorDecision {
                                winner: None,
                                scores: Vec::new(),
                                candidates_evaluated: 0,
                                rejected: true,
                                elapsed_ms: 0.0,
                            };
                        }
                        subscribers
                            .iter_mut()
                            .find_map(|sub| {
                                sub.render_mental_sketch(
                                    modality,
                                    &slots_flat,
                                    &target_z_clone,
                                    turn_id,
                                )
                            })
                            .unwrap_or(crate::multimodal_monitor::MultimodalMonitorDecision {
                                winner: None,
                                scores: Vec::new(),
                                candidates_evaluated: 0,
                                rejected: true,
                                elapsed_ms: 0.0,
                            })
                    },
                );
                let recalled = matches!(
                    outcome,
                    crate::multimodal_monitor::MentalSketchOutcome::Recalled { .. }
                );
                if recalled {
                    let _ = engine.learn_from_mental_sketch(&outcome);
                }
                let _ = reply.send(Ok(recalled));
            }
            RuntimeCommand::TryDeliberativeMentalSketch {
                turn_id,
                uncertainty,
                target_z,
                reply,
            } => {
                let target = target_z.unwrap_or_else(|| engine.workspace_summary().to_vec());
                let slots_flat = engine.cached_slots_flat().to_vec();
                let target_clone = target.clone();
                let subscribers = &mut self.subscribers;
                let maybe_out = engine.maybe_deliberative_mental_sketch(
                    turn_id,
                    uncertainty,
                    false,
                    &target,
                    move |modality| {
                        subscribers
                            .iter_mut()
                            .find_map(|sub| {
                                sub.render_mental_sketch(
                                    modality,
                                    &slots_flat,
                                    &target_clone,
                                    turn_id,
                                )
                            })
                            .unwrap_or(crate::multimodal_monitor::MultimodalMonitorDecision {
                                winner: None,
                                scores: Vec::new(),
                                candidates_evaluated: 0,
                                rejected: true,
                                elapsed_ms: 0.0,
                            })
                    },
                );
                let recalled = if let Some((_, ref outcome)) = maybe_out {
                    let ok = matches!(
                        outcome,
                        crate::multimodal_monitor::MentalSketchOutcome::Recalled { .. }
                    );
                    if ok {
                        let _ = engine.learn_from_mental_sketch(outcome);
                    }
                    ok
                } else {
                    false
                };
                let _ = reply.send(Ok(recalled));
            }
            RuntimeCommand::SetHostFastPath(enabled) => {
                engine.set_host_fast_path(enabled);
            }
            RuntimeCommand::SetResourcePressure(pressure) => {
                engine.set_resource_pressure(pressure);
            }
            RuntimeCommand::ObserveSpokenAudio {
                speaker_embedding,
                pcm,
                sample_rate,
                voiced_secs,
            } => {
                let _ = engine.observe_spoken_audio(
                    &speaker_embedding,
                    &pcm,
                    sample_rate,
                    voiced_secs,
                );
            }
            RuntimeCommand::ResetStats { reply } => {
                self.total_ticks = 0;
                self.idle_ticks = 0;
                self.stimulus_ticks = 0;
                self.total_step_ms = 0.0;
                self.steady_ticks = 0;
                self.steady_step_ms_sum = 0.0;
                self.max_step_ms = 0.0;
                let _ = reply.send(());
            }
            RuntimeCommand::GetStats { reply } => {
                let mean = if self.total_ticks == 0 {
                    0.0
                } else {
                    self.total_step_ms / (self.total_ticks as f64)
                };
                let steady = if self.steady_ticks == 0 {
                    mean
                } else {
                    self.steady_step_ms_sum / (self.steady_ticks as f64)
                };
                let _ = reply.send(RuntimeLoopStats {
                    total_ticks: self.total_ticks,
                    idle_ticks: self.idle_ticks,
                    stimulus_ticks: self.stimulus_ticks,
                    mean_step_ms: mean,
                    steady_step_ms: steady,
                    max_step_ms: self.max_step_ms,
                    paused: self.paused,
                    tick_hz: self.tick_hz,
                    epoch: engine.epoch(),
                    sleep_cycles: engine.sleep_cycles(),
                });
            }
            RuntimeCommand::Shutdown => return ControlFlow::Break(()),
        }
        ControlFlow::Continue(())
    }
}

impl CognitiveRuntime {
    /// Spawns a dedicated `"neuroaxis-cognitive-loop"` worker thread running `engine` continuously.
    pub fn spawn(
        mut engine: CognitiveEngine,
        config: RuntimeConfig,
        subscribers: Vec<Box<dyn OutputSubscriber>>,
    ) -> Result<Self, WorkspaceError> {
        let (tx, rx) = mpsc::channel::<RuntimeCommand>();
        let running = Arc::new(AtomicBool::new(true));
        let worker_running = Arc::clone(&running);

        let paused = config.start_paused;
        let tick_hz = config.tick_hz;
        let builder = std::thread::Builder::new().name("neuroaxis-cognitive-loop".to_string());
        let join_handle = builder
            .spawn(move || {
                engine.set_real_time_subsecond_dt(true);
                let init_period = if tick_hz <= 0.0 || !tick_hz.is_finite() {
                    Duration::ZERO
                } else {
                    Duration::from_secs_f64(1.0 / f64::from(tick_hz.clamp(0.5, 200.0)))
                };
                let mut state = RuntimeWorkerState {
                    config,
                    paused,
                    tick_hz,
                    next_tick_at: Instant::now() + init_period,
                    start_time: Instant::now(),
                    total_ticks: 0,
                    idle_ticks: 0,
                    stimulus_ticks: 0,
                    total_step_ms: 0.0,
                    steady_ticks: 0,
                    steady_step_ms_sum: 0.0,
                    max_step_ms: 0.0,
                    cached_nameless: engine.memory().nameless_concept_count(),
                    cached_synapses: engine.memory().total_synapse_count(),
                    cached_max_deg: engine.memory().max_synapse_degree(),
                    subscribers,
                    code_realizer: None,
                    enable_agent_commands: false,
                    queued_inputs: VecDeque::new(),
                    queued_frames: VecDeque::new(),
                    last_epistemic_dispersion: 0.0,
                };

                loop {
                    while let Ok(cmd) = rx.try_recv() {
                        if state.handle_command(&mut engine, cmd).is_break() {
                            worker_running.store(false, Ordering::SeqCst);
                            return engine;
                        }
                    }

                    state.flush_coalesced_frames();
                    if !state.queued_inputs.is_empty() {
                        while let Some((input, src, reply)) = state.queued_inputs.pop_front() {
                            state.execute_one_step(&mut engine, input, src, reply);
                        }
                        continue;
                    }

                    if state.paused {
                        match rx.recv() {
                            Ok(cmd) => {
                                if state.handle_command(&mut engine, cmd).is_break() {
                                    worker_running.store(false, Ordering::SeqCst);
                                    return engine;
                                }
                            }
                            Err(_) => break,
                        }
                        continue;
                    }

                    let period = state.tick_period();
                    if !period.is_zero() {
                        let now = Instant::now();
                        if state.next_tick_at < now {
                            // Resync gracefully without catch-up bursts if an earlier step exceeded period.
                            state.next_tick_at = now + period;
                        }
                        loop {
                            let now = Instant::now();
                            if now >= state.next_tick_at {
                                break;
                            }
                            let rem = state.next_tick_at.saturating_duration_since(now);
                            match rx.recv_timeout(rem) {
                                Ok(cmd) => {
                                    if state.handle_command(&mut engine, cmd).is_break() {
                                        worker_running.store(false, Ordering::SeqCst);
                                        return engine;
                                    }
                                    while let Ok(extra) = rx.try_recv() {
                                        if state.handle_command(&mut engine, extra).is_break() {
                                            worker_running.store(false, Ordering::SeqCst);
                                            return engine;
                                        }
                                    }
                                    if !state.queued_frames.is_empty()
                                        || !state.queued_inputs.is_empty()
                                        || state.paused
                                        || state.tick_period().is_zero()
                                    {
                                        break;
                                    }
                                }
                                Err(mpsc::RecvTimeoutError::Timeout) => break,
                                Err(mpsc::RecvTimeoutError::Disconnected) => {
                                    worker_running.store(false, Ordering::SeqCst);
                                    return engine;
                                }
                            }
                        }
                    }

                    state.flush_coalesced_frames();
                    if !state.queued_inputs.is_empty() {
                        while let Some((input, src, reply)) = state.queued_inputs.pop_front() {
                            state.execute_one_step(&mut engine, input, src, reply);
                        }
                        state.next_tick_at = Instant::now() + state.tick_period();
                    } else if !state.paused {
                        state.execute_one_step(
                            &mut engine,
                            SensoryInput::Idle,
                            RelationSource::HumanDirect,
                            None,
                        );
                        let step_period = state.tick_period();
                        if !step_period.is_zero() {
                            state.next_tick_at += step_period;
                            let after = Instant::now();
                            if state.next_tick_at <= after {
                                state.next_tick_at = after + step_period;
                            }
                        }
                    }
                }

                worker_running.store(false, Ordering::SeqCst);
                engine
            })
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!("failed spawning cognitive runtime thread: {e}"))
            })?;

        Ok(Self {
            handle: RuntimeHandle { tx, running },
            join_handle: Some(join_handle),
        })
    }

    /// Returns a clonable handle to send inputs, attach output pipelines, or query stats.
    pub fn handle(&self) -> RuntimeHandle {
        self.handle.clone()
    }

    /// Gracefully stops the background thread and returns ownership of the inner [`CognitiveEngine`].
    pub fn shutdown(mut self) -> Option<CognitiveEngine> {
        self.handle.shutdown_signal();
        self.join_handle.take().and_then(|jh| jh.join().ok())
    }
}

impl Drop for CognitiveRuntime {
    fn drop(&mut self) {
        self.handle.shutdown_signal();
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_pipeline::{AudioInputPipeline, InputPipeline, SensorInputPipeline};
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::output_pipeline::{LanguageOutputPipeline, MotorActuatorOutputPipeline};
    use burn::prelude::Device;
    use neuroaxis_core::MotorActionKind;
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};

    fn make_test_engine(sleep_trigger: u64) -> CognitiveEngine {
        let device = Device::flex();
        device.seed(4242);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        CognitiveEngine::new(model, mem, config, device).with_sleep_config(SleepConfig {
            idle_trigger_streak: sleep_trigger,
            sleep_interval_ticks: sleep_trigger + 4,
            ..Default::default()
        })
    }

    #[test]
    fn endless_runtime_ticks_autonomously_coalesces_multiframe_and_inhibits_rumination_speech() {
        let engine = make_test_engine(6);
        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 60.0,
                start_paused: true,
                max_batch_frames: 8,
            },
            Vec::new(),
        )
        .expect("spawn cognitive runtime");
        let handle = runtime.handle();

        let eeg_rx = handle.attach_eeg_pipeline().expect("attach eeg");
        let speech_rx = handle
            .attach_pipeline(LanguageOutputPipeline::new())
            .expect("attach language pipeline");
        let motor_rx = handle
            .attach_pipeline(MotorActuatorOutputPipeline::new())
            .expect("attach motor pipeline");

        // Queue simultaneous audio + sensor frames while paused so they coalesce cleanly.
        let aud = AudioInputPipeline::new()
            .encode_frame(vec![0.1, 0.9, 0.4, 0.2], 32)
            .expect("audio frame");
        let sens = SensorInputPipeline::sensor()
            .encode_frame(vec![0.8, 0.2, 0.1], 32)
            .expect("sensor frame");
        handle.send_frame(aud).expect("send audio frame");
        handle.send_frame(sens).expect("send sensor frame");
        handle.set_paused(false).expect("resume");

        // Let the endless clock tick autonomously across active coalescence + Idle rumination + sleep.
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut seen_multiframe = false;
        let mut seen_sleep = false;
        let mut eeg_packets = Vec::new();
        while Instant::now() < deadline && (!seen_multiframe || !seen_sleep) {
            if let Ok(pkt) = eeg_rx.recv_timeout(Duration::from_millis(50)) {
                if pkt.thought.telemetry.input_summary.contains(" + ")
                    || pkt.thought.telemetry.input_summary.contains("AudioFrame")
                {
                    seen_multiframe = true;
                }
                if pkt.thought.sleep_cycles >= 1 {
                    seen_sleep = true;
                }
                eeg_packets.push(pkt);
            }
        }
        assert!(
            seen_multiframe,
            "expected runtime to process coalesced perceptual frames autonomously"
        );
        assert!(
            seen_sleep,
            "expected autonomous Idle ticks to trigger organic sleep consolidation"
        );

        // Synchronize with the worker thread before draining subscriber channels so
        // language/motor pipelines have processed every epoch emitted so far (including
        // the sleep tick observed on eeg_rx).
        handle.set_paused(true).expect("pause after sleep");
        let stats = handle.stats().expect("stats query");
        let returned_engine = runtime.shutdown().expect("clean shutdown returns engine");

        let speeches: Vec<_> = speech_rx.try_iter().collect();
        // Verify pure InternalRuminate ticks without milestone actions did not leak speech.
        let rumination_leaks = eeg_packets
            .iter()
            .filter(|pkt| {
                pkt.thought.is_idle
                    && pkt.thought.telemetry.policy_probs[0].0 == PolicyActionKind::InternalRuminate
                    && !pkt.thought.telemetry.actions.iter().any(|a| {
                        matches!(
                            a,
                            CognitiveAction::MaterializeCategory { .. }
                                | CognitiveAction::SpawnSpecialist { .. }
                                | CognitiveAction::PruneSpecialist { .. }
                                | CognitiveAction::UnifyConcepts { .. }
                                | CognitiveAction::ConsolidateNeuralWeights { .. }
                                | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                                | CognitiveAction::InducePerceptualConcept { .. }
                                | CognitiveAction::InduceConcept { .. }
                                | CognitiveAction::LearnRelation { .. }
                                | CognitiveAction::AskQuestion { .. }
                        )
                    })
                    && speeches.iter().any(|s| s.epoch == pkt.thought.epoch)
            })
            .count();
        assert_eq!(
            rumination_leaks, 0,
            "pure internal rumination ticks must inhibit external speech output"
        );

        let motors: Vec<_> = motor_rx.try_iter().collect();
        assert!(
            motors.iter().any(|m| m.kind == MotorActionKind::Explore),
            "expected novel perceptual frames to trigger Explore motor command"
        );
        assert!(
            motors.iter().any(|m| m.kind == MotorActionKind::Rest),
            "expected organic sleep to emit Rest motor command"
        );

        assert!(stats.total_ticks >= 6 && stats.idle_ticks >= 4);
        assert!(stats.mean_step_ms.is_finite());

        assert!(returned_engine.sleep_cycles() >= 1);
    }

    #[test]
    fn runtime_handle_supports_concurrent_producers_and_live_commands() {
        let engine = make_test_engine(10);
        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 20.0,
                start_paused: true,
                max_batch_frames: 4,
            },
            Vec::new(),
        )
        .expect("spawn paused runtime");
        let handle = runtime.handle();
        let speech_rx = handle
            .attach_pipeline(LanguageOutputPipeline::new())
            .expect("attach language");

        // Concurrent threads feed utterances and perceptual frames simultaneously.
        let h1 = handle.clone();
        let t1 = std::thread::spawn(move || {
            h1.send_input(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the traveler walked toward the forest".to_string(),
            })
            .expect("thread 1 send");
        });
        let h2 = handle.clone();
        let t2 = std::thread::spawn(move || {
            let f = SensorInputPipeline::motor()
                .encode_frame(vec![0.4, 0.7, 0.2], 32)
                .expect("motor frame");
            h2.send_frame(f).expect("thread 2 frame");
        });
        t1.join().expect("join 1");
        t2.join().expect("join 2");

        // Deterministic synchronous step_and_wait & live queries work even while paused.
        let thought = handle
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "she walked to the ocean".to_string(),
            })
            .expect("step_and_wait succeeds");
        assert!(thought.epoch >= 2);
        let resolved = handle
            .resolve_concept_ref("forest")
            .expect("resolve concept ref");
        assert!(resolved.is_some());

        let bound = handle
            .bind_translation(
                LanguageTag::en(),
                "forest".to_string(),
                LanguageTag::pt(),
                "floresta".to_string(),
                None,
            )
            .expect("bind translation");
        assert_eq!(bound, resolved);

        let fb_ok = handle
            .record_feedback(Some(PolicyActionKind::EmitConceptualResponse), 1.0)
            .expect("record feedback");
        assert!(fb_ok);

        let _ = speech_rx.try_iter().count();
        assert!(handle.is_running());
        let engine_back = runtime.shutdown().expect("shutdown returns engine");
        assert!(!handle.is_running());
        assert_eq!(
            engine_back
                .memory()
                .resolve_lexeme(&LanguageTag::pt(), "floresta")
                .first()
                .map(|(cid, _)| *cid),
            resolved
        );
    }

    #[test]
    fn inspect_word_reports_alternate_senses_for_polysemous_word() {
        let mut engine = make_test_engine(17);
        let dim = engine.workspace_config().dim;
        let pt = LanguageTag::pt();
        let mem = engine.memory_mut();
        let c1 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("banco de sentar".to_string()),
                neuroaxis_core::deterministic_unit_vec(101, dim),
                None,
                0,
            )
            .unwrap();
        let c2 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("banco financeiro".to_string()),
                neuroaxis_core::deterministic_unit_vec(102, dim),
                None,
                0,
            )
            .unwrap();
        let c3 = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Action,
                PartOfSpeech::Verb,
                Some("verbo bancar".to_string()),
                neuroaxis_core::deterministic_unit_vec(103, dim),
                None,
                0,
            )
            .unwrap();
        mem.bind_lexeme_hebbian("banco", pt.clone(), c1, 0.92);
        mem.bind_lexeme_hebbian("banco", pt.clone(), c2, 0.88);
        mem.bind_lexeme_hebbian("bancar", pt.clone(), c3, 0.90);

        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 20.0,
                start_paused: true,
                max_batch_frames: 4,
            },
            Vec::new(),
        )
        .expect("spawn paused runtime");
        let handle = runtime.handle();
        // Verify EN->PT InspectWord fallback works even while preferred_lang is still "en".
        let cachorro = mem_pt_lookup_or_skip(&handle);
        let _ = cachorro;
        let _ = handle
            .step_and_wait(SensoryInput::Utterance {
                lang: pt,
                text: "o".to_string(),
            })
            .expect("set preferred_lang pt");
        let info = handle
            .inspect_word("banco")
            .expect("inspect_word ipc")
            .expect("banco resolves");
        assert_eq!(info.concept_id, c1);
        assert_eq!(info.alternate_senses.len(), 2);
        assert!(info.alternate_senses.iter().any(|(cid, _, _)| *cid == c2));
        assert!(info.alternate_senses.iter().any(|(cid, _, _)| *cid == c3));
        runtime.shutdown().expect("clean shutdown");
    }

    fn mem_pt_lookup_or_skip(handle: &RuntimeHandle) -> ConceptInspection {
        let info = handle
            .inspect_word("banco")
            .expect("inspect_word pt while preferred=en")
            .expect("Portuguese word 'banco' must resolve even when preferred_lang=='en'");
        assert_eq!(info.label, "banco");
        info
    }

    #[test]
    fn runtime_toggles_host_fast_path_live() {
        let device = Device::flex();
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let mem = seed_english_lexicon(config.dim);
        let engine = CognitiveEngine::new(model, mem, config, device);

        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 20.0,
                start_paused: true,
                max_batch_frames: 4,
            },
            Vec::new(),
        )
        .expect("spawn paused runtime");
        let handle = runtime.handle();
        assert!(!handle.engine_snapshot().unwrap().host_fast_path_enabled);

        handle.set_host_fast_path(true).expect("enable fast path");
        let _ = handle
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "beach wave".to_string(),
            })
            .expect("step under host fast path");
        assert!(handle.engine_snapshot().unwrap().host_fast_path_enabled);

        handle.set_host_fast_path(false).expect("disable fast path");
        assert!(!handle.engine_snapshot().unwrap().host_fast_path_enabled);
        runtime.shutdown().expect("clean shutdown");
    }
}
