//! Live visual EEG Inspector (`egui` + `wgpu`) and interactive bilingual trainer for `noema`.
//!
//! Displays real-time Global Workspace slot energies, RIM Top-2 specialist activations,
//! Active Inference action posteriors & free energy, scrolling EEG sparklines, an
//! interactive Hebbian activation graph, multimodal image stimulation, and online
//! multilingual lexical teaching with CBOR + JSON session persistence.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use burn::prelude::*;
use burn::tensor::DeviceKind;
use eframe::egui;
use noema_core::{
    CategoryId, CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, EegNodeSnapshot, EegPacket,
    EpochTelemetry, LanguageTag, ModalityId, MotorCommand, PartOfSpeech, PolicyActionKind,
    SemanticCategory, SensoryInput, SpeechOutput,
};
use noema_grounding::{DEFAULT_INTERACTIVE_CONCEPTS, load_or_hydrate_cached_memory};
use noema_memory::seed_english_lexicon;
use noema_workspace::{
    ActiveInferenceMotorController, ActiveInferencePolicy, AudioInputPipeline,
    AudioSpectrogramPipeline, CognitiveEngine, CognitiveRuntime, ConceptInspection,
    DaemonMetricSample, DaemonStatus, HostAdapterCache, HostOutputRouterCache,
    HostSpeechDecoderCache, InputPipeline,
    IpcClient, IpcSubscription, LanguageOutputPipeline, MotorActuatorOutputPipeline, MotorDecision,
    NeuralPerceptualEncoders, PolicyConfig, RgbImageFrame, RimConfig, RimSpecialistBank,
    RuntimeConfig, RuntimeHandle, RuntimeLoopStats, SensorInputPipeline, SensorTelemetryPipeline,
    SimWorld2D, SyntacticFrameLearner, VisionFileOrFramePipeline, WorkspaceConfig, WorkspaceError,
    WorkspaceModel, extract_vision_descriptor_96, load_live_session,
    load_session_neural_state_into_engine, project_perceptual_base, read_metrics_history,
};

const HISTORY_CAPACITY: usize = 80;

struct EpochLogEntry {
    epoch: u64,
    input: String,
    response: Option<String>,
    policy_summary: String,
    rim_summary: String,
    actions_note: String,
    is_inner_voice: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CenterView {
    EegGraph,
    EmbodiedBody,
    CurriculumDashboard,
}

enum InspectorBackend {
    Local {
        _runtime: CognitiveRuntime,
        handle: RuntimeHandle,
    },
    Remote(IpcClient),
}

impl InspectorBackend {
    fn is_local(&self) -> bool {
        matches!(self, Self::Local { .. })
    }

    fn step_and_wait(&self, input: SensoryInput) -> Result<noema_core::ThoughtState, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.step_and_wait(input),
            Self::Remote(client) => client.step_and_wait(input),
        }
    }

    fn trigger_sleep(&self, ticks: usize) -> Result<noema_core::ThoughtState, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.trigger_sleep(ticks),
            Self::Remote(client) => client.trigger_sleep(ticks),
        }
    }

    fn set_preferred_lang(&self, lang: LanguageTag) -> Result<(), WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.set_preferred_lang(lang),
            Self::Remote(client) => client.set_preferred_lang(lang),
        }
    }

    fn set_paused(&self, paused: bool) -> Result<(), WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.set_paused(paused),
            Self::Remote(client) => client.set_paused(paused),
        }
    }

    fn set_tick_hz(&self, tick_hz: f32) -> Result<(), WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.set_tick_hz(tick_hz),
            Self::Remote(client) => client.set_tick_hz(tick_hz),
        }
    }

    fn set_host_fast_path(&self, enabled: bool) -> Result<(), WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.set_host_fast_path(enabled),
            Self::Remote(_) => Ok(()),
        }
    }

    fn bind_translation(
        &self,
        source_lang: LanguageTag,
        source_word: String,
        target_lang: LanguageTag,
        target_word: String,
        pos_hint: Option<PartOfSpeech>,
    ) -> Result<Option<ConceptId>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => {
                handle.bind_translation(source_lang, source_word, target_lang, target_word, pos_hint)
            }
            Self::Remote(client) => {
                client.bind_translation(source_lang, source_word, target_lang, target_word, pos_hint)
            }
        }
    }

    fn teach_identity(&self, a: ConceptId, b: ConceptId) -> Result<bool, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.teach_identity(a, b),
            Self::Remote(client) => client.teach_identity(a, b),
        }
    }

    fn resolve_concept_ref(&self, query: &str) -> Result<Option<ConceptId>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.resolve_concept_ref(query),
            Self::Remote(client) => client.resolve_concept_ref(query),
        }
    }

    fn record_feedback(
        &self,
        preferred: Option<PolicyActionKind>,
        reward: f32,
    ) -> Result<bool, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.record_feedback(preferred, reward),
            Self::Remote(client) => client.record_feedback(preferred, reward),
        }
    }

    fn query_visual_labels(&self) -> Result<Vec<(ConceptId, String)>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.query_visual_labels(),
            Self::Remote(client) => client.query_visual_labels(),
        }
    }

    fn query_visual_prototype(&self, cid: ConceptId) -> Result<Option<Vec<f32>>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.query_visual_prototype(cid),
            Self::Remote(client) => client.query_visual_prototype(cid),
        }
    }

    fn query_host_adapter_cache(
        &self,
        modality: ModalityId,
    ) -> Result<Option<HostAdapterCache>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.query_host_adapter_cache(modality),
            // Remote attached UI skips dense matrix download and falls back cleanly to perceptual base.
            Self::Remote(_) => Ok(None),
        }
    }

    fn save_session(&self, session_dir: PathBuf) -> Result<String, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle
                .save_session(session_dir)
                .map(|paths| format!("Saved session to {}", paths.memory_path.display())),
            Self::Remote(client) => client
                .save_checkpoint()
                .map(|msg| format!("Saved daemon checkpoint ({msg})")),
        }
    }

    fn stats(&self) -> Result<RuntimeLoopStats, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.stats(),
            Self::Remote(client) => client.stats(),
        }
    }

    fn inspect_word(&self, word: &str) -> Result<Option<ConceptInspection>, WorkspaceError> {
        match self {
            Self::Local { handle, .. } => handle.inspect_word(word),
            Self::Remote(client) => client.inspect_word(word),
        }
    }

    fn daemon_status(&self) -> Result<Option<DaemonStatus>, WorkspaceError> {
        match self {
            Self::Local { .. } => Ok(None),
            Self::Remote(client) => client.status().map(Some),
        }
    }

    fn read_metrics_history(
        &self,
        session_dir: &Path,
        max_samples: usize,
    ) -> Result<Vec<DaemonMetricSample>, WorkspaceError> {
        match self {
            Self::Local { .. } => read_metrics_history(session_dir, max_samples),
            Self::Remote(client) => client.read_metrics_history(max_samples),
        }
    }
}

enum InspectorStreams {
    Local {
        eeg_rx: mpsc::Receiver<EegPacket>,
        speech_rx: mpsc::Receiver<SpeechOutput>,
        motor_rx: mpsc::Receiver<MotorCommand>,
    },
    Attached(IpcSubscription),
}

impl InspectorStreams {
    fn try_recv_eeg(&self) -> Result<EegPacket, mpsc::TryRecvError> {
        match self {
            Self::Local { eeg_rx, .. } => eeg_rx.try_recv(),
            Self::Attached(sub) => sub.eeg_rx.try_recv(),
        }
    }

    fn try_recv_speech(&self) -> Result<SpeechOutput, mpsc::TryRecvError> {
        match self {
            Self::Local { speech_rx, .. } => speech_rx.try_recv(),
            Self::Attached(sub) => sub.speech_rx.try_recv(),
        }
    }

    fn try_recv_motor(&self) -> Result<MotorCommand, mpsc::TryRecvError> {
        match self {
            Self::Local { motor_rx, .. } => motor_rx.try_recv(),
            Self::Attached(sub) => sub.motor_rx.try_recv(),
        }
    }
}

struct InspectorApp {
    handle: InspectorBackend,
    streams: InspectorStreams,
    center_view: CenterView,
    sim_world: SimWorld2D,
    motor_controller: ActiveInferenceMotorController,
    body_running: bool,
    last_body_tick: std::time::Instant,
    body_last_rgb: Option<RgbImageFrame>,
    body_camera_texture: Option<egui::TextureHandle>,
    body_last_decision: Option<MotorDecision>,
    body_last_surprise: f32,
    body_last_valence: f32,
    body_last_collided: bool,
    body_goal_name: String,
    body_tick_count: u64,
    body_hierarchical_h3: bool,
    body_last_plan: Option<noema_workspace::HorizonPlan>,
    latest_eeg: Option<EegPacket>,
    speech_log: VecDeque<SpeechOutput>,
    motor_log: VecDeque<MotorCommand>,
    session_dir: PathBuf,
    history: VecDeque<EpochTelemetry>,
    log_entries: VecDeque<EpochLogEntry>,
    visual_labels: Vec<(ConceptId, String)>,
    selected_visual_idx: usize,
    visual_filter: String,
    visual_caption: String,
    utterance_input: String,
    teach_lang: String,
    teach_target_word: String,
    teach_en_word: String,
    sense_modality: String,
    sense_bands: String,
    perceptual_file_path: String,
    unify_a: String,
    unify_b: String,
    concept_dim: usize,
    perceptual_encoders: NeuralPerceptualEncoders,
    preferred_lang: LanguageTag,
    stream_running: bool,
    host_fast_path: bool,
    tick_hz: f32,
    last_step_ms: f64,
    status_banner: String,
    dirty: bool,
    metrics_history: Vec<DaemonMetricSample>,
    latest_daemon_status: Option<DaemonStatus>,
    last_metrics_refresh: Instant,
    topic_probe_input: String,
    topic_probe_result: Option<ConceptInspection>,
    topic_probe_status: String,
    talker_status_label: String,
    inner_voice_ticks: u64,
    inner_voice_shutdown: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    inner_voice_worker: Option<std::thread::JoinHandle<()>>,
}

impl InspectorApp {
    fn new(
        engine: CognitiveEngine,
        session_dir: PathBuf,
        initial_banner: String,
        start_paused: bool,
    ) -> Result<Self, String> {
        let lang = engine.preferred_lang().clone();
        let concept_dim = engine.workspace_config().dim;
        let engine_device = engine.device().clone();
        let perceptual_encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(
            &default_data_root().join("checkpoints"),
            concept_dim,
            &engine_device,
        );
        let visual_labels = engine.memory().visual_concept_labels(&lang);
        let tick_hz = 10.0;
        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz,
                start_paused,
                max_batch_frames: 8,
            },
            Vec::new(),
        )
        .map_err(|e| format!("failed spawning CognitiveRuntime: {e}"))?;
        let handle = runtime.handle();
        let eeg_rx = handle
            .attach_eeg_pipeline()
            .map_err(|e| format!("attach eeg subscriber failed: {e}"))?;
        let speech_rx = handle
            .attach_pipeline(LanguageOutputPipeline::new())
            .map_err(|e| format!("attach language pipeline failed: {e}"))?;
        let motor_rx = handle
            .attach_pipeline(MotorActuatorOutputPipeline::new())
            .map_err(|e| format!("attach motor pipeline failed: {e}"))?;

        Ok(Self {
            handle: InspectorBackend::Local {
                _runtime: runtime,
                handle,
            },
            streams: InspectorStreams::Local {
                eeg_rx,
                speech_rx,
                motor_rx,
            },
            latest_eeg: None,
            speech_log: VecDeque::with_capacity(HISTORY_CAPACITY),
            motor_log: VecDeque::with_capacity(HISTORY_CAPACITY),
            session_dir,
            history: VecDeque::with_capacity(HISTORY_CAPACITY),
            log_entries: VecDeque::with_capacity(HISTORY_CAPACITY),
            visual_labels,
            selected_visual_idx: 0,
            visual_filter: String::new(),
            visual_caption: String::new(),
            utterance_input: String::new(),
            teach_lang: "pt".to_string(),
            teach_target_word: String::new(),
            teach_en_word: String::new(),
            sense_modality: "audio".to_string(),
            sense_bands: "0.2, 0.9, 0.4, 0.1".to_string(),
            perceptual_file_path: String::new(),
            unify_a: String::new(),
            unify_b: String::new(),
            concept_dim,
            perceptual_encoders,
            preferred_lang: lang,
            stream_running: !start_paused,
            host_fast_path: false,
            tick_hz,
            last_step_ms: 0.0,
            status_banner: initial_banner,
            center_view: CenterView::EegGraph,
            sim_world: SimWorld2D::default_arena(),
            motor_controller: ActiveInferenceMotorController::new(concept_dim.max(1)),
            body_running: false,
            last_body_tick: std::time::Instant::now(),
            body_last_rgb: None,
            body_camera_texture: None,
            body_last_decision: None,
            body_last_surprise: 0.0,
            body_last_valence: 0.0,
            body_last_collided: false,
            body_goal_name: "Explore (curious)".to_string(),
            body_tick_count: 0,
            body_hierarchical_h3: false,
            body_last_plan: None,
            dirty: false,
            metrics_history: Vec::new(),
            latest_daemon_status: None,
            last_metrics_refresh: Instant::now() - Duration::from_secs(5),
            topic_probe_input: "forest".to_string(),
            topic_probe_result: None,
            topic_probe_status: String::new(),
            talker_status_label: "none (Broca v2)".to_string(),
            inner_voice_ticks: 0,
            inner_voice_shutdown: None,
            inner_voice_worker: None,
        })
    }

    fn enable_local_inner_voice(
        &mut self,
        talker_endpoint: Option<noema_workspace::LlmTalkerEndpoint>,
    ) -> Result<(), String> {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let label = talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "Broca v2 native".to_string());
        if let InspectorBackend::Local { handle: ref h, .. } = self.handle {
            let jh = noema_workspace::spawn_async_inner_voice_worker(
                h.clone(),
                self.concept_dim.max(1),
                talker_endpoint,
                noema_workspace::InnerVoiceConfig::default(),
                std::sync::Arc::clone(&stop),
            )
            .map_err(|e| format!("failed starting inspector inner-voice worker: {e}"))?;
            self.inner_voice_shutdown = Some(stop);
            self.inner_voice_worker = Some(jh);
            self.talker_status_label = format!("InnerVoice ON · {label}");
        } else {
            self.talker_status_label = format!("Attached · {label}");
        }
        Ok(())
    }
}

impl Drop for InspectorApp {
    fn drop(&mut self) {
        if let Some(ref stop) = self.inner_voice_shutdown {
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        if let Some(jh) = self.inner_voice_worker.take() {
            let _ = jh.join();
        }
    }
}

impl InspectorApp {

    fn new_attached(socket_path: &Path) -> Result<Self, String> {
        let client = IpcClient::connect(socket_path)
            .map_err(|e| format!("failed attaching to daemon '{}': {e}", socket_path.display()))?;
        client.ping().map_err(|e| format!("IPC ping failed: {e}"))?;
        let status = client.status().map_err(|e| format!("IPC status failed: {e}"))?;
        let visual_labels = client.query_visual_labels().unwrap_or_default();
        let sub = client
            .subscribe(true, true, true)
            .map_err(|e| format!("IPC subscribe failed: {e}"))?;
        let concept_dim = status.engine.concept_dim.max(1);
        let perceptual_encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(
            &default_data_root().join("checkpoints"),
            concept_dim,
            &Device::flex(),
        );
        let lang = status.engine.preferred_lang.clone();
        let tick_hz = status.loop_stats.tick_hz;
        let stream_running = !status.loop_stats.paused;
        let session_dir = PathBuf::from(&status.session_dir);
        let banner = format!(
            "ATTACHED -> {} | concepts={} ({}d) | session={} | rss={:.1}MiB | vram={:.2}MiB",
            socket_path.display(),
            status.engine.concepts,
            concept_dim,
            status.session_dir,
            status.rss_mib,
            status.engine.vram_mib,
        );
        Ok(Self {
            handle: InspectorBackend::Remote(client),
            streams: InspectorStreams::Attached(sub),
            latest_eeg: None,
            speech_log: VecDeque::with_capacity(HISTORY_CAPACITY),
            motor_log: VecDeque::with_capacity(HISTORY_CAPACITY),
            session_dir,
            history: VecDeque::with_capacity(HISTORY_CAPACITY),
            log_entries: VecDeque::with_capacity(HISTORY_CAPACITY),
            visual_labels,
            selected_visual_idx: 0,
            visual_filter: String::new(),
            visual_caption: String::new(),
            utterance_input: String::new(),
            teach_lang: "pt".to_string(),
            teach_target_word: String::new(),
            teach_en_word: String::new(),
            sense_modality: "audio".to_string(),
            sense_bands: "0.2, 0.9, 0.4, 0.1".to_string(),
            perceptual_file_path: String::new(),
            unify_a: String::new(),
            unify_b: String::new(),
            concept_dim,
            perceptual_encoders,
            preferred_lang: lang,
            stream_running,
            host_fast_path: status.engine.host_fast_path_enabled,
            tick_hz,
            last_step_ms: status.loop_stats.mean_step_ms,
            status_banner: banner,
            center_view: CenterView::EegGraph,
            sim_world: SimWorld2D::default_arena(),
            motor_controller: ActiveInferenceMotorController::new(concept_dim),
            body_running: false,
            last_body_tick: std::time::Instant::now(),
            body_last_rgb: None,
            body_camera_texture: None,
            body_last_decision: None,
            body_last_surprise: 0.0,
            body_last_valence: 0.0,
            body_last_collided: false,
            body_goal_name: "Explore (curious)".to_string(),
            body_tick_count: 0,
            body_hierarchical_h3: false,
            body_last_plan: None,
            dirty: false,
            metrics_history: Vec::new(),
            latest_daemon_status: Some(status),
            last_metrics_refresh: Instant::now() - Duration::from_secs(5),
            topic_probe_input: "forest".to_string(),
            topic_probe_result: None,
            topic_probe_status: String::new(),
            talker_status_label: "daemon-managed".to_string(),
            inner_voice_ticks: 0,
            inner_voice_shutdown: None,
            inner_voice_worker: None,
        })
    }

    fn drain_outputs(&mut self) {
        let mut should_refresh_labels = false;
        while let Ok(pkt) = self.streams.try_recv_eeg() {
            self.last_step_ms = pkt.thought.step_latency_ms;
            self.preferred_lang = pkt.thought.preferred_lang.clone();
            if pkt.thought.telemetry.actions.iter().any(|a| {
                matches!(
                    a,
                    CognitiveAction::BindLexeme { .. }
                        | CognitiveAction::InducePerceptualConcept { .. }
                        | CognitiveAction::UnifyConcepts { .. }
                        | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                        | CognitiveAction::MaterializeCategory { .. }
                )
            }) {
                should_refresh_labels = true;
            }
            if !pkt.thought.is_idle {
                self.dirty = true;
            }
            let tel = pkt.thought.telemetry.clone();
            if self.history.back().map(|t| t.epoch) != Some(tel.epoch) {
                self.record_telemetry(tel);
            }
            self.latest_eeg = Some(pkt);
        }
        while let Ok(sp) = self.streams.try_recv_speech() {
            if self.speech_log.len() >= HISTORY_CAPACITY {
                self.speech_log.pop_front();
            }
            self.speech_log.push_back(sp);
        }
        while let Ok(mc) = self.streams.try_recv_motor() {
            if self.motor_log.len() >= HISTORY_CAPACITY {
                self.motor_log.pop_front();
            }
            self.motor_log.push_back(mc);
        }
        if should_refresh_labels {
            self.refresh_visual_labels();
        }
    }

    fn refresh_visual_labels(&mut self) {
        if let Ok(labels) = self.handle.query_visual_labels() {
            self.visual_labels = labels;
            if self.selected_visual_idx >= self.visual_labels.len() {
                self.selected_visual_idx = 0;
            }
        }
    }

    fn record_telemetry(&mut self, t: EpochTelemetry) {
        let response = t.actions.iter().find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
            _ => None,
        });
        let policy_summary = t
            .policy_probs
            .iter()
            .take(2)
            .map(|(k, p)| format!("{}={:.2}", k.label(), p))
            .collect::<Vec<_>>()
            .join(", ");
        let mut rim_parts: Vec<String> = t
            .active_specialists
            .iter()
            .map(|(k, w)| format!("{}={:.2}", k.label(), w))
            .collect();
        for (sid, sname, w) in &t.active_dynamic_specialists {
            rim_parts.push(format!("{sid}({sname})={w:.2}"));
        }
        let rim_summary = rim_parts.join(", ");
        let mut notes = Vec::new();
        for a in &t.actions {
            match a {
                CognitiveAction::InduceConcept {
                    surface, category, ..
                } => notes.push(format!("+Induce('{surface}': {category:?})")),
                CognitiveAction::InducePerceptualConcept {
                    modality,
                    assigned_id,
                } => notes.push(format!("+Perceptual({modality}->{assigned_id})")),
                CognitiveAction::UnifyConcepts {
                    keep,
                    absorbed,
                    keep_label,
                    ..
                } => notes.push(format!("+Unify({absorbed}->{keep}:'{keep_label}')")),
                CognitiveAction::BindLexeme { surface, lang, .. } => {
                    notes.push(format!("+Bind({lang}:'{surface}')"))
                }
                CognitiveAction::ConsolidateSleep {
                    replayed_episodes,
                    synapses_strengthened,
                    ..
                } => notes.push(format!(
                    "+Sleep(rep={replayed_episodes}, syn=+{synapses_strengthened})"
                )),
                CognitiveAction::LearnRelation {
                    subject_surface,
                    target_surface,
                    revised_provisional,
                    ..
                } => notes.push(format!(
                    "+Rel('{subject_surface}' IsA '{target_surface}'{})",
                    if *revised_provisional { "*" } else { "" }
                )),
                CognitiveAction::MaterializeCategory {
                    name,
                    member_count,
                    ..
                } => notes.push(format!("+NewCat('{name}', n={member_count})")),
                CognitiveAction::SpawnSpecialist {
                    specialist_id,
                    name,
                    cluster_size,
                    ..
                } => notes.push(format!(
                    "+SpawnRim({specialist_id}:'{name}', n={cluster_size})"
                )),
                CognitiveAction::PruneSpecialist {
                    specialist_id,
                    name,
                    reason,
                    ..
                } => notes.push(format!(
                    "-PruneRim({specialist_id}:'{name}', {reason})"
                )),
                CognitiveAction::ConsolidateNeuralWeights {
                    jepa_windows,
                    policy_samples,
                    explicit_feedback_count,
                    ..
                } => notes.push(format!(
                    "+NeuralSleep(jepa={jepa_windows}, pol={policy_samples}, fb={explicit_feedback_count})"
                )),
                CognitiveAction::ConsolidatePerceptualAdapter {
                    modality,
                    samples,
                    anchor_retention,
                    ..
                } => notes.push(format!(
                    "+Adapt({modality}, n={samples}, ret={:.0}%)",
                    anchor_retention * 100.0
                )),
                CognitiveAction::StoreEpisode { .. } => notes.push("+StoreEp".to_string()),
                CognitiveAction::AskQuestion { target, .. } => {
                    notes.push(format!("+Ask({target})"))
                }
                CognitiveAction::PruneQuarantine {
                    expired_count,
                    promoted_count,
                    remaining_quarantined,
                } => notes.push(format!(
                    "+Quarantine(-{expired_count}/+{promoted_count}, rem={remaining_quarantined})"
                )),
                CognitiveAction::SleepRetentionCheck {
                    passed,
                    rolled_back,
                    recall_retention,
                    worst_domain_retention,
                    ..
                } => notes.push(format!(
                    "+RetGate(ok={passed}, rb={rolled_back}, rec={:.0}%, dom={:.0}%)",
                    recall_retention * 100.0,
                    worst_domain_retention * 100.0
                )),
                CognitiveAction::ReviseBelief {
                    surface,
                    old_category,
                    new_category,
                    ..
                } => notes.push(format!(
                    "+ReviseBelief('{surface}': {old_category:?}->{new_category:?})"
                )),
                CognitiveAction::InvokeTool {
                    program, allowed, ..
                } => notes.push(format!("+InvokeTool('{program}', allowed={allowed})")),
                _ => {}
            }
        }
        if t.is_inner_voice {
            self.inner_voice_ticks = self.inner_voice_ticks.saturating_add(1);
        }
        if self.log_entries.len() >= HISTORY_CAPACITY {
            self.log_entries.pop_front();
        }
        self.log_entries.push_back(EpochLogEntry {
            epoch: t.epoch,
            input: t.input_summary.clone(),
            response,
            policy_summary,
            rim_summary,
            actions_note: notes.join(" "),
            is_inner_voice: t.is_inner_voice,
        });
        if self.history.len() >= HISTORY_CAPACITY {
            self.history.pop_front();
        }
        self.history.push_back(t);
    }

    fn step_input(&mut self, input: SensoryInput) {
        match self.handle.step_and_wait(input) {
            Ok(thought) => {
                self.last_step_ms = thought.step_latency_ms;
                self.preferred_lang = thought.preferred_lang;
                self.dirty = true;
                self.drain_outputs();
            }
            Err(err) => {
                self.status_banner = format!("Runtime step error: {err}");
            }
        }
    }

    fn step_sleep(&mut self) {
        match self.handle.trigger_sleep(12) {
            Ok(thought) => {
                self.dirty = true;
                self.drain_outputs();
                self.status_banner = format!(
                    "Sleep cycle complete (total sleep_cycles={}).",
                    thought.sleep_cycles
                );
            }
            Err(err) => {
                self.status_banner = format!("Sleep step error: {err}");
            }
        }
    }

    fn bind_translation(&mut self) {
        let tgt_lang = self.teach_lang.trim().to_string();
        let tgt_word = self.teach_target_word.trim().to_string();
        let src_word = self.teach_en_word.trim().to_string();
        if tgt_lang.is_empty() || tgt_word.is_empty() || src_word.is_empty() {
            self.status_banner = "Fill target language, new word, and English concept.".to_string();
            return;
        }
        match self.handle.bind_translation(
            LanguageTag::en(),
            src_word.clone(),
            LanguageTag::new(&tgt_lang),
            tgt_word.clone(),
            None,
        ) {
            Ok(Some(cid)) => {
                self.dirty = true;
                self.refresh_visual_labels();
                self.status_banner =
                    format!("Bound ({tgt_lang}) '{tgt_word}' -> {cid} ('{src_word}').");
                self.teach_target_word.clear();
            }
            Ok(None) => {
                self.status_banner = format!("English concept '{src_word}' not found.");
            }
            Err(err) => {
                self.status_banner = format!("Bind error: {err}");
            }
        }
    }

    fn send_perceptual_frame(&mut self) {
        let mod_name = self.sense_modality.trim().to_ascii_lowercase();
        if mod_name.is_empty() {
            self.status_banner = "Enter a modality (audio, sensor, motor, or custom).".to_string();
            return;
        }
        let mut vals = Vec::new();
        for tok in self
            .sense_bands
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
        {
            match tok.parse::<f32>() {
                Ok(v) if v.is_finite() => vals.push(v),
                _ => {
                    self.status_banner = format!("Invalid numeric band value '{tok}'.");
                    return;
                }
            }
        }
        if vals.is_empty() {
            self.status_banner =
                "Provide comma-separated numeric values for perceptual frame.".to_string();
            return;
        }
        let dim = self.concept_dim;
        let frame_res = match mod_name.as_str() {
            "audio" => AudioInputPipeline::new().encode_frame(vals, dim),
            "sensor" => SensorInputPipeline::sensor().encode_frame(vals, dim),
            "motor" => SensorInputPipeline::motor().encode_frame(vals, dim),
            other => SensorInputPipeline::new(ModalityId::new(other)).encode_frame(vals, dim),
        };
        match frame_res {
            Ok(frame) => {
                self.step_input(SensoryInput::PerceptualFrame(frame));
                self.refresh_visual_labels();
            }
            Err(err) => {
                self.status_banner = format!("Perceptual frame encode error: {err}");
            }
        }
    }

    fn send_perceptual_file(&mut self) {
        let raw_path = self.perceptual_file_path.trim().to_string();
        if raw_path.is_empty() {
            self.status_banner = "Enter path to a .png/.jpg, .wav, or .csv file.".to_string();
            return;
        }
        let path = std::path::Path::new(&raw_path);
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let dim = self.concept_dim;
        let frame_res = match ext.as_str() {
            "png" | "jpg" | "jpeg" | "ppm" => {
                VisionFileOrFramePipeline::with_neural(self.perceptual_encoders.clone())
                    .encode_file(path, dim)
            }
            "wav" => AudioSpectrogramPipeline::with_neural(self.perceptual_encoders.clone())
                .encode_wav_file(path, dim),
            "csv" => SensorTelemetryPipeline::sensor()
                .encode_frame(noema_workspace::SensorRawInput::CsvFile(path.to_path_buf()), dim),
            _ => {
                self.status_banner =
                    format!("Unsupported file extension '.{ext}' (use .png/.jpg/.wav/.csv).");
                return;
            }
        };
        match frame_res {
            Ok(frame) => {
                self.step_input(SensoryInput::PerceptualFrame(frame));
                self.refresh_visual_labels();
            }
            Err(err) => {
                self.status_banner = format!("File decode error: {err}");
            }
        }
    }

    fn send_sample_telemetry(&mut self) {
        let cruise = vec![
            vec![0.82, 0.83, 0.81, 0.82, 0.83, 0.82, 0.81, 0.82],
            vec![0.20, 0.21, 0.20, 0.19, 0.21, 0.20, 0.20, 0.21],
            vec![0.35, 0.35, 0.36, 0.36, 0.36, 0.37, 0.37, 0.37],
            vec![0.04, -0.03, 0.05, -0.04, 0.03, -0.03, 0.04, -0.02],
        ];
        match SensorTelemetryPipeline::motor().encode_time_series(&cruise, 50.0, self.concept_dim) {
            Ok(frame) => {
                self.step_input(SensoryInput::PerceptualFrame(frame));
                self.refresh_visual_labels();
            }
            Err(err) => {
                self.status_banner = format!("Telemetry encode error: {err}");
            }
        }
    }

    fn teach_identity_online(&mut self) {
        let a_raw = self.unify_a.trim().to_string();
        let b_raw = self.unify_b.trim().to_string();
        if a_raw.is_empty() || b_raw.is_empty() {
            self.status_banner =
                "Enter two concepts (C<id> or word) to unify on sleep.".to_string();
            return;
        }
        let ca = match self.handle.resolve_concept_ref(&a_raw) {
            Ok(Some(cid)) => cid,
            Ok(None) => {
                self.status_banner = format!("Concept '{a_raw}' not found.");
                return;
            }
            Err(err) => {
                self.status_banner = format!("Lookup error: {err}");
                return;
            }
        };
        let cb = match self.handle.resolve_concept_ref(&b_raw) {
            Ok(Some(cid)) => cid,
            Ok(None) => {
                self.status_banner = format!("Concept '{b_raw}' not found.");
                return;
            }
            Err(err) => {
                self.status_banner = format!("Lookup error: {err}");
                return;
            }
        };
        match self.handle.teach_identity(ca, cb) {
            Ok(true) => {
                self.dirty = true;
                self.status_banner =
                    format!("Linked {ca} <-> {cb} for sleep unification (click Sleep).");
            }
            Ok(false) => {
                self.status_banner = format!("Could not link {ca} and {cb} for unification.");
            }
            Err(err) => {
                self.status_banner = format!("Identity link error: {err}");
            }
        }
    }

    fn save_session_now(&mut self) {
        match self.handle.save_session(self.session_dir.clone()) {
            Ok(msg) => {
                self.dirty = false;
                self.status_banner = msg;
            }
            Err(err) => {
                self.status_banner = format!("Session save error: {err}");
            }
        }
    }
}

fn category_color(cat: SemanticCategory) -> egui::Color32 {
    match cat {
        SemanticCategory::Location => egui::Color32::from_rgb(76, 175, 240),
        SemanticCategory::PhysicalObject => egui::Color32::from_rgb(245, 166, 66),
        SemanticCategory::Action => egui::Color32::from_rgb(98, 212, 134),
        SemanticCategory::Property => egui::Color32::from_rgb(214, 122, 232),
        SemanticCategory::LivingBeing => egui::Color32::from_rgb(242, 108, 128),
        SemanticCategory::SpatialRelation => egui::Color32::from_rgb(238, 214, 86),
        SemanticCategory::Abstract => egui::Color32::from_rgb(150, 162, 180),
        SemanticCategory::Unknown => egui::Color32::from_rgb(224, 132, 106),
    }
}

fn emergent_color(id: CategoryId) -> egui::Color32 {
    const PALETTE: [(u8, u8, u8); 4] = [
        (64, 230, 200),
        (255, 128, 210),
        (170, 235, 92),
        (120, 185, 255),
    ];
    let idx = (id.0.saturating_sub(1) as usize) % PALETTE.len();
    let (r, g, b) = PALETTE[idx];
    egui::Color32::from_rgb(r, g, b)
}

fn node_visual_style_snapshot(node: &EegNodeSnapshot) -> (egui::Color32, bool, bool) {
    if let Some(ec_id) = node.emergent_category {
        return (emergent_color(ec_id), false, true);
    }
    if node.nameless {
        return (egui::Color32::from_rgb(72, 224, 232), true, false);
    }
    if node.provisional {
        return (category_color(SemanticCategory::Unknown), true, false);
    }
    (category_color(node.category), false, false)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars.saturating_sub(3)).collect();
        s.push_str("...");
        s
    }
}

fn draw_sparkline(
    ui: &mut egui::Ui,
    title: &str,
    values: &[f32],
    color: egui::Color32,
) {
    let latest = values.last().copied().unwrap_or(0.0);
    ui.label(format!("{title}: {latest:.3}"));
    let desired = egui::vec2(ui.available_width().max(120.0), 42.0);
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(24, 27, 34));
    if values.len() < 2 {
        return;
    }
    let min_v = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = (max_v - min_v).max(1e-3);
    let pad = 4.0;
    let w = (rect.width() - pad * 2.0).max(1.0);
    let h = (rect.height() - pad * 2.0).max(1.0);
    let denom = (values.len() - 1) as f32;
    let pts: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = rect.left() + pad + (i as f32 / denom) * w;
            let norm = (v - min_v) / span;
            let y = rect.bottom() - pad - norm * h;
            egui::pos2(x, y)
        })
        .collect();
    painter.line(pts, egui::Stroke::new(1.8, color));
}

fn draw_hebbian_graph(ui: &mut egui::Ui, packet: Option<&EegPacket>) {
    let avail = ui.available_size();
    let desired = egui::vec2(avail.x.max(240.0), avail.y.max(240.0));
    let (response, painter) = ui.allocate_painter(desired, egui::Sense::hover());
    let rect = response.rect;
    painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(18, 21, 28));

    let Some(pkt) = packet else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Press Play or send an utterance/visual/perceptual frame to observe live activations.",
            egui::FontId::proportional(14.0),
            egui::Color32::from_gray(170),
        );
        return;
    };

    let center = rect.center();
    let radius_outer = (rect.width().min(rect.height()) * 0.37).max(70.0);
    let radius_inner = radius_outer * 0.45;

    let mut positions: HashMap<ConceptId, egui::Pos2> = HashMap::new();
    let active_nodes: Vec<&EegNodeSnapshot> =
        pkt.graph.nodes.iter().filter(|n| n.is_active).collect();
    let outer_nodes: Vec<&EegNodeSnapshot> =
        pkt.graph.nodes.iter().filter(|n| !n.is_active).collect();

    let n_active = active_nodes.len().max(1);
    for (idx, &node) in active_nodes.iter().enumerate() {
        let angle =
            (idx as f32 / n_active as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        let r = if n_active == 1 { 0.0 } else { radius_inner };
        let pos = center + egui::vec2(r * angle.cos(), r * angle.sin());
        positions.insert(node.id, pos);
    }

    let n_outer = outer_nodes.len().max(1);
    for (idx, &node) in outer_nodes.iter().enumerate() {
        let angle = (idx as f32 / n_outer as f32) * std::f32::consts::TAU + 0.35;
        let pos = center + egui::vec2(radius_outer * angle.cos(), radius_outer * angle.sin());
        positions.insert(node.id, pos);
    }

    // Draw edges from decoupled EegGraphSnapshot cleanly.
    for edge in &pkt.graph.edges {
        if let (Some(&pi), Some(&pj)) = (positions.get(&edge.from), positions.get(&edge.to)) {
            if edge.is_hypernym {
                let stroke = egui::Stroke::new(2.6, egui::Color32::from_rgb(108, 235, 185));
                painter.line_segment([pi, pj], stroke);
                let mid = egui::pos2((pi.x + pj.x) * 0.5, (pi.y + pj.y) * 0.5 - 7.0);
                painter.text(
                    mid,
                    egui::Align2::CENTER_CENTER,
                    "is-a",
                    egui::FontId::proportional(10.0),
                    egui::Color32::from_rgb(150, 245, 205),
                );
            } else {
                let alpha = (55.0 + edge.weight * 180.0).clamp(55.0, 235.0) as u8;
                let stroke = egui::Stroke::new(
                    (1.0 + edge.weight * 3.0).clamp(1.0, 4.2),
                    egui::Color32::from_rgba_unmultiplied(150, 195, 255, alpha),
                );
                painter.line_segment([pi, pj], stroke);
            }
        }
    }

    // Draw nodes and labels, tracking radii for interactive hover tooltips.
    let mut node_radii: HashMap<ConceptId, f32> = HashMap::new();
    let mut rendered: Vec<(&EegNodeSnapshot, egui::Color32)> = Vec::new();
    for node in &pkt.graph.nodes {
        let Some(&pos) = positions.get(&node.id) else {
            continue;
        };
        let (fill, is_prov, is_emerg) = node_visual_style_snapshot(node);
        let r = if node.is_active {
            (11.0 + node.weight * 8.0).clamp(11.0, 19.0)
        } else {
            (8.0 + node.weight * 5.0).clamp(8.0, 14.0)
        };
        node_radii.insert(node.id, r);
        if node.is_active {
            painter.circle_filled(
                pos,
                r + 3.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 45),
            );
        }
        if is_emerg {
            painter.circle_stroke(pos, r + 4.5, egui::Stroke::new(1.8, fill));
        } else if is_prov {
            painter.circle_stroke(
                pos,
                r + 4.0,
                egui::Stroke::new(1.6, egui::Color32::from_rgb(245, 160, 120)),
            );
        }
        painter.circle_filled(pos, r, fill);
        let short_label = node.label.replace('_', " ");
        let tag = if is_prov { "?" } else { "" };
        painter.text(
            pos + egui::vec2(0.0, -(r + 9.0)),
            egui::Align2::CENTER_CENTER,
            format!("{short_label}{tag} ({:.2})", node.weight),
            egui::FontId::proportional(11.5),
            egui::Color32::from_gray(235),
        );
        rendered.push((node, fill));
    }

    // Render interactive hover tooltip strictly from EegNodeSnapshot fields.
    if let Some(hover_pos) = response.hover_pos() {
        let hovered = rendered.iter().find_map(|&(node, border_color)| {
            let pos = positions.get(&node.id)?;
            let r = node_radii.get(&node.id).copied().unwrap_or(12.0);
            if pos.distance(hover_pos) <= r + 8.0 {
                Some((node, border_color))
            } else {
                None
            }
        });
        if let Some((node, border_color)) = hovered {
            let def_str = node
                .definition
                .as_deref()
                .map(|d| truncate_chars(d, 52))
                .unwrap_or_else(|| "(none)".to_string());
            let mut lines = vec![
                format!("{} ({})", node.label.replace('_', " "), node.id),
                format!("Category: {} | POS: {:?}", node.category_display, node.pos),
                format!("Def: {def_str}"),
            ];
            if node.nameless {
                let origin = node
                    .origin_modality
                    .as_ref()
                    .map(|m| m.as_str())
                    .unwrap_or("perceptual");
                lines.push(format!("Nameless Perceptual Concept (origin: {origin})"));
            }
            if !node.modalities.is_empty() {
                let mod_list = node
                    .modalities
                    .iter()
                    .map(|m| m.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("Modalities: {mod_list}"));
            }
            if !node.relations.is_empty() {
                lines.push(format!("Relations: {}", node.relations.join(", ")));
            }
            if !node.neighbors.is_empty() {
                let nbr_strs: Vec<String> = node
                    .neighbors
                    .iter()
                    .map(|(lbl, w)| format!("{} ({w:.2})", lbl.replace('_', " ")))
                    .collect();
                lines.push(format!("Edges: {}", nbr_strs.join(", ")));
            }

            let box_w = 310.0f32.min((rect.width() - 16.0).max(160.0));
            let line_h = 16.0f32;
            let box_h = 12.0 + (lines.len() as f32) * line_h;
            let box_x = (hover_pos.x + 14.0)
                .clamp(rect.left() + 8.0, (rect.right() - box_w - 8.0).max(rect.left() + 8.0));
            let box_y = (hover_pos.y + 12.0)
                .clamp(rect.top() + 8.0, (rect.bottom() - box_h - 8.0).max(rect.top() + 8.0));
            let tip_rect =
                egui::Rect::from_min_size(egui::pos2(box_x, box_y), egui::vec2(box_w, box_h));
            painter.rect_filled(
                tip_rect,
                5.0,
                egui::Color32::from_rgba_unmultiplied(14, 18, 26, 240),
            );
            painter.rect_stroke(
                tip_rect,
                5.0,
                egui::Stroke::new(1.2, border_color),
                egui::StrokeKind::Inside,
            );
            for (li, line) in lines.iter().enumerate() {
                let color = if li == 0 {
                    border_color
                } else {
                    egui::Color32::from_gray(225)
                };
                painter.text(
                    egui::pos2(tip_rect.left() + 8.0, tip_rect.top() + 7.0 + (li as f32) * line_h),
                    egui::Align2::LEFT_TOP,
                    line,
                    egui::FontId::proportional(11.5),
                    color,
                );
            }
        }
    }
}

impl InspectorApp {
    fn step_embodied_tick(&mut self) -> Result<(), String> {
        let obs = self
            .sim_world
            .build_sensory_input(self.concept_dim)
            .map_err(|e| format!("failed building embodied observation: {e}"))?;
        let thought = self
            .handle
            .step_and_wait(obs.sensory_input)
            .map_err(|e| format!("failed stepping embodied runtime: {e}"))?;
        let adapter = self
            .handle
            .query_host_adapter_cache(ModalityId::vision())
            .ok()
            .flatten();
        let decision = if self.body_hierarchical_h3 {
            let cfg = noema_workspace::PlannerConfig::default();
            let (dec, plan) = self
                .motor_controller
                .decide_hierarchical(
                    &thought,
                    &obs.rgb_frame,
                    &obs.sensor_channels,
                    self.body_last_valence,
                    adapter.as_ref(),
                    None,
                    None,
                    &cfg,
                )
                .map_err(|e| format!("failed computing hierarchical H=3 decision: {e}"))?;
            self.body_last_plan = Some(plan);
            dec
        } else {
            self.body_last_plan = None;
            self.motor_controller
                .decide(
                    &thought,
                    &obs.rgb_frame,
                    &obs.sensor_channels,
                    self.body_last_valence,
                    adapter.as_ref(),
                )
                .map_err(|e| format!("failed computing embodied G(pi) decision: {e}"))?
        };
        let outcome = self.sim_world.apply_motor_command(&decision.command);
        self.body_last_rgb = Some(obs.rgb_frame);
        self.body_last_surprise = thought.telemetry.prediction_surprise;
        self.body_last_valence = outcome.valence;
        self.body_last_collided = outcome.bumped_wall || outcome.bumped_object.is_some();
        self.body_last_decision = Some(decision);
        self.body_tick_count = self.body_tick_count.saturating_add(1);
        Ok(())
    }

    fn set_body_goal_object(&mut self, obj_id: Option<u32>) -> Result<(), String> {
        let Some(target_id) = obj_id else {
            self.motor_controller.clear_goal();
            self.body_goal_name = "Explore (curious)".to_string();
            return Ok(());
        };
        let obj = self
            .sim_world
            .objects()
            .iter()
            .find(|o| o.id == target_id)
            .cloned()
            .ok_or_else(|| format!("unknown arena object id {target_id}"))?;

        let mut peek = self.sim_world.clone();
        let dx = 6.0 - obj.x;
        let dy = 6.0 - obj.y;
        let len = (dx * dx + dy * dy).sqrt().max(1e-4);
        let px = obj.x + 1.85 * dx / len;
        let py = obj.y + 1.85 * dy / len;
        let heading = (obj.y - py).atan2(obj.x - px);
        peek.reset_pose(px, py, heading);

        let rgb = peek
            .render_egocentric_rgb()
            .map_err(|e| format!("goal closeup render failed: {e}"))?;
        let frame = VisionFileOrFramePipeline::new()
            .encode_rgb_frame(&rgb, self.concept_dim)
            .map_err(|e| format!("goal closeup frame failed: {e}"))?;
        let thought = self
            .handle
            .step_and_wait(SensoryInput::PerceptualFrame(frame))
            .map_err(|e| format!("goal closeup cognitive step failed: {e}"))?;
        let (cid, lbl, _) = thought
            .telemetry
            .active_concepts
            .iter()
            .find(|(_, l, w)| l.contains("vision:") && *w >= 0.55)
            .or_else(|| thought.telemetry.active_concepts.first())
            .cloned()
            .ok_or_else(|| "no active concept returned for goal closeup".to_string())?;

        let desc = extract_vision_descriptor_96(&rgb);
        let goal_z = match self
            .handle
            .query_host_adapter_cache(ModalityId::vision())
            .ok()
            .flatten()
        {
            Some(adapter) => adapter
                .project_single_fast(&desc)
                .map_err(|e| format!("goal adapter projection failed: {e}"))?,
            None => project_perceptual_base(&ModalityId::vision(), &desc, self.concept_dim)
                .map_err(|e| format!("goal perceptual base failed: {e}"))?,
        };

        self.motor_controller.set_goal(cid, lbl.clone(), goal_z);
        self.body_goal_name = format!("{} ({lbl})", obj.ui_label);
        Ok(())
    }

    fn reset_body_world(&mut self) {
        self.body_running = false;
        self.sim_world = SimWorld2D::default_arena();
        self.motor_controller.reset_episode_state();
        self.body_last_rgb = None;
        self.body_last_decision = None;
        self.body_last_surprise = 0.0;
        self.body_last_valence = 0.0;
        self.body_last_collided = false;
        self.body_tick_count = 0;
        self.status_banner = "2D embodied world reset to center pose.".to_string();
    }

    fn motor_goal_matches(&self, prefix: &str) -> bool {
        self.motor_controller.goal().is_some() && self.body_goal_name.starts_with(prefix)
    }

    fn draw_embodied_body_tab(&mut self, ui: &mut egui::Ui) {
        let mut clicked_goal: Option<Option<u32>> = None;

        ui.horizontal_wrapped(|ui| {
            let toggle_lbl = if self.body_running {
                "Pause Auto-Steer"
            } else {
                "Play Auto-Steer"
            };
            if ui.button(toggle_lbl).clicked() {
                self.body_running = !self.body_running;
                self.last_body_tick = std::time::Instant::now();
            }
            if ui.button("Single Step").clicked() {
                if let Err(err) = self.step_embodied_tick() {
                    self.status_banner = err;
                }
            }
            if ui.button("Sleep Replay (8x)").clicked() {
                self.motor_controller.consolidate_sleep(8);
                self.step_sleep();
                self.status_banner =
                    "Consolidated forward model replay + workspace sleep.".to_string();
            }
            if ui.button("Reset World").clicked() {
                self.reset_body_world();
            }
            if ui.button("Detour Arena (M25a)").clicked() {
                self.body_running = false;
                self.sim_world = SimWorld2D::detour_arena();
                self.motor_controller.reset_episode_state();
                self.body_last_rgb = None;
                self.body_last_decision = None;
                self.body_last_plan = None;
                self.body_hierarchical_h3 = true;
                self.status_banner = "Loaded M25a Detour Arena with Hierarchical H=3 Planner.".to_string();
            }
            ui.checkbox(&mut self.body_hierarchical_h3, "Hierarchical H=3");
            ui.separator();
            ui.label("Goal:");
            if ui
                .selectable_label(self.motor_controller.goal().is_none(), "Explore")
                .clicked()
            {
                clicked_goal = Some(None);
            }
            for obj in self.sim_world.objects() {
                let active_lbl = format!("{} (", obj.ui_label);
                let selected = self.motor_goal_matches(&active_lbl);
                if ui.selectable_label(selected, &obj.ui_label).clicked() {
                    clicked_goal = Some(Some(obj.id));
                }
            }
        });

        let agent = self.sim_world.agent();
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "Tick: {} | Pose: ({:.2}m, {:.2}m, {:.0} deg) | JEPA surprise: {:.3} | Valence: {:+.2} | Active goal: {}",
                self.body_tick_count,
                agent.x,
                agent.y,
                agent.heading_rad.to_degrees(),
                self.body_last_surprise,
                self.body_last_valence,
                self.body_goal_name
            ));
            if let Some(ref plan) = self.body_last_plan {
                let seq: Vec<&str> = plan.action_sequence.iter().map(|p| p.label()).collect();
                ui.colored_label(
                    egui::Color32::from_rgb(138, 214, 255),
                    format!(
                        "H={} Plan: [{}] | d={:.2} | {:.2}ms | stall_escapes={}{}",
                        plan.horizon,
                        seq.join(" -> "),
                        plan.directed_cost_to_go,
                        plan.plan_ms,
                        self.motor_controller.stall_breaker().total_escapes(),
                        plan.stall_reason
                            .as_deref()
                            .map(|r| format!(" ({r})"))
                            .unwrap_or_default()
                    ),
                );
            }
        });
        ui.separator();

        ui.columns(2, |cols| {
            // Left column: 12x12 interactive arena painter.
            let left = &mut cols[0];
            left.heading("Interactive 12x12 Arena (click object to set goal)");
            let side = left.available_width().clamp(260.0, 440.0);
            let (rect, response) =
                left.allocate_exact_size(egui::vec2(side, side), egui::Sense::click());
            let painter = left.painter_at(rect);
            painter.rect_filled(rect, 6.0, egui::Color32::from_rgb(20, 24, 34));
            painter.rect_stroke(
                rect,
                6.0,
                egui::Stroke::new(2.0, egui::Color32::from_rgb(80, 96, 130)),
                egui::StrokeKind::Inside,
            );

            let cfg = self.sim_world.config();
            let to_screen = |wx: f32, wy: f32| -> egui::Pos2 {
                let nx = (wx / cfg.width.max(1e-3)).clamp(0.0, 1.0);
                let ny = 1.0 - (wy / cfg.height.max(1e-3)).clamp(0.0, 1.0);
                egui::pos2(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())
            };

            // Subtle 2m grid.
            for g in 1..6 {
                let wm = (g as f32) * 2.0;
                let gx = to_screen(wm, 0.0).x;
                let gy = to_screen(0.0, wm).y;
                let grid_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(32, 38, 52));
                painter.line_segment(
                    [egui::pos2(gx, rect.top()), egui::pos2(gx, rect.bottom())],
                    grid_stroke,
                );
                painter.line_segment(
                    [egui::pos2(rect.left(), gy), egui::pos2(rect.right(), gy)],
                    grid_stroke,
                );
            }

            // Agent breadcrumb trail.
            let trail: Vec<egui::Pos2> = self
                .sim_world
                .trail()
                .iter()
                .map(|&(x, y)| to_screen(x, y))
                .collect();
            if trail.len() >= 2 {
                painter.add(egui::Shape::line(
                    trail,
                    egui::Stroke::new(
                        1.6,
                        egui::Color32::from_rgba_unmultiplied(110, 185, 255, 130),
                    ),
                ));
            }

            // 8 lidar rays.
            for ((ax, ay), (bx, by), prox) in self.sim_world.lidar_endpoints() {
                let p0 = to_screen(ax, ay);
                let p1 = to_screen(bx, by);
                let ray_color = if prox > 0.72 {
                    egui::Color32::from_rgba_unmultiplied(245, 95, 90, 185)
                } else if prox > 0.42 {
                    egui::Color32::from_rgba_unmultiplied(240, 190, 75, 140)
                } else {
                    egui::Color32::from_rgba_unmultiplied(80, 195, 175, 95)
                };
                painter.line_segment([p0, p1], egui::Stroke::new(1.2, ray_color));
            }

            // 90-degree camera FOV cone outline.
            let agent = self.sim_world.agent();
            let fov_half = cfg.fov_rad * 0.5;
            let cone_len = 2.6f32;
            let a_pos = to_screen(agent.x, agent.y);
            let l_pos = to_screen(
                agent.x + cone_len * (agent.heading_rad + fov_half).cos(),
                agent.y + cone_len * (agent.heading_rad + fov_half).sin(),
            );
            let r_pos = to_screen(
                agent.x + cone_len * (agent.heading_rad - fov_half).cos(),
                agent.y + cone_len * (agent.heading_rad - fov_half).sin(),
            );
            let fov_stroke =
                egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 240, 160, 110));
            painter.line_segment([a_pos, l_pos], fov_stroke);
            painter.line_segment([a_pos, r_pos], fov_stroke);

            // Arena objects + click hit testing.
            let scale_px = rect.width() / cfg.width.max(1e-3);
            let click_pos = response
                .clicked()
                .then(|| response.interact_pointer_pos())
                .flatten();
            for obj in self.sim_world.objects() {
                let center = to_screen(obj.x, obj.y);
                let rad_px = (obj.radius * scale_px).max(8.0);
                if let Some(cp) = click_pos {
                    if cp.distance(center) <= (rad_px + 10.0) {
                        clicked_goal = Some(Some(obj.id));
                    }
                }
                let fill = egui::Color32::from_rgb(obj.rgb[0], obj.rgb[1], obj.rgb[2]);
                painter.circle_filled(center, rad_px, fill);
                let active_prefix = format!("{} (", obj.ui_label);
                if self.motor_goal_matches(&active_prefix) {
                    painter.circle_stroke(
                        center,
                        rad_px + 4.0,
                        egui::Stroke::new(2.5, egui::Color32::WHITE),
                    );
                }
                painter.text(
                    egui::pos2(center.x, center.y - rad_px - 10.0),
                    egui::Align2::CENTER_BOTTOM,
                    &obj.ui_label,
                    egui::FontId::proportional(11.0),
                    egui::Color32::from_rgb(225, 232, 244),
                );
            }

            // Agent circle + heading arrow + bumper flash.
            let agent_rad_px = (cfg.agent_radius * scale_px).max(7.0);
            let agent_fill = if self.body_last_collided {
                egui::Color32::from_rgb(235, 95, 85)
            } else {
                egui::Color32::from_rgb(100, 195, 255)
            };
            painter.circle_filled(a_pos, agent_rad_px, agent_fill);
            painter.circle_stroke(
                a_pos,
                agent_rad_px,
                egui::Stroke::new(2.0, egui::Color32::WHITE),
            );
            let nose = to_screen(
                agent.x + 0.85 * agent.heading_rad.cos(),
                agent.y + 0.85 * agent.heading_rad.sin(),
            );
            painter.line_segment(
                [a_pos, nose],
                egui::Stroke::new(2.6, egui::Color32::from_rgb(255, 230, 120)),
            );

            // Right column: Egocentric camera view + G(pi) free-energy breakdown.
            let right = &mut cols[1];
            right.heading("Egocentric Camera (64x48 @ 3x)");
            if let Some(ref rgb) = self.body_last_rgb {
                let img = egui::ColorImage::from_rgb(
                    [rgb.width as usize, rgb.height as usize],
                    &rgb.rgb,
                );
                let tex = self.body_camera_texture.get_or_insert_with(|| {
                    right.ctx().load_texture(
                        "embodied_camera_preview",
                        img.clone(),
                        egui::TextureOptions::NEAREST,
                    )
                });
                tex.set(img, egui::TextureOptions::NEAREST);
                right.image(egui::load::SizedTexture::new(
                    tex.id(),
                    egui::vec2(192.0, 144.0),
                ));
            } else {
                right.label("Click 'Play Auto-Steer' or 'Single Step' to render camera input.");
            }

            right.add_space(8.0);
            right.heading("Active Inference Expected Free Energy G(pi)");
            if let Some(ref dec) = self.body_last_decision {
                right.label(format!(
                    "Selected: {} (G={:+.2}) | axes=[v:{:+.2}, yaw:{:+.2}, gaze:{:+.2}]",
                    dec.chosen_primitive.label(),
                    dec.chosen_g,
                    dec.command.axes[0],
                    dec.command.axes[1],
                    dec.command.axes[2],
                ));
                right.add_space(4.0);
                for (prim, g_val) in dec.candidate_g {
                    let is_chosen = prim == dec.chosen_primitive;
                    let norm = ((-g_val + 1.0) / 5.0).clamp(0.05, 1.0);
                    right.horizontal(|ui| {
                        let tag = if is_chosen { ">" } else { " " };
                        ui.label(format!("{tag} {:<13} G={:+.2}", prim.label(), g_val));
                        let bar = egui::ProgressBar::new(norm).desired_width(130.0);
                        ui.add(bar);
                    });
                }
            } else {
                right.label("No motor decision recorded yet.");
            }
        });

        if let Some(goal_choice) = clicked_goal {
            if let Err(err) = self.set_body_goal_object(goal_choice) {
                self.status_banner = format!("Goal update failed: {err}");
            }
        }
    }

    fn refresh_curriculum_metrics(&mut self) {
        if let Ok(samples) = self.handle.read_metrics_history(&self.session_dir, 96) {
            self.metrics_history = samples;
        }
        if let Ok(st) = self.handle.daemon_status() {
            if st.is_some() {
                self.latest_daemon_status = st;
            }
        }
        self.last_metrics_refresh = Instant::now();
    }

    fn draw_curriculum_dashboard_tab(&mut self, ui: &mut egui::Ui) {
        if self.last_metrics_refresh.elapsed() >= Duration::from_secs(2) {
            self.refresh_curriculum_metrics();
        }

        ui.horizontal_wrapped(|ui| {
            ui.heading("Longitudinal Multimodal Curriculum & Retention");
            if ui.button("Refresh Metrics").clicked() {
                self.refresh_curriculum_metrics();
            }
            ui.small(format!(
                "metrics_samples={} | session={}",
                self.metrics_history.len(),
                self.session_dir.display()
            ));
        });

        let latest_m = self.metrics_history.last().cloned();
        if let Some(ref ds) = self.latest_daemon_status {
            ui.label(format!(
                "Daemon: epoch={} | sleeps={} | active_job={} | pending={} completed={} | studied={} (text={}, vision={}, audio={}, dropout={}) | adapter_updates={} | RSS={:.1}MiB VRAM={:.2}MiB",
                ds.engine.epoch,
                ds.engine.sleep_cycles,
                ds.active_job.as_deref().unwrap_or("idle"),
                ds.pending_jobs,
                ds.completed_jobs,
                ds.items_studied_total,
                ds.modality_counts.get("text").copied().unwrap_or(0),
                ds.modality_counts.get("vision").copied().unwrap_or(0),
                ds.modality_counts.get("audio").copied().unwrap_or(0),
                ds.modality_dropout_applied,
                ds.engine.perceptual_adapter_updates,
                ds.rss_mib,
                ds.engine.vram_mib
            ));
        } else if let Some(ref m) = latest_m {
            ui.label(format!(
                "Session Metrics: epoch={} | sleeps={} | active_job={} | studied={} (text={}, vision={}, audio={}, dropout={}) | adapters={} | RSS={:.1}MiB VRAM={:.2}MiB",
                m.epoch,
                m.sleep_cycles,
                m.active_job.as_deref().unwrap_or("none"),
                m.items_studied_total,
                m.modality_counts.get("text").copied().unwrap_or(0),
                m.modality_counts.get("vision").copied().unwrap_or(0),
                m.modality_counts.get("audio").copied().unwrap_or(0),
                m.modality_dropout_applied,
                m.perceptual_adapter_updates,
                m.rss_mib,
                m.vram_mib
            ));
        } else {
            ui.weak("No `metrics.jsonl` samples recorded in this session yet (run `noema daemon --curriculum` or attach to a running daemon).");
        }

        let ret_map = self
            .latest_daemon_status
            .as_ref()
            .map(|s| s.engine.domain_retentions.clone())
            .or_else(|| latest_m.as_ref().map(|m| m.domain_retentions.clone()))
            .unwrap_or_default();
        let rollbacks = self
            .latest_daemon_status
            .as_ref()
            .map(|s| s.engine.retention_rollbacks)
            .or_else(|| latest_m.as_ref().map(|m| m.retention_rollbacks))
            .or_else(|| self.latest_eeg.as_ref().map(|p| p.thought.memory_stats.retention_rollbacks))
            .unwrap_or(0);

        ui.separator();
        ui.columns(2, |cols| {
            let left = &mut cols[0];
            left.strong("Longitudinal Curves (metrics.jsonl)");
            if self.metrics_history.len() >= 2 {
                let concepts: Vec<f32> = self
                    .metrics_history
                    .iter()
                    .map(|m| m.concepts as f32)
                    .collect();
                let merged: Vec<f32> = self
                    .metrics_history
                    .iter()
                    .map(|m| m.merged as f32)
                    .collect();
                let quarantined: Vec<f32> = self
                    .metrics_history
                    .iter()
                    .map(|m| m.quarantined as f32)
                    .collect();
                let worst_ret: Vec<f32> = self
                    .metrics_history
                    .iter()
                    .map(|m| m.worst_domain_retention.unwrap_or(1.0))
                    .collect();
                draw_sparkline(
                    left,
                    "Concept Growth",
                    &concepts,
                    egui::Color32::from_rgb(95, 195, 255),
                );
                draw_sparkline(
                    left,
                    "Cross-Modal Unifications (merged)",
                    &merged,
                    egui::Color32::from_rgb(130, 230, 155),
                );
                draw_sparkline(
                    left,
                    "Quarantine Pool (swept noise)",
                    &quarantined,
                    egui::Color32::from_rgb(245, 175, 85),
                );
                draw_sparkline(
                    left,
                    "Worst Per-Domain Retention (floor 0.75)",
                    &worst_ret,
                    egui::Color32::from_rgb(220, 145, 255),
                );
            } else {
                left.weak("Waiting for >= 2 longitudinal metric samples...");
            }

            let right = &mut cols[1];
            right.strong("Per-Domain Retention Floors (min 0.75)");
            right.small(format!("Automated Sleep Rollbacks: {rollbacks}"));

            for dom in ["text", "vision", "audio", "emergent"] {
                if let Some(&val) = ret_map.get(dom) {
                    let ok = val >= 0.75;
                    let fill = if ok {
                        egui::Color32::from_rgb(90, 200, 130)
                    } else {
                        egui::Color32::from_rgb(235, 95, 90)
                    };
                    right.horizontal(|ui| {
                        ui.label(format!("{dom:<9}"));
                        ui.add(
                            egui::ProgressBar::new(val.clamp(0.0, 1.0))
                                .fill(fill)
                                .text(format!("{:.1}%", val * 100.0)),
                        );
                    });
                } else {
                    right.small(format!("{dom:<9}: awaiting domain anchors"));
                }
            }

            right.add_space(10.0);
            right.separator();
            right.strong("Live Topic Probe & Conceptual Query");
            right.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.topic_probe_input)
                        .desired_width(170.0)
                        .hint_text("word or C-id (e.g. 'forest', 'dog')"),
                );
                if ui.button("Probe Concept").clicked() {
                    let q = self.topic_probe_input.trim().to_string();
                    if !q.is_empty() {
                        match self.handle.inspect_word(&q) {
                            Ok(Some(info)) => {
                                self.topic_probe_status =
                                    format!("Resolved '{}' -> {}", q, info.concept_id);
                                self.topic_probe_result = Some(info);
                            }
                            Ok(None) => {
                                self.topic_probe_status = format!("No concept matching '{q}'.");
                                self.topic_probe_result = None;
                            }
                            Err(e) => {
                                self.topic_probe_status = format!("Probe error: {e}");
                            }
                        }
                    }
                }
                if ui.button("Ask Live Question").clicked() {
                    let q = self.topic_probe_input.trim().to_string();
                    if !q.is_empty() {
                        let utt = if q.contains(' ') || q.ends_with('?') {
                            q
                        } else {
                            format!("what is {q}?")
                        };
                        let lang = self.preferred_lang.clone();
                        self.step_input(SensoryInput::Utterance { lang, text: utt });
                        self.topic_probe_status = "Sent live question to stream.".to_string();
                    }
                }
            });
            if !self.topic_probe_status.is_empty() {
                right.small(&self.topic_probe_status);
            }
            if let Some(ref info) = self.topic_probe_result {
                right.group(|ui| {
                    ui.strong(format!(
                        "{} '{}' [{} | {}] prov={} nameless={}",
                        info.concept_id,
                        info.label,
                        info.category,
                        info.pos,
                        info.provisional,
                        info.nameless
                    ));
                    if let Some(ref def) = info.definition {
                        ui.small(format!("Def: {def}"));
                    }
                    if !info.relations.is_empty() {
                        let rels: Vec<String> = info
                            .relations
                            .iter()
                            .take(5)
                            .map(|(rk, cid, lbl, w)| format!("{rk}->{lbl}({cid}:{w:.2})"))
                            .collect();
                        ui.small(format!("Relations: {}", rels.join(", ")));
                    }
                    if !info.neighbors.is_empty() {
                        let nbrs: Vec<String> = info
                            .neighbors
                            .iter()
                            .take(5)
                            .map(|(cid, lbl, w)| format!("{lbl}({cid}:{w:.2})"))
                            .collect();
                        ui.small(format!("Neighbors: {}", nbrs.join(", ")));
                    }
                    if !info.alternate_senses.is_empty() {
                        let alts: Vec<String> = info
                            .alternate_senses
                            .iter()
                            .take(5)
                            .map(|(cid, cat, pos)| format!("{cid}[{cat}/{pos}]"))
                            .collect();
                        ui.small(format!("Other senses: {}", alts.join(", ")));
                    }
                });
            }
        });
    }
}

impl eframe::App for InspectorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_outputs();
        if self.stream_running {
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }
        if self.body_running {
            if self.last_body_tick.elapsed() >= Duration::from_millis(100) {
                self.last_body_tick = std::time::Instant::now();
                if let Err(err) = self.step_embodied_tick() {
                    self.body_running = false;
                    self.status_banner = format!("Body tick stopped: {err}");
                }
            }
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }

        // Top bar: autonomous stream Play/Pause & Hz selector, language toggle, persistence, and live graph counters.
        egui::Panel::top("top_controls").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.heading("noema EEG Inspector");
                ui.separator();
                let toggle_label = if self.stream_running {
                    "Pause Stream"
                } else {
                    "Play Stream"
                };
                if ui.button(toggle_label).clicked() {
                    self.stream_running = !self.stream_running;
                    if let Err(err) = self.handle.set_paused(!self.stream_running) {
                        self.status_banner = format!("Runtime control error: {err}");
                    }
                }
                for hz in [2.0f32, 5.0, 10.0, 20.0] {
                    let selected = (self.tick_hz - hz).abs() < 0.2;
                    if ui.selectable_label(selected, format!("{hz:.0} Hz")).clicked() {
                        self.tick_hz = hz;
                        let _ = self.handle.set_tick_hz(hz);
                    }
                }
                if ui.button("Step Idle").clicked() {
                    self.step_input(SensoryInput::Idle);
                }
                if ui.button("Sleep (12x Idle)").clicked() {
                    self.step_sleep();
                }
                if self.handle.is_local()
                    && ui
                        .selectable_label(self.host_fast_path, "Host B=1")
                        .clicked()
                {
                    let next = !self.host_fast_path;
                    match self.handle.set_host_fast_path(next) {
                        Ok(()) => {
                            self.host_fast_path = next;
                            self.status_banner = format!(
                                "Host B=1 fast-path {}",
                                if next { "enabled" } else { "disabled" }
                            );
                        }
                        Err(err) => {
                            self.status_banner = format!("Host fast-path toggle error: {err}");
                        }
                    }
                }
                ui.separator();
                let cur_pt = self.preferred_lang.as_str() == "pt";
                if ui.selectable_label(!cur_pt, "EN").clicked() {
                    self.preferred_lang = LanguageTag::en();
                    let _ = self.handle.set_preferred_lang(LanguageTag::en());
                    self.refresh_visual_labels();
                }
                if ui.selectable_label(cur_pt, "PT").clicked() {
                    self.preferred_lang = LanguageTag::pt();
                    let _ = self.handle.set_preferred_lang(LanguageTag::pt());
                    self.refresh_visual_labels();
                }
                ui.separator();
                if ui.button("Save Session").clicked() {
                    self.save_session_now();
                }
                ui.separator();
                if let Some(ref pkt) = self.latest_eeg {
                    let t = &pkt.thought;
                    let m = &t.memory_stats;
                    ui.label(format!(
                        "epoch={} | concepts={} (nameless={}, merged={}, quar={}) | synapses={} (max_deg={}) | sleep={} (rb={}) | emergent_cats={} | dyn_rims={} | dt={:.2}s | dens={:.2} | step={:.2}ms{}",
                        t.epoch,
                        m.concept_count,
                        m.nameless_count,
                        m.merged_aliases,
                        m.quarantined_count,
                        m.synapse_count,
                        m.max_synapse_degree,
                        t.sleep_cycles,
                        m.retention_rollbacks,
                        m.emergent_categories,
                        m.dynamic_specialists,
                        t.telemetry.elapsed_dt_secs,
                        t.telemetry.subjective_time_density,
                        self.last_step_ms,
                        if self.dirty { " *" } else { "" }
                    ));
                } else {
                    ui.label("waiting for epoch 1...");
                }
            });
            if !self.status_banner.is_empty() {
                ui.small(&self.status_banner);
            }
        });

        // Bottom bar: utterance prompt + quick test buttons.
        egui::Panel::bottom("utterance_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Input [{}]:", self.preferred_lang));
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.utterance_input)
                        .desired_width((ui.available_width() - 340.0).max(200.0))
                        .hint_text("Type an English or Portuguese sentence (e.g. 'ela caminhou para valdris')"),
                );
                let enter_pressed =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.button("Send").clicked() || enter_pressed)
                    && !self.utterance_input.trim().is_empty()
                {
                    let txt = self.utterance_input.trim().to_string();
                    let lang = self.preferred_lang.clone();
                    self.utterance_input.clear();
                    self.step_input(SensoryInput::Utterance { lang, text: txt });
                }
                if ui.button("EN: valdris").clicked() {
                    self.step_input(SensoryInput::Utterance {
                        lang: LanguageTag::en(),
                        text: "the traveler walked toward valdris".to_string(),
                    });
                }
                if ui.button("PT: floresta").clicked() {
                    self.step_input(SensoryInput::Utterance {
                        lang: LanguageTag::pt(),
                        text: "ela entrou na floresta brumosa".to_string(),
                    });
                }
            });
        });

        // Left EEG panel: Workspace slots, RIM gauges, Active Inference policy probs, and sparklines.
        egui::Panel::left("eeg_panel")
            .resizable(true)
            .default_size(310.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Workspace & Neural Telemetry");
                    ui.separator();

                    let latest_pkt = self.latest_eeg.as_ref();
                    let latest = latest_pkt.map(|p| &p.thought.telemetry).or_else(|| self.history.back());
                    ui.strong("Global Workspace Slots (8)");
                    if let Some(tel) = latest {
                        for (idx, e) in tel.slot_energies.iter().enumerate() {
                            let frac = (*e / 20.0).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .text(format!("slot {idx}: {e:.2}")),
                            );
                        }
                    } else {
                        for idx in 0..8 {
                            ui.add(
                                egui::ProgressBar::new(0.0)
                                    .text(format!("slot {idx}: 0.00")),
                            );
                        }
                    }

                    ui.add_space(6.0);
                    ui.strong("RIM Top-2 Specialists");
                    if let Some(tel) = latest {
                        for (kind, w) in &tel.active_specialists {
                            ui.add(
                                egui::ProgressBar::new(w.clamp(0.0, 1.0))
                                    .text(format!("{}: {:.2}", kind.label(), w)),
                            );
                        }
                        for (sid, sname, w) in &tel.active_dynamic_specialists {
                            ui.add(
                                egui::ProgressBar::new(w.clamp(0.0, 1.0))
                                    .fill(egui::Color32::from_rgb(64, 230, 200))
                                    .text(format!("[DYN] {sid}({sname}): {w:.2}")),
                            );
                        }
                    } else {
                        ui.weak("No step executed yet.");
                    }
                    if let Some(pkt) = latest_pkt {
                        if !pkt.dynamic_specialists.is_empty() {
                            ui.add_space(4.0);
                            ui.small(format!(
                                "Dynamic RIM Pool ({})",
                                pkt.dynamic_specialists.len()
                            ));
                            for (id, name, origin_cycle, total_acts) in &pkt.dynamic_specialists {
                                ui.small(format!(
                                    "  {} '{}': acts={}, origin_sleep={}",
                                    id, name, total_acts, origin_cycle
                                ));
                            }
                        }
                    }

                    ui.add_space(6.0);
                    let fe_val = latest.map(|t| t.free_energy).unwrap_or(0.0);
                    ui.strong(format!("Active Inference Policy (F = {fe_val:.3})"));
                    if let Some(tel) = latest {
                        ui.small(format!(
                            "Talker/InnerVoice: {} (iv_ticks={})",
                            self.talker_status_label, self.inner_voice_ticks
                        ));
                        if tel.is_inner_voice {
                            ui.colored_label(
                                egui::Color32::from_rgb(196, 154, 255),
                                "[INNER VOICE] Guarded phonological re-entry (read-only priming)",
                            );
                        }
                        for kind in PolicyActionKind::ALL {
                            let p = tel
                                .policy_probs
                                .iter()
                                .find(|(k, _)| *k == kind)
                                .map(|(_, v)| *v)
                                .unwrap_or(0.0);
                            ui.add(
                                egui::ProgressBar::new(p.clamp(0.0, 1.0))
                                    .text(format!("{}: {:.2}", kind.label(), p)),
                            );
                        }
                        if !tel.router_gates.is_empty() {
                            ui.add_space(6.0);
                            ui.strong("Output Router Gates (M22)");
                            for (ch, prob) in tel.router_gates.iter().take(6) {
                                let tag = if *prob >= 0.20 && ch.index() != 0 {
                                    "ACTIVE"
                                } else {
                                    "dormant"
                                };
                                ui.add(
                                    egui::ProgressBar::new(prob.clamp(0.0, 1.0))
                                        .text(format!("{} [{}]: {:.2}", ch.label(), tag, prob)),
                                );
                            }
                        }
                    } else {
                        ui.weak("Waiting for epoch 1.");
                    }
                    ui.horizontal_wrapped(|ui| {
                        let mut record_fb = |pref: Option<PolicyActionKind>, rew: f32, msg: &str| {
                            if let Ok(true) = self.handle.record_feedback(pref, rew) {
                                self.dirty = true;
                                self.status_banner = msg.to_string();
                            }
                        };
                        if ui.small_button("Good").clicked() {
                            record_fb(None, 1.0, "Queued +1.0 policy feedback for sleep.");
                        }
                        if ui.small_button("Bad").clicked() {
                            record_fb(None, -1.0, "Queued -1.0 policy penalty for sleep.");
                        }
                        if ui.small_button("Focus").clicked() {
                            record_fb(
                                Some(PolicyActionKind::FocusAssociation),
                                1.0,
                                "Queued FocusAssociation preference for sleep.",
                            );
                        }
                        if ui.small_button("Store").clicked() {
                            record_fb(
                                Some(PolicyActionKind::StoreEpisode),
                                1.0,
                                "Queued StoreEpisode preference for sleep.",
                            );
                        }
                        if ui.small_button("Respond").clicked() {
                            record_fb(
                                Some(PolicyActionKind::EmitConceptualResponse),
                                1.0,
                                "Queued EmitConceptualResponse preference for sleep.",
                            );
                        }
                    });
                    if let Some(pkt) = latest_pkt {
                        let ps = &pkt.thought.memory_stats;
                        ui.small(format!(
                            "Sleep Plasticity: JEPA={}, Policy={} (win={}, fb={})",
                            ps.jepa_updates,
                            ps.policy_updates,
                            ps.pending_jepa_windows,
                            ps.pending_explicit_feedback
                        ));
                    }

                    ui.add_space(8.0);
                    let energies: Vec<f32> =
                        self.history.iter().map(|t| t.workspace_energy).collect();
                    let surprises: Vec<f32> =
                        self.history.iter().map(|t| t.prediction_surprise).collect();
                    let fes: Vec<f32> = self.history.iter().map(|t| t.free_energy).collect();
                    let densities: Vec<f32> = self
                        .history
                        .iter()
                        .map(|t| t.subjective_time_density)
                        .collect();
                    draw_sparkline(
                        ui,
                        "Workspace Energy",
                        &energies,
                        egui::Color32::from_rgb(88, 188, 255),
                    );
                    draw_sparkline(
                        ui,
                        "JEPA Surprise",
                        &surprises,
                        egui::Color32::from_rgb(255, 168, 76),
                    );
                    draw_sparkline(
                        ui,
                        "Free Energy F",
                        &fes,
                        egui::Color32::from_rgb(132, 224, 152),
                    );
                    draw_sparkline(
                        ui,
                        "Time Density",
                        &densities,
                        egui::Color32::from_rgb(186, 148, 255),
                    );
                });
            });

        // Right panel: Multimodal stimulation, online teaching, decoupled Output Pipelines, and stream log.
        egui::Panel::right("teaching_panel")
            .resizable(true)
            .default_size(360.0)
            .show(ui, |ui| {
                ui.strong("Visual / Multimodal Stimulus");
                ui.horizontal(|ui| {
                    ui.label("Filter:");
                    ui.text_edit_singleline(&mut self.visual_filter);
                });
                let filter_lc = self.visual_filter.to_lowercase();
                let filtered: Vec<(usize, ConceptId, &str)> = self
                    .visual_labels
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, l))| {
                        filter_lc.is_empty() || l.to_lowercase().contains(&filter_lc)
                    })
                    .map(|(idx, (cid, l))| (idx, *cid, l.as_str()))
                    .collect();

                let cur_label = self
                    .visual_labels
                    .get(self.selected_visual_idx)
                    .map(|(_, l)| l.clone())
                    .unwrap_or_else(|| "(none)".to_string());
                egui::ComboBox::from_id_salt("visual_proto_combo")
                    .selected_text(&cur_label)
                    .show_ui(ui, |ui| {
                        for (orig_idx, cid, lbl) in filtered.iter().take(60) {
                            let selected = *orig_idx == self.selected_visual_idx;
                            if ui.selectable_label(selected, format!("{lbl} ({cid})")).clicked() {
                                self.selected_visual_idx = *orig_idx;
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("Caption:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.visual_caption)
                            .hint_text("optional word to bind in active lang"),
                    );
                });
                if ui.button("Send Visual / Multimodal Episode").clicked() {
                    if let Some(&(cid, _)) = self.visual_labels.get(self.selected_visual_idx) {
                        if let Ok(Some(vis)) = self.handle.query_visual_prototype(cid) {
                            let cap = self.visual_caption.trim().to_string();
                            let input = if cap.is_empty() {
                                SensoryInput::VisualPrototype {
                                    embedding: vis,
                                    label_hint: None,
                                }
                            } else {
                                SensoryInput::MultimodalEpisode {
                                    lang: self.preferred_lang.clone(),
                                    text: cap,
                                    visual_embedding: vis,
                                }
                            };
                            self.visual_caption.clear();
                            self.step_input(input);
                            self.refresh_visual_labels();
                        }
                    }
                }

                ui.separator();
                ui.strong("Perceptual Frame (Audio / Sensor / Motor)");
                ui.horizontal(|ui| {
                    ui.label("Mod:");
                    ui.add(egui::TextEdit::singleline(&mut self.sense_modality).desired_width(60.0));
                    ui.label("Bands:");
                    ui.add(egui::TextEdit::singleline(&mut self.sense_bands).desired_width(145.0));
                    if ui.button("Sense").clicked() {
                        self.send_perceptual_frame();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Unify:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.unify_a)
                            .desired_width(70.0)
                            .hint_text("C123"),
                    );
                    ui.label("<->");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.unify_b)
                            .desired_width(90.0)
                            .hint_text("word/C#"),
                    );
                    if ui.button("Link").clicked() {
                        self.teach_identity_online();
                    }
                });

                ui.separator();
                ui.strong("Real Perceptual File / Telemetry");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.perceptual_file_path)
                            .desired_width(185.0)
                            .hint_text("path/to/image.png | .wav | .csv"),
                    );
                    if ui.button("Load File").clicked() {
                        self.send_perceptual_file();
                    }
                    if ui.button("Telemetry").clicked() {
                        self.send_sample_telemetry();
                    }
                });

                ui.separator();
                ui.strong("Bind Translation Online (0 duplicates)");
                ui.horizontal(|ui| {
                    ui.label("Lang:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_lang).desired_width(36.0));
                    ui.label("Word:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_target_word).desired_width(90.0));
                });
                ui.horizontal(|ui| {
                    ui.label("= EN concept:");
                    ui.add(egui::TextEdit::singleline(&mut self.teach_en_word).desired_width(110.0));
                    if ui.button("Bind").clicked() {
                        self.bind_translation();
                    }
                });

                ui.separator();
                ui.strong("Output Pipelines (Live)");
                if let Some(sp) = self.speech_log.back() {
                    ui.small(format!(
                        "Language [E{} · {}]: \"{}\"",
                        sp.epoch, sp.lang, sp.text
                    ));
                } else {
                    ui.small("Language: Silent (inhibited during rumination)");
                }
                if let Some(mc) = self.motor_log.back() {
                    ui.small(format!(
                        "Motor [E{} · {}]: axes=[{:.2}, {:.2}, {:.2}] int={:.2} ({})",
                        mc.epoch,
                        mc.kind,
                        mc.axes[0],
                        mc.axes[1],
                        mc.axes[2],
                        mc.intensity,
                        mc.reason
                    ));
                } else {
                    ui.small("Motor: Hold (awaiting focus/explore/rest)");
                }

                ui.separator();
                ui.strong("Stream & Compositional Responses");
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for entry in &self.log_entries {
                            ui.group(|ui| {
                                if entry.is_inner_voice {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(196, 154, 255),
                                        format!("[INNER VOICE · Epoch {}] {}", entry.epoch, entry.input),
                                    );
                                } else {
                                    ui.small(format!("[Epoch {}] {}", entry.epoch, entry.input));
                                }
                                if let Some(ref resp) = entry.response {
                                    ui.strong(format!("-> {resp}"));
                                }
                                ui.small(format!(
                                    "Policy: [{}] | RIM: [{}]",
                                    entry.policy_summary, entry.rim_summary
                                ));
                                if !entry.actions_note.is_empty() {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(132, 224, 152),
                                        &entry.actions_note,
                                    );
                                }
                            });
                        }
                    });
            });

        // Center live view: Hebbian Graph or Interactive 2D Embodied Body.
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.center_view,
                    CenterView::EegGraph,
                    "EEG Hebbian Graph",
                );
                ui.selectable_value(
                    &mut self.center_view,
                    CenterView::EmbodiedBody,
                    "2D Embodied Body",
                );
                ui.selectable_value(
                    &mut self.center_view,
                    CenterView::CurriculumDashboard,
                    "Curriculum & Retention",
                );
            });
            ui.separator();
            match self.center_view {
                CenterView::EmbodiedBody => {
                    self.draw_embodied_body_tab(ui);
                }
                CenterView::CurriculumDashboard => {
                    self.draw_curriculum_dashboard_tab(ui);
                }
                CenterView::EegGraph => {
            ui.horizontal_wrapped(|ui| {
                ui.heading("Live Hebbian & Associative Graph");
                ui.separator();
                ui.colored_label(category_color(SemanticCategory::Location), "Location");
                ui.colored_label(category_color(SemanticCategory::PhysicalObject), "Object");
                ui.colored_label(category_color(SemanticCategory::Action), "Action");
                ui.colored_label(category_color(SemanticCategory::Property), "Property");
                ui.colored_label(category_color(SemanticCategory::LivingBeing), "Living");
                ui.colored_label(category_color(SemanticCategory::SpatialRelation), "SpatialRel");
                ui.colored_label(category_color(SemanticCategory::Abstract), "Abstract");
                ui.colored_label(category_color(SemanticCategory::Unknown), "Provisional");
                ui.colored_label(egui::Color32::from_rgb(72, 224, 232), "Nameless");
                if let Some(ref pkt) = self.latest_eeg {
                    for (id, name, members) in &pkt.emergent_categories {
                        ui.colored_label(emergent_color(*id), format!("Emergent({name}: {members})"));
                    }
                }
            });
            draw_hebbian_graph(ui, self.latest_eeg.as_ref());
                }
            }
        });
    }
}

fn ckpt_name(base: &str, dim: usize) -> String {
    format!("{base}_{dim}d.bpk")
}

fn default_data_root() -> PathBuf {
    if let Ok(custom) = std::env::var("NOEMA_DATA_DIR") {
        return PathBuf::from(custom);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("data"))
        .unwrap_or_else(|| PathBuf::from("data"))
}

fn parse_string_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}

fn init_device(smoke_test: bool) -> Result<(Device, String), String> {
    if smoke_test {
        if let Ok((dev, setup)) = Device::wgpu_options()
            .device_kind(DeviceKind::IntegratedGpu(0))
            .init_with_setup()
        {
            let info = setup.adapter.get_info();
            return Ok((dev, format!("{} ({:?})", info.name, info.backend)));
        }
        return Ok((Device::flex(), "CPU Flex fallback".to_string()));
    }
    match Device::wgpu_options()
        .device_kind(DeviceKind::IntegratedGpu(0))
        .init_with_setup()
    {
        Ok((dev, setup)) => {
            let info = setup.adapter.get_info();
            Ok((dev, format!("{} ({:?})", info.name, info.backend)))
        }
        Err(first_err) => {
            let (dev, setup) = Device::wgpu_options()
                .device_kind(DeviceKind::DefaultDevice)
                .init_with_setup()
                .map_err(|second_err| format!("WGPU init failed: {first_err}; {second_err}"))?;
            let info = setup.adapter.get_info();
            Ok((dev, format!("{} ({:?})", info.name, info.backend)))
        }
    }
}

fn build_engine(
    session_dir: &Path,
    use_starter: bool,
    max_concepts: usize,
    device: Device,
) -> Result<(CognitiveEngine, String), String> {
    let data_root = default_data_root();
    let infer_device = device.clone().without_autodiff();
    let t_boot = Instant::now();

    let loaded_session = load_live_session(session_dir)
        .map_err(|e| format!("failed loading session '{}': {e}", session_dir.display()))?;
    let resumed = loaded_session.is_some();

    let (mem, opt_learner, banner) = if let Some((mem, learner)) = loaded_session {
        let msg = format!(
            "Resumed session from '{}' ({} concepts, {} synapses, {:.2}s).",
            session_dir.display(),
            mem.concept_count(),
            mem.total_synapse_count(),
            t_boot.elapsed().as_secs_f64()
        );
        (mem, Some(learner), msg)
    } else if use_starter {
        let mem = seed_english_lexicon(64);
        let msg = format!("Loaded 64d starter lexicon ({} concepts).", mem.concept_count());
        (mem, None, msg)
    } else {
        let grounding_ckpt = data_root
            .join("checkpoints")
            .join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if grounding_ckpt.is_file() {
            let (mem, cache_hit) = load_or_hydrate_cached_memory(
                &data_root.join("cache"),
                &grounding_ckpt,
                max_concepts,
                &infer_device,
            )
            .map_err(|e| format!("cached hydration failed: {e}"))?;
            let msg = format!(
                "Hydrated {} WordNet {}d concepts in {:.2}s ({}).",
                mem.concept_count(),
                DEFAULT_CONCEPT_DIM,
                t_boot.elapsed().as_secs_f64(),
                if cache_hit { "cache hit" } else { "built cache" }
            );
            (mem, None, msg)
        } else {
            let mem = seed_english_lexicon(64);
            let msg = format!(
                "No {}d grounding checkpoint; using 64d starter ({} concepts).",
                DEFAULT_CONCEPT_DIM,
                mem.concept_count()
            );
            (mem, None, msg)
        }
    };

    let dim = mem.dim();
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = if dim == DEFAULT_CONCEPT_DIM {
        let p = data_root
            .join("checkpoints")
            .join(ckpt_name("workspace_jepa", dim));
        if p.is_file() {
            WorkspaceModel::new(&ws_cfg, &infer_device)
                .load_checkpoint(&p)
                .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
        } else {
            WorkspaceModel::new(&ws_cfg, &infer_device)
        }
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };

    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device);
    if dim == DEFAULT_CONCEPT_DIM {
        let rim_p = data_root
            .join("checkpoints")
            .join(ckpt_name("rim_specialists", dim));
        if rim_p.is_file() {
            let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&rim_p)
                .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
            engine = engine.with_rim_bank(rim);
        }
        let pol_p = data_root
            .join("checkpoints")
            .join(ckpt_name("policy", dim));
        if pol_p.is_file() {
            let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&pol_p)
                .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
            engine = engine.with_policy(pol);
        }
        let speech_p = data_root
            .join("checkpoints")
            .join(ckpt_name("speech_decoder", dim));
        if speech_p.is_file() {
            let dec = HostSpeechDecoderCache::load_checkpoint(&speech_p, dim, &infer_device)
                .map_err(|e| format!("failed loading speech decoder checkpoint: {e}"))?;
            engine = engine.with_speech_decoder(dec);
        }
        let router_p = data_root
            .join("checkpoints")
            .join(ckpt_name("output_router", dim));
        if router_p.is_file() {
            let router = HostOutputRouterCache::load_checkpoint(&router_p, dim, &infer_device)
                .map_err(|e| format!("failed loading output router checkpoint: {e}"))?;
            engine = engine.with_output_router(router);
        }
    }

    if let Some(learner) = opt_learner {
        engine = engine.with_frame_learner(learner);
    } else {
        let frame_p = data_root
            .join("checkpoints")
            .join(format!("frame_learner_{dim}d.json"));
        if frame_p.is_file() {
            let fl = SyntacticFrameLearner::load_json(&frame_p)
                .map_err(|e| format!("failed loading frame learner: {e}"))?;
            engine = engine.with_frame_learner(fl);
        }
    }

    if resumed {
        let _ = load_session_neural_state_into_engine(&mut engine, session_dir)
            .map_err(|e| format!("failed loading neural session state: {e}"))?;
    }

    Ok((engine, banner))
}

fn run_smoke_test(
    explicit_session: Option<PathBuf>,
    use_starter: bool,
    max_concepts: usize,
) -> Result<(), String> {
    let temp_dir = std::env::temp_dir().join(format!(
        "noema_inspector_smoke_{}",
        std::process::id()
    ));
    let cleanup_temp = explicit_session.is_none();
    let session_dir = explicit_session.unwrap_or_else(|| temp_dir.clone());
    if cleanup_temp {
        let _ = std::fs::remove_dir_all(&session_dir);
    }

    let (device, adapter) = init_device(true)?;
    let t_boot = Instant::now();
    let (engine, banner) = build_engine(&session_dir, use_starter, max_concepts, device.clone())?;
    if !use_starter {
        let en = LanguageTag::en();
        let walk_id = engine
            .memory()
            .resolve_lexeme_with_hint(&en, "walk", Some(PartOfSpeech::MotionVerb))
            .first()
            .map(|&(id, _)| id)
            .ok_or_else(|| "missing canonical 'walk' concept".to_string())?;
        let open_id = engine
            .memory()
            .resolve_lexeme_with_hint(&en, "open", Some(PartOfSpeech::Verb))
            .first()
            .map(|&(id, _)| id)
            .ok_or_else(|| "missing canonical 'open' concept".to_string())?;
        assert_eq!(engine.memory().label_for(walk_id, &en), "walk");
        assert_eq!(engine.memory().label_for(open_id, &en), "open");
    }
    let mut app = InspectorApp::new(engine, session_dir.clone(), banner.clone(), true)?;
    let startup_ms = t_boot.elapsed().as_secs_f64() * 1000.0;
    println!("Inspector smoke-test initialized in {startup_ms:.1} ms on {adapter}: {banner}");

    // Epoch 1: EN narrative
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "the traveler walked toward the forest".to_string(),
    });
    // Epoch 2: EN zero-shot location induction
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "she arrived at the valdris".to_string(),
    });
    // Epoch 3: Multimodal PT grounding from first available visual prototype
    let forest_cid = app
        .handle
        .resolve_concept_ref("forest")
        .map_err(|e| format!("forest lookup error: {e}"))?
        .ok_or_else(|| "missing concept for 'forest'".to_string())?;
    let forest_vis = app
        .handle
        .query_visual_prototype(forest_cid)
        .map_err(|e| format!("visual prototype error: {e}"))?
        .ok_or_else(|| "missing visual prototype for 'forest'".to_string())?;
    let pt = LanguageTag::pt();
    let en = LanguageTag::en();
    app.step_input(SensoryInput::MultimodalEpisode {
        lang: pt.clone(),
        text: "floresta".to_string(),
        visual_embedding: forest_vis,
    });
    // Epoch 4: Online /teach binding
    app.teach_lang = "pt".to_string();
    app.teach_target_word = "oceano".to_string();
    app.teach_en_word = "ocean".to_string();
    app.bind_translation();
    // Epoch 5: PT utterance query
    app.preferred_lang = pt.clone();
    let _ = app.handle.set_preferred_lang(pt.clone());
    app.step_input(SensoryInput::Utterance {
        lang: pt,
        text: "floresta".to_string(),
    });
    app.preferred_lang = en.clone();
    let _ = app.handle.set_preferred_lang(en.clone());
    // Epoch 6–12: Milestone 7 provisional + natural-language relational grounding + sleep emergent category
    for utt in [
        "she walks towards the sun",
        "towards is a direction",
        "she walks northward the sun",
        "northward is a direction",
        "she walks ahead the sun",
        "ahead is a direction",
    ] {
        app.step_input(SensoryInput::Utterance {
            lang: en.clone(),
            text: utt.to_string(),
        });
    }
    app.step_sleep();
    app.drain_outputs();
    let has_dir = app
        .latest_eeg
        .as_ref()
        .map(|pkt| {
            pkt.emergent_categories
                .iter()
                .any(|(_, name, members)| name == "direction" && *members >= 3)
        })
        .unwrap_or(false);
    assert!(
        has_dir,
        "expected sleep to materialize Emergent(direction) with >= 3 members"
    );
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "she walks zentrix the sun".to_string(),
    });
    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "what is towards?".to_string(),
    });
    let qa_ok = app
        .log_entries
        .back()
        .and_then(|e| e.response.as_deref())
        .map(|s| s.contains("direction"))
        .unwrap_or(false);
    assert!(
        qa_ok,
        "expected grounded Q&A 'what is towards?' to mention 'direction', last_entry={:?}",
        app.log_entries.back().and_then(|e| e.response.clone())
    );

    // Brief live unpaused autonomous burst verifying background runtime streaming & silence inhibition.
    let pre_burst_epoch = app.latest_eeg.as_ref().map(|p| p.thought.epoch).unwrap_or(0);
    let _ = app.handle.set_tick_hz(20.0);
    let _ = app.handle.set_paused(false);
    std::thread::sleep(Duration::from_millis(260));
    let _ = app.handle.set_paused(true);
    app.drain_outputs();
    let post_burst_epoch = app.latest_eeg.as_ref().map(|p| p.thought.epoch).unwrap_or(0);
    assert!(
        post_burst_epoch >= pre_burst_epoch + 2,
        "expected autonomous background runtime burst to advance >= 2 ticks (before={pre_burst_epoch}, after={post_burst_epoch})"
    );

    assert!(app.history.len() >= 5, "expected recorded telemetry epochs");
    let last_tel = app.history.back().ok_or("missing final telemetry")?;
    let ec_len = app
        .latest_eeg
        .as_ref()
        .map(|p| p.emergent_categories.len())
        .unwrap_or(0);
    println!(
        "Smoke-test complete: last_F={:.3}, slots={}, emergent_cats={}, step_ms={:.2}ms",
        last_tel.free_energy,
        last_tel.slot_energies.len(),
        ec_len,
        app.last_step_ms
    );
    for entry in &app.log_entries {
        if let Some(ref resp) = entry.response {
            println!("  [Epoch {:02}] response: {resp}", entry.epoch);
        }
    }

    app.save_session_now();
    let stats = app
        .handle
        .stats()
        .map_err(|e| format!("runtime stats failed: {e}"))?;
    let t_reload = Instant::now();
    let reloaded = load_live_session(&session_dir)
        .map_err(|e| format!("session reload failed: {e}"))?
        .ok_or_else(|| "expected saved session files to exist".to_string())?;
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    assert!(
        reloaded
            .0
            .emergent_categories()
            .iter()
            .any(|ec| ec.name == "direction" && ec.members.len() >= 3),
        "expected CBOR reload to preserve Emergent(direction)"
    );
    if cleanup_temp {
        let _ = std::fs::remove_dir_all(&session_dir);
    }
    for _ in 0..3 {
        app.step_embodied_tick()?;
    }
    if app.body_tick_count != 3
        || app.body_last_decision.is_none()
        || app.body_last_rgb.is_none()
    {
        return Err("embodied smoke tick verification failed".to_string());
    }
    app.set_body_goal_object(Some(1))?;
    if app.motor_controller.goal().is_none() {
        return Err("failed setting embodied goal in inspector smoke check".to_string());
    }
    app.step_embodied_tick()?;
    app.set_body_goal_object(None)?;
    let body_pose = app.sim_world.agent();
    println!(
        "Inspector embodied 2D body smoke check passed (ticks={}, pose=({:.2},{:.2})).",
        app.body_tick_count, body_pose.x, body_pose.y
    );

    let probe = app
        .handle
        .inspect_word("forest")
        .map_err(|e| format!("local inspect_word error: {e}"))?;
    if probe.as_ref().is_none_or(|p| p.label.is_empty()) {
        return Err("local smoke-test expected valid inspect_word('forest')".to_string());
    }
    let _local_metrics = app
        .handle
        .read_metrics_history(&app.session_dir, 32)
        .map_err(|e| format!("local read_metrics_history error: {e}"))?;

    println!(
        "Inspector session persistence verified ({} concepts, {} emergent categories reloaded in {reload_ms:.1} ms, runtime ticks={} mean={:.2}ms).",
        reloaded.0.concept_count(),
        reloaded.0.emergent_categories().len(),
        stats.total_ticks,
        stats.mean_step_ms
    );
    drop(app);
    let _ = device;
    Ok(())
}

fn run_smoke_test_attached(socket_path: &Path) -> Result<(), String> {
    let t_boot = Instant::now();
    let mut app = InspectorApp::new_attached(socket_path)?;
    let attach_ms = t_boot.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Inspector attached smoke-test connected in {attach_ms:.1} ms: {}",
        app.status_banner
    );

    let deadline = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < deadline {
        app.drain_outputs();
        if app.latest_eeg.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    if app.latest_eeg.is_none() {
        return Err("attached smoke-test did not receive live background EegPacket".to_string());
    }

    app.step_input(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "the traveler walked toward valdris".to_string(),
    });
    let forest_cid = app
        .handle
        .resolve_concept_ref("forest")
        .map_err(|e| format!("attached lookup error: {e}"))?;
    if forest_cid.is_none() {
        return Err("attached smoke-test failed resolving 'forest'".to_string());
    }
    let probe = app
        .handle
        .inspect_word("forest")
        .map_err(|e| format!("attached inspect_word error: {e}"))?;
    if probe.as_ref().is_none_or(|p| p.label.is_empty()) {
        return Err("attached smoke-test expected valid inspect_word('forest')".to_string());
    }
    let metrics = app
        .handle
        .read_metrics_history(&app.session_dir, 32)
        .map_err(|e| format!("attached read_metrics_history error: {e}"))?;
    let ds = app
        .handle
        .daemon_status()
        .map_err(|e| format!("attached daemon_status error: {e}"))?
        .ok_or_else(|| "attached smoke-test expected Some(DaemonStatus)".to_string())?;
    let stats = app
        .handle
        .stats()
        .map_err(|e| format!("attached stats error: {e}"))?;
    println!(
        "Attached Inspector smoke-test passed: daemon epoch={} | concepts_history={} | metrics_samples={} | studied={} | mean_step={:.2}ms | forest={:?}",
        stats.epoch,
        app.history.len(),
        metrics.len(),
        ds.items_studied_total,
        stats.mean_step_ms,
        forest_cid
    );
    drop(app);
    Ok(())
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            return val
                .parse::<usize>()
                .map_err(|e| format!("invalid integer for {flag}: {e}"));
        }
        i += 1;
    }
    Ok(default)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke-test");
    let starter = args.iter().any(|a| a == "--starter");
    let max_concepts = match parse_usize_flag(&args[1..], "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)
    {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let session_arg = match parse_string_flag(&args[1..], "--session") {
        Ok(s) => s.map(PathBuf::from),
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let attach_arg = match parse_string_flag(&args[1..], "--attach") {
        Ok(s) => s.map(PathBuf::from),
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let enable_inner_voice = args.iter().any(|a| a == "--inner-voice");
    let talker_model = match parse_string_flag(&args[1..], "--talker-model") {
        Ok(s) => s.unwrap_or_else(|| "local-talker".to_string()),
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let talker_endpoint = match parse_string_flag(&args[1..], "--talker-sock") {
        Ok(Some(sock)) => Some(noema_workspace::LlmTalkerEndpoint::UnixSocket(PathBuf::from(
            sock,
        ))),
        Ok(None) => match parse_string_flag(&args[1..], "--talker-url") {
            Ok(Some(url)) => match noema_workspace::LlmTalkerEndpoint::parse_spec(&url, &talker_model)
            {
                Ok(ep) => Some(ep),
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            },
            Ok(None) => None,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        },
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if smoke {
        if let Some(ref sock) = attach_arg {
            return match run_smoke_test_attached(sock) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("attached smoke-test error: {err}");
                    ExitCode::FAILURE
                }
            };
        }
        return match run_smoke_test(session_arg, starter, max_concepts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("smoke-test error: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let app = if let Some(ref sock) = attach_arg {
        match InspectorApp::new_attached(sock) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Inspector attach error: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let session_dir =
            session_arg.unwrap_or_else(|| default_data_root().join("sessions").join("live"));
        let (device, adapter) = match init_device(false) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("GPU init error: {err}");
                return ExitCode::FAILURE;
            }
        };
        let (engine, banner) = match build_engine(&session_dir, starter, max_concepts, device) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("Inspector init error: {err}");
                return ExitCode::FAILURE;
            }
        };

        let mut app = match InspectorApp::new(engine, session_dir, format!("{adapter} | {banner}"), false) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Runtime init error: {err}");
                return ExitCode::FAILURE;
            }
        };
        if enable_inner_voice {
            if let Err(err) = app.enable_local_inner_voice(talker_endpoint) {
                eprintln!("InnerVoice init error: {err}");
                return ExitCode::FAILURE;
            }
        } else if let Some(ref ep) = talker_endpoint {
            app.talker_status_label = ep.describe();
        }
        app
    };
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "noema — Cognitive EEG Inspector",
        native_options,
        Box::new(|_cc| Ok(Box::new(app))),
    ) {
        eprintln!("eframe error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
