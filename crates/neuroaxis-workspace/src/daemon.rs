//! Background always-on cognitive daemon (`NeuroaxisDaemon`) hosting `CognitiveRuntime`,
//! persistent study job queues, resumable dataset cursors (`cursors.json`), automated
//! `study -> sleep -> per-domain retention check -> incremental checkpoint` cycles,
//! structured JSONL telemetry (`metrics.jsonl`), and local Unix socket IPC (`M16`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use neuroaxis_core::{
    ArbitratorConfig, AudioSpatialTelemetry, ConceptId, EpochTelemetry, Jepa1Config,
    Jepa1Observation, Jepa1TelemetrySnapshot, LanguageTag, ModalityId, S1Observation,
    S1TelemetrySnapshot, SemanticRelationKind, SensoryFrame, SensoryInput, SkillId, ThoughtState,
    l2_normalize, stable_hash, tokenize_words,
};
use neuroaxis_ingest::curriculum::{
    AudioFolderCurriculumIndex, CocoCurriculumIndex, CurriculumItem, CurriculumSourceKind,
    CurriculumSourceSpec, PermissiveVisionIndex, read_permissive_jsonl_chunk, read_tech_docs_chunk,
};
use neuroaxis_memory::{
    AssociativeMemory, IngestionCursorStore, RelationSource, StudyCursor, WalConfig,
};
use serde::{Deserialize, Serialize};

use crate::audio_spatial::{
    ACOUSTIC_DETAIL_MAX_PCM, AcousticDetailEntry, Audio3PlaneBurstAccumulator, AudioFocusTarget,
    PipewireMicSource, extract_fine_log_mel_24x16, extract_spatial_audio_cue,
};
use crate::camera::{
    CAMERA_THUMB_SIZE, CameraPose, CameraTelemetrySnapshot, LiveCameraSource,
    PoseQueriedCanvas, encode_rgb_frame_png_base64,
};
use crate::code_sandbox::CodeRealizerPipeline;
use crate::decoders::LlmTalkerEndpoint;
use crate::discourse::{normalize_discourse_text_with_grammar, segment_clauses_with_grammar};
use crate::grammar_rules::{GrammarRuleStore, default_grammar_rule_store};
use crate::engine::CognitiveEngine;
use crate::inner_voice::{InnerVoiceConfig, InnerVoiceInputPipeline, InnerVoiceOutputPipeline};
use crate::ipc::IpcServer;
use crate::jepa1::{Jepa1Handle, Jepa1Runtime, MosaicExpertBank};
use crate::model::WorkspaceError;
use crate::neural_encoders::{
    NeuralPerceptualEncoders, VIDEO_CLIP_FRAMES, rgb_frame_to_chw, waveform_to_log_mel_40x64,
};
use crate::speech_stream::StreamingSpeechSession;
use crate::output_pipeline::{AgentBridgeCommandDecoder, DecoderRegistry, OutputSubscriber};
use crate::perceptual::{
    AudioSpectrogramPipeline, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    VisionFileOrFramePipeline, compute_audio_window_ranges, extract_audio_descriptor_from_waveform,
    extract_vision_descriptor_96, project_perceptual_base, read_wav_mono,
};
use crate::reactive::{JEPA1_BANK_FILE, S1_SKILLS_FILE};
use crate::reasoning::{CognitiveGoal, S2GoalStack};
use crate::runtime::{
    CognitiveRuntime, RuntimeConfig, RuntimeEngineSnapshot, RuntimeHandle, RuntimeLoopStats,
};
use crate::soak::read_process_rss_mib;
use crate::system1::{
    S1SkillBank, S2Demonstration, S2ToS1Compiler, SafetyConfig, System1Handle, System1Runtime,
};
use crate::voice_synth::{AudioSpeechDecoder, VoiceProsodyConfig};

/// Input specification for one queued autonomous study source in `NeuroaxisDaemon`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StudyJobKind {
    /// Line-oriented `.txt` or JSONL (`.jsonl` with `"text"` field) dataset resumed via `byte_offset`.
    TextFile { path: PathBuf, lang: LanguageTag },
    /// In-memory batch of lines resumed via `record_index`.
    TextCorpusInline { lines: Vec<String>, lang: LanguageTag },
    /// Still image file (`.png`, `.jpg`, `.ppm`) ingested through `VisionFileOrFramePipeline`.
    ImageFile {
        path: PathBuf,
        caption: Option<String>,
        lang: LanguageTag,
    },
    /// PCM WAV clip ingested through `AudioSpectrogramPipeline`.
    AudioFile {
        path: PathBuf,
        label: Option<String>,
        lang: LanguageTag,
    },
    /// Telemetry CSV snapshot ingested through `SensorTelemetryPipeline`.
    TelemetryCsv { path: PathBuf },
    /// Resumable Milestone 19 multimodal curriculum stream (Wiki JSONL, TinyStories, TechDocs, COCO, ESC-50).
    CurriculumStream { source: CurriculumSourceKind },
}

/// Persistent queued study unit tracked in `study_queue.json` and `cursors.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyJobSpec {
    pub job_id: String,
    pub kind: StudyJobKind,
    pub max_items: Option<usize>,
}

/// Persistent daemon study queue saved atomically to `study_queue.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyQueueState {
    pub pending: VecDeque<StudyJobSpec>,
    pub completed_ids: Vec<String>,
    pub items_studied_total: u64,
    #[serde(default)]
    pub modality_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub modality_dropout_applied: u64,
    /// Open [`GoalKind::EpistemicGap`](crate::reasoning::GoalKind) goals, kept across restarts (`M114`).
    #[serde(default)]
    pub epistemic_gaps: Vec<(ConceptId, String)>,
}

impl StudyQueueState {
    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let bytes = fs::read(path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading '{}': {e}", path.display()))
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            WorkspaceError::Store(format!("failed parsing '{}': {e}", path.display()))
        })
    }

    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    WorkspaceError::Store(format!("failed creating '{}': {e}", parent.display()))
                })?;
            }
        }
        let tmp = path.with_extension("json.part");
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| {
            WorkspaceError::Store(format!("failed serializing study queue: {e}"))
        })?;
        {
            let mut f = fs::File::create(&tmp).map_err(|e| {
                WorkspaceError::Store(format!("failed creating '{}': {e}", tmp.display()))
            })?;
            std::io::Write::write_all(&mut f, &bytes).map_err(|e| {
                WorkspaceError::Store(format!("failed writing '{}': {e}", tmp.display()))
            })?;
            f.sync_data().map_err(|e| {
                WorkspaceError::Store(format!("failed syncing '{}': {e}", tmp.display()))
            })?;
        }
        fs::rename(&tmp, path).map_err(|e| {
            WorkspaceError::Store(format!("failed renaming '{}': {e}", path.display()))
        })?;
        Ok(())
    }

    /// Enqueues `job` unless the same `job_id` is already pending or completed.
    /// Returns `true` if newly queued.
    pub fn enqueue_unique(&mut self, job: StudyJobSpec) -> bool {
        if self.pending.iter().any(|j| j.job_id == job.job_id)
            || self.completed_ids.iter().any(|id| id == &job.job_id)
        {
            return false;
        }
        self.pending.push_back(job);
        true
    }
}

/// Structured periodic health sample appended as JSONL to `<session_dir>/metrics.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonMetricSample {
    pub timestamp_unix_secs: u64,
    pub epoch: u64,
    pub sleep_cycles: u64,
    pub concepts: usize,
    pub nameless: usize,
    #[serde(default)]
    pub merged: usize,
    pub quarantined: usize,
    pub retention_rollbacks: u64,
    pub worst_domain_retention: Option<f32>,
    pub worst_domain: Option<String>,
    #[serde(default)]
    pub domain_retentions: BTreeMap<String, f32>,
    #[serde(default)]
    pub perceptual_adapter_updates: u64,
    pub mean_step_ms: f64,
    pub steady_step_ms: f64,
    pub rss_mib: f64,
    pub vram_mib: f64,
    pub active_job: Option<String>,
    pub pending_jobs: usize,
    pub completed_jobs: usize,
    pub items_studied_total: u64,
    #[serde(default)]
    pub modality_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub modality_dropout_applied: u64,
    #[serde(default)]
    pub affect_valence: f32,
    #[serde(default)]
    pub affect_pain: f32,
    #[serde(default)]
    pub affect_joy: f32,
}

/// Drive-directed study job selector (`M32`, `D-005`): pauses study (`None`) under overload pain
/// or high fatigue, escapes boring mastered streams (`lp ≈ 0`), and avoids painful Noisy-TV streams.
pub fn select_affective_study_job_index(
    pending: &VecDeque<StudyJobSpec>,
    stream_lp: &std::collections::HashMap<String, f32>,
    stream_pain: &std::collections::HashMap<String, f32>,
    affect: &neuroaxis_core::AffectSnapshot,
) -> Option<usize> {
    if pending.is_empty() || affect.overload_pain > 0.25 || affect.fatigue > 0.82 {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (idx, job) in pending.iter().enumerate() {
        let lp = stream_lp.get(&job.job_id).copied().unwrap_or(0.25);
        let pain = stream_pain.get(&job.job_id).copied().unwrap_or(0.0);
        let novelty_bonus = if affect.boredom > 0.25 && !stream_lp.contains_key(&job.job_id) {
            0.30
        } else {
            0.0
        };
        let score = lp + novelty_bonus - 1.2 * pain;
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    Some(best_idx)
}

/// Full live status returned to `neuroaxis chat --attach`, `neuroaxis-inspector --attach`, or IPC tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub engine: RuntimeEngineSnapshot,
    pub loop_stats: RuntimeLoopStats,
    pub rss_mib: f64,
    pub active_job: Option<String>,
    pub pending_jobs: usize,
    pub completed_jobs: usize,
    pub items_studied_total: u64,
    #[serde(default)]
    pub modality_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub modality_dropout_applied: u64,
    pub connected_subscribers: usize,
    pub session_dir: String,
    pub socket_path: String,
    #[serde(default)]
    pub enable_inner_voice: bool,
    #[serde(default)]
    pub talker_endpoint: Option<String>,
    #[serde(default)]
    pub s1_snapshot: S1TelemetrySnapshot,
    #[serde(default)]
    pub jepa1_snapshot: Jepa1TelemetrySnapshot,
    #[serde(default)]
    pub audio_spatial: AudioSpatialTelemetry,
    #[serde(default)]
    pub active_goals: Vec<CognitiveGoal>,
    #[serde(default)]
    pub enable_realizer: bool,
    #[serde(default)]
    pub enable_camera: bool,
    #[serde(default)]
    pub camera_telemetry: CameraTelemetrySnapshot,
    #[serde(default)]
    pub latest_vocoder_output: Option<neuroaxis_core::TalkerOutput>,
    #[serde(default)]
    pub voice_backend: String,
    #[serde(default)]
    pub discourse_ruminations_total: u64,
    #[serde(default)]
    pub mental_rehearsals_total: u64,
    #[serde(default)]
    pub mental_sketches_accepted_total: u64,
}

fn default_true() -> bool {
    true
}

fn default_camera_device() -> String {
    #[cfg(target_os = "macos")]
    {
        "0".to_string()
    }
    #[cfg(not(target_os = "macos"))]
    {
        "/dev/video0".to_string()
    }
}

fn default_camera_fps() -> f32 {
    4.0
}

fn default_prefetch_workers() -> usize {
    4
}

fn default_modality_dropout_prob() -> f32 {
    0.25
}

/// Configuration for [`NeuroaxisDaemon`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonConfig {
    pub session_dir: PathBuf,
    pub socket_path: PathBuf,
    pub tick_hz: f32,
    pub study_block_items: usize,
    pub sleep_every_study_items: u64,
    pub sleep_ticks: usize,
    pub checkpoint_every_sleeps: u64,
    pub metrics_every_study_items: u64,
    pub max_epochs: Option<u64>,
    pub exit_when_queue_empty: bool,
    pub inter_item_yield_ms: u64,
    pub wal_config: WalConfig,
    #[serde(default)]
    pub checkpoint_dir: Option<PathBuf>,
    #[serde(default = "default_true")]
    pub interleave_jobs: bool,
    #[serde(default = "default_modality_dropout_prob")]
    pub modality_dropout_prob: f32,
    #[serde(default)]
    pub talker_endpoint: Option<LlmTalkerEndpoint>,
    #[serde(default)]
    pub broca_realizer_endpoint: Option<crate::thought_realizer::LocalBrocaEndpoint>,
    #[serde(default)]
    pub enable_inner_voice: bool,
    #[serde(default)]
    pub inner_voice_config: InnerVoiceConfig,
    #[serde(default = "default_true")]
    pub use_host_fast_path: bool,
    #[serde(default = "default_prefetch_workers")]
    pub prefetch_workers: usize,
    #[serde(default = "default_true")]
    pub enable_system1: bool,
    #[serde(default = "default_true")]
    pub enable_jepa1: bool,
    #[serde(default)]
    pub enable_mic: bool,
    #[serde(default)]
    pub enable_agent_commands: bool,
    #[serde(default)]
    pub enable_voice_output: bool,
    #[serde(default)]
    pub enable_voice_playback: bool,
    #[serde(default)]
    pub enable_realizer: bool,
    #[serde(default)]
    pub realizer_ckpt_path: Option<PathBuf>,
    #[serde(default)]
    pub realizer_bpe_path: Option<PathBuf>,
    #[serde(default)]
    pub realizer_lora_dir: Option<PathBuf>,
    #[serde(default)]
    pub enable_camera: bool,
    #[serde(default = "default_true")]
    pub enable_imagination: bool,
    #[serde(default)]
    pub enable_affect_meta_params: bool,
    #[serde(default = "default_camera_device")]
    pub camera_device: String,
    #[serde(default = "default_camera_fps")]
    pub camera_fps: f32,
    #[serde(default)]
    pub activate_jepa1_immediately: bool,
    #[serde(default)]
    pub execution_mode: neuroaxis_core::ExecutionMode,
}

impl DaemonConfig {
    pub fn for_paths(session_dir: PathBuf, socket_path: PathBuf) -> Self {
        Self {
            session_dir,
            socket_path,
            tick_hz: 10.0,
            study_block_items: 8,
            sleep_every_study_items: 24,
            sleep_ticks: 12,
            checkpoint_every_sleeps: 1,
            metrics_every_study_items: 16,
            max_epochs: None,
            exit_when_queue_empty: false,
            inter_item_yield_ms: 0,
            wal_config: WalConfig::default(),
            checkpoint_dir: None,
            interleave_jobs: true,
            modality_dropout_prob: default_modality_dropout_prob(),
            talker_endpoint: None,
            broca_realizer_endpoint: None,
            enable_inner_voice: true,
            inner_voice_config: InnerVoiceConfig::default(),
            use_host_fast_path: true,
            prefetch_workers: default_prefetch_workers(),
            enable_system1: true,
            enable_jepa1: true,
            enable_mic: false,
            enable_agent_commands: false,
            enable_voice_output: false,
            enable_voice_playback: false,
            enable_realizer: false,
            realizer_ckpt_path: None,
            realizer_bpe_path: None,
            realizer_lora_dir: None,
            enable_camera: false,
            enable_imagination: true,
            enable_affect_meta_params: false,
            camera_device: default_camera_device(),
            camera_fps: default_camera_fps(),
            activate_jepa1_immediately: false,
            execution_mode: neuroaxis_core::ExecutionMode::EmbodiedRealtime,
        }
    }
}

/// Final telemetry summary returned when [`NeuroaxisDaemon`] stops cleanly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStopSummary {
    pub final_epoch: u64,
    pub sleep_cycles: u64,
    pub items_studied_total: u64,
    #[serde(default)]
    pub modality_counts: BTreeMap<String, u64>,
    #[serde(default)]
    pub modality_dropout_applied: u64,
    pub pending_jobs: usize,
    pub completed_jobs: usize,
    pub retention_rollbacks: u64,
    pub worst_domain_retention: Option<f32>,
    pub worst_domain: Option<String>,
    pub wrote_final_checkpoint: bool,
}

/// Shared daemon coordination state accessed briefly by scheduler and IPC handlers.
pub struct DaemonSharedState {
    pub cfg: DaemonConfig,
    pub queue: StudyQueueState,
    pub cursors: IngestionCursorStore,
    pub active_job: Option<String>,
    pub s1_handle: Option<System1Handle>,
    pub s1_snapshot: S1TelemetrySnapshot,
    pub jepa1_handle: Option<Jepa1Handle>,
    pub jepa1_snapshot: Jepa1TelemetrySnapshot,
    pub audio_spatial: AudioSpatialTelemetry,
    pub goal_stack: S2GoalStack,
    pub realizer_loaded: bool,
    pub camera_telemetry: CameraTelemetrySnapshot,
    pub latest_camera_png_b64: Option<String>,
    pub latest_vocoder_slot: Arc<Mutex<Option<neuroaxis_core::TalkerOutput>>>,
    pub latest_verified_slot: Arc<Mutex<Option<crate::thought_realizer::VerifiedReplyMeta>>>,
    pub voice_backend: String,
    pub style_reload_generation: Arc<AtomicU64>,
    pub discourse_ruminations_total: u64,
    pub last_rumination_at: Option<Instant>,
    pub mental_rehearsals_total: u64,
    pub last_rehearsal_at: Option<Instant>,
    pub mental_sketches_accepted_total: u64,
}

fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn queue_path(session_dir: &Path) -> PathBuf {
    session_dir.join("study_queue.json")
}

fn cursors_path(session_dir: &Path) -> PathBuf {
    session_dir.join("cursors.json")
}

fn metrics_path(session_dir: &Path) -> PathBuf {
    session_dir.join("metrics.jsonl")
}

/// Converts discovered multimodal [`CurriculumSourceSpec`] entries into daemon study jobs.
pub fn study_jobs_from_curriculum(sources: Vec<CurriculumSourceSpec>) -> Vec<StudyJobSpec> {
    sources
        .into_iter()
        .map(|s| StudyJobSpec {
            job_id: s.source_id,
            kind: StudyJobKind::CurriculumStream { source: s.kind },
            max_items: s.max_items,
        })
        .collect()
}

/// Reads up to `max_samples` most recent longitudinal [`DaemonMetricSample`] entries from
/// `<session_dir>/metrics.jsonl`.
pub fn read_metrics_history(
    session_dir: &Path,
    max_samples: usize,
) -> Result<Vec<DaemonMetricSample>, WorkspaceError> {
    let path = metrics_path(session_dir);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let file = File::open(&path)
        .map_err(|e| WorkspaceError::Store(format!("failed reading '{}': {e}", path.display())))?;
    let reader = BufReader::new(file);
    let mut ring: VecDeque<DaemonMetricSample> = VecDeque::with_capacity(max_samples.max(1));
    let limit = max_samples.max(1);
    for line in reader.lines() {
        let Ok(raw) = line else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(sample) = serde_json::from_str::<DaemonMetricSample>(trimmed) {
            if ring.len() >= limit {
                ring.pop_front();
            }
            ring.push_back(sample);
        }
    }
    Ok(ring.into_iter().collect())
}

/// Collects a full [`DaemonStatus`] snapshot from the running runtime and shared daemon state.
pub fn build_daemon_status(
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
    subscriber_count: &Arc<AtomicUsize>,
) -> Result<DaemonStatus, WorkspaceError> {
    let engine = handle.engine_snapshot()?;
    let loop_stats = handle.stats()?;
    let rss_mib = read_process_rss_mib();
    let guard = shared
        .lock()
        .map_err(|_| WorkspaceError::Store("daemon shared state lock poisoned".to_string()))?;
    let s1_snapshot = guard
        .s1_handle
        .as_ref()
        .map(System1Handle::telemetry)
        .unwrap_or_else(|| guard.s1_snapshot.clone());
    let jepa1_snapshot = guard
        .jepa1_handle
        .as_ref()
        .map(Jepa1Handle::telemetry)
        .unwrap_or_else(|| guard.jepa1_snapshot.clone());
    Ok(DaemonStatus {
        engine,
        loop_stats,
        rss_mib,
        active_job: guard.active_job.clone(),
        pending_jobs: guard.queue.pending.len(),
        completed_jobs: guard.queue.completed_ids.len(),
        items_studied_total: guard.queue.items_studied_total,
        modality_counts: guard.queue.modality_counts.clone(),
        modality_dropout_applied: guard.queue.modality_dropout_applied,
        connected_subscribers: subscriber_count.load(Ordering::Relaxed),
        session_dir: guard.cfg.session_dir.display().to_string(),
        socket_path: guard.cfg.socket_path.display().to_string(),
        enable_inner_voice: guard.cfg.enable_inner_voice,
        talker_endpoint: guard.cfg.talker_endpoint.as_ref().map(|e| e.describe()),
        s1_snapshot,
        jepa1_snapshot,
        audio_spatial: guard.audio_spatial.clone(),
        active_goals: guard.goal_stack.active_goals().to_vec(),
        enable_realizer: guard.realizer_loaded,
        enable_camera: guard.cfg.enable_camera,
        camera_telemetry: guard.camera_telemetry.clone(),
        latest_vocoder_output: guard
            .latest_vocoder_slot
            .lock()
            .ok()
            .and_then(|v| v.clone()),
        voice_backend: guard.voice_backend.clone(),
        discourse_ruminations_total: guard.discourse_ruminations_total,
        mental_rehearsals_total: guard.mental_rehearsals_total,
        mental_sketches_accepted_total: guard.mental_sketches_accepted_total,
    })
}

fn append_metric_sample(
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
    subscriber_count: &Arc<AtomicUsize>,
) {
    let Ok(status) = build_daemon_status(handle, shared, subscriber_count) else {
        return;
    };
    let sample = DaemonMetricSample {
        timestamp_unix_secs: unix_secs_now(),
        epoch: status.engine.epoch,
        sleep_cycles: status.engine.sleep_cycles,
        concepts: status.engine.concepts,
        nameless: status.engine.nameless,
        merged: status.engine.merged,
        quarantined: status.engine.quarantined,
        retention_rollbacks: status.engine.retention_rollbacks,
        worst_domain_retention: status.engine.worst_domain_retention,
        worst_domain: status.engine.worst_domain.clone(),
        domain_retentions: status.engine.domain_retentions.clone(),
        perceptual_adapter_updates: status.engine.perceptual_adapter_updates,
        mean_step_ms: status.loop_stats.mean_step_ms,
        steady_step_ms: status.loop_stats.steady_step_ms,
        rss_mib: status.rss_mib,
        vram_mib: status.engine.vram_mib,
        active_job: status.active_job,
        pending_jobs: status.pending_jobs,
        completed_jobs: status.completed_jobs,
        items_studied_total: status.items_studied_total,
        modality_counts: status.modality_counts,
        modality_dropout_applied: status.modality_dropout_applied,
        affect_valence: status.engine.affect.valence,
        affect_pain: status.engine.affect.pain,
        affect_joy: status.engine.affect.joy,
    };
    let session_dir = PathBuf::from(&status.session_dir);
    let path = metrics_path(&session_dir);
    if let Ok(line) = serde_json::to_string(&sample) {
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(f, "{line}");
        }
    }
}

fn persist_queue_and_cursors(shared: &Arc<Mutex<DaemonSharedState>>) {
    let Ok(mut guard) = shared.lock() else {
        return;
    };
    guard.queue.epistemic_gaps = guard.goal_stack.open_gaps();
    let _ = guard.queue.save_json(&queue_path(&guard.cfg.session_dir));
    let _ = guard.cursors.save_json(&cursors_path(&guard.cfg.session_dir));
}

/// Thinks once between idle checkpoints and syncs the resulting epistemic gaps (`M114`).
fn think_while_idle(handle: &RuntimeHandle, shared: &Arc<Mutex<DaemonSharedState>>) {
    let (open, rum_seed, should_ruminate): (Vec<ConceptId>, String, bool) = shared
        .lock()
        .map(|g| {
            let gaps = g.goal_stack.open_gaps();
            let seed = gaps
                .first()
                .map(|(_, s)| s.clone())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "idle".to_string());
            let ids = gaps.into_iter().map(|(c, _)| c).collect();
            let cooldown_ok = g
                .last_rumination_at
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(30));
            (ids, seed, cooldown_ok)
        })
        .unwrap_or_else(|_| (Vec::new(), "idle".to_string(), false));
    let Ok(report) = handle.think_silently(open) else {
        return;
    };
    if let Ok(mut g) = shared.lock() {
        for cid in report.closed_gaps {
            g.goal_stack.close_epistemic_gap(cid);
        }
        for (cid, surface) in report.gaps {
            g.goal_stack.note_epistemic_gap(cid, &surface);
        }
    }
    if should_ruminate {
        let lang = handle
            .engine_snapshot()
            .map(|s| s.preferred_lang)
            .unwrap_or_else(|_| LanguageTag::new("en"));
        if let Ok(steps) = handle.ruminate_discourse_background(lang, rum_seed) {
            if let Ok(mut g) = shared.lock() {
                g.last_rumination_at = Some(Instant::now());
                if steps > 0 {
                    g.discourse_ruminations_total =
                        g.discourse_ruminations_total.saturating_add(1);
                }
            }
        } else if let Ok(mut g) = shared.lock() {
            g.last_rumination_at = Some(Instant::now());
        }
    }
    let should_rehearse = shared
        .lock()
        .map(|g| {
            g.last_rehearsal_at
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(60))
        })
        .unwrap_or(false);
    if should_rehearse {
        if let Ok(rep) = handle.rehearse_in_imagination(2) {
            if let Ok(mut g) = shared.lock() {
                g.last_rehearsal_at = Some(Instant::now());
                g.mental_rehearsals_total =
                    g.mental_rehearsals_total.saturating_add(rep.rollouts_run as u64);
            }
        } else if let Ok(mut g) = shared.lock() {
            g.last_rehearsal_at = Some(Instant::now());
        }
    }
    if let Ok(snap) = handle.engine_snapshot() {
        if snap.epistemic_dispersion >= 0.45 {
            if let Ok(true) =
                handle.try_deliberative_mental_sketch(snap.epoch, snap.epistemic_dispersion, None)
            {
                if let Ok(mut g) = shared.lock() {
                    g.mental_sketches_accepted_total =
                        g.mental_sketches_accepted_total.saturating_add(1);
                }
            }
        }
    }
}

fn maybe_consolidate_style_adapters_in_sleep(
    cfg: &DaemonConfig,
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
) {
    let Some(ckpt_dir) = cfg.checkpoint_dir.as_deref() else {
        return;
    };
    let data_root = ckpt_dir
        .parent()
        .unwrap_or_else(|| Path::new("data"))
        .to_path_buf();
    let style_cfg = crate::style_consolidation::SleepStyleConsolidationConfig::default();
    match handle.consolidate_style_adapters_in_sleep(
        ckpt_dir.to_path_buf(),
        data_root,
        cfg.session_dir.clone(),
        style_cfg,
    ) {
        Ok(Some(_rep)) => {
            if let Ok(g) = shared.lock() {
                g.style_reload_generation.fetch_add(1, Ordering::Release);
            }
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("[daemon] sleep style consolidation skipped/failed: {e}");
        }
    }
}

fn parse_text_record_line(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(txt) = val.get("text").and_then(|v| v.as_str()) {
                let clean = txt.trim();
                if clean.is_empty() {
                    return None;
                }
                return Some(clean.to_string());
            }
        }
    }
    Some(trimmed.to_string())
}

fn initial_cursor_for_job(job: &StudyJobSpec) -> StudyCursor {
    let modality = match &job.kind {
        StudyJobKind::TextFile { .. } | StudyJobKind::TextCorpusInline { .. } => ModalityId::text(),
        StudyJobKind::ImageFile { .. } => ModalityId::vision(),
        StudyJobKind::AudioFile { .. } => ModalityId::audio(),
        StudyJobKind::TelemetryCsv { .. } => ModalityId::sensor(),
        StudyJobKind::CurriculumStream { source } => match source {
            CurriculumSourceKind::PermissiveTextJsonl { .. }
            | CurriculumSourceKind::TechMarkdownDocs { .. } => ModalityId::text(),
            CurriculumSourceKind::CocoCaptions { .. }
            | CurriculumSourceKind::PermissiveVisionManifest { .. } => ModalityId::vision(),
            CurriculumSourceKind::AudioFolder { .. } => ModalityId::audio(),
        },
    };
    StudyCursor {
        source_id: job.job_id.clone(),
        modality,
        byte_offset: 0,
        record_index: 0,
        items_ingested: 0,
        last_epoch: 0,
        completed: false,
    }
}

struct DaemonInnerVoiceSubscriber {
    tx: mpsc::SyncSender<(ThoughtState, Vec<f32>)>,
}

impl OutputSubscriber for DaemonInnerVoiceSubscriber {
    fn name(&self) -> &'static str {
        "daemon_inner_voice_async"
    }

    fn on_epoch(&mut self, thought: &ThoughtState, engine: &CognitiveEngine) {
        if thought.is_idle
            || thought.telemetry.is_inner_voice
            || thought.telemetry.is_imagination
            || engine.is_corpus_study_mode()
        {
            return;
        }
        // Strictly non-blocking so external LLM latency can never stall the neural thread.
        let _ = self
            .tx
            .try_send((thought.clone(), engine.workspace_summary().to_vec()));
    }
}

/// Spawns a non-blocking async [`InnerVoiceOutputPipeline`] worker attached to `handle`.
pub fn spawn_async_inner_voice_worker(
    handle: RuntimeHandle,
    concept_dim: usize,
    ckpt_dir: Option<PathBuf>,
    inner_voice_config: InnerVoiceConfig,
    shutdown_flag: Arc<AtomicBool>,
) -> Result<JoinHandle<()>, WorkspaceError> {
    let (tx, rx) = mpsc::sync_channel::<(ThoughtState, Vec<f32>)>(4);
    handle.attach_subscriber(Box::new(DaemonInnerVoiceSubscriber { tx }))?;
    let mut output = match ckpt_dir {
        Some(dir) => InnerVoiceOutputPipeline::from_ckpt_dir(
            inner_voice_config,
            &dir,
            concept_dim,
            burn::prelude::Device::flex(),
        ),
        None => InnerVoiceOutputPipeline::with_native_fallback(inner_voice_config),
    };
    let input = InnerVoiceInputPipeline::new();

    std::thread::Builder::new()
        .name("neuroaxis-inner-voice".to_string())
        .spawn(move || {
            while !shutdown_flag.load(Ordering::Relaxed) {
                match rx.recv_timeout(Duration::from_millis(80)) {
                    Ok((thought, ws)) => {
                        output.observe_external_stimulus();
                        let max_chain =
                            (output.config().max_deliberative_chain as usize).clamp(1, 3);
                        let mut curr_thought = thought;
                        let mut curr_ws = ws;
                        for step in 0..max_chain {
                            if shutdown_flag.load(Ordering::Relaxed) {
                                break;
                            }
                            let Some(utt) = output.evaluate_thought(&curr_thought, &curr_ws) else {
                                break;
                            };
                            let frame = input.encode_utterance(&utt, concept_dim);
                            if step + 1 < max_chain {
                                match handle.step_and_wait(frame) {
                                    Ok(next_thought) => {
                                        curr_ws = next_thought.context_state.clone();
                                        curr_thought = next_thought;
                                    }
                                    Err(_) => break,
                                }
                            } else {
                                let _ = handle.send_input(frame);
                            }
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        })
        .map_err(|e| {
            WorkspaceError::InvalidConfig(format!("failed spawning inner-voice worker: {e}"))
        })
}

/// Bootstrap `autonomic_guard` skill used until System 2 graduates a real one during sleep.
pub fn default_daemon_s1_bank() -> Result<S1SkillBank, WorkspaceError> {
    let mut demos = Vec::with_capacity(8);
    for i in 0..8 {
        let mut obs = S1Observation::default();
        obs.sensor_channels[0] = if i % 2 == 0 { 0.8 } else { 0.2 };
        let (prim_idx, axes) = if i % 2 == 0 {
            (0usize, [0.0, 0.0, 0.0])
        } else {
            (1usize, [0.0, 0.2, 0.0])
        };
        demos.push(S2Demonstration {
            obs,
            primitive_idx: prim_idx,
            axes,
        });
    }
    let (skill_opt, _) = S2ToS1Compiler::compile_skill(
        SkillId::new("autonomic_guard"),
        &demos,
        0.75,
        24,
        0.04,
        0,
    )?;
    let mut bank = S1SkillBank::new();
    if let Some(skill) = skill_opt {
        bank.insert_compiled(skill, true);
    }
    Ok(bank)
}

/// The session's saved S1 skill bank, saving the bootstrap bank when none exists so the session
/// always holds what S1 runs (`M77`). A corrupt or skill-less file is left untouched and the
/// bootstrap skill is used for this run.
fn load_or_bootstrap_s1_bank(session_dir: &Path) -> Result<S1SkillBank, WorkspaceError> {
    let path = session_dir.join(S1_SKILLS_FILE);
    if !path.exists() {
        let bank = default_daemon_s1_bank()?;
        if let Err(e) = bank.save_json(&path) {
            eprintln!("[daemon] failed saving bootstrap System 1 skills: {e}");
        }
        return Ok(bank);
    }
    match S1SkillBank::load_json(&path) {
        Ok(bank) if bank.active().is_some() => Ok(bank),
        Ok(_) => {
            eprintln!(
                "[daemon] '{}' has no active skill; using the bootstrap System 1 skill for this run",
                path.display()
            );
            default_daemon_s1_bank()
        }
        Err(e) => {
            eprintln!("[daemon] {e}; using the bootstrap System 1 skill for this run");
            default_daemon_s1_bank()
        }
    }
}

/// The session's `JEPA-1` MOSAIC bank when present and readable, else an empty default bank.
fn load_session_jepa1_bank(session_dir: &Path) -> MosaicExpertBank {
    let path = session_dir.join(JEPA1_BANK_FILE);
    if path.exists() {
        match MosaicExpertBank::load_json(&path) {
            Ok(bank) => return bank,
            Err(e) => eprintln!("[daemon] {e}; starting JEPA-1 with an empty bank"),
        }
    }
    MosaicExpertBank::new(Jepa1Config::default())
}

fn spawn_daemon_system1(session_dir: &Path) -> Result<System1Handle, WorkspaceError> {
    let handle = System1Runtime::spawn(
        load_or_bootstrap_s1_bank(session_dir)?,
        SafetyConfig::default(),
        ArbitratorConfig::default(),
        50.0,
    )?;
    handle.update_observation(S1Observation::default());
    Ok(handle)
}

fn run_daemon_mic_loop(
    handle: RuntimeHandle,
    concept_dim: usize,
    neural_encoders: NeuralPerceptualEncoders,
    checkpoint_dir: Option<PathBuf>,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let Ok(mut mic) = PipewireMicSource::spawn(16_000, 1024) else {
        return;
    };
    let mut burst_acc = Audio3PlaneBurstAccumulator::default();
    let audio_pipe = AudioSpectrogramPipeline::with_neural(neural_encoders.clone());
    let mut speech_session = neural_encoders
        .speech_streamer()
        .map(|_| StreamingSpeechSession::new(16_000));
    let speaker_enc = checkpoint_dir.and_then(|dir| {
        let path = dir.join("speaker_encoder_192d.bpk");
        if !path.is_file() {
            return None;
        }
        let infer_dev = neural_encoders.device().clone().without_autodiff();
        crate::speaker_encoder::SpeakerEncoder::new(
            &crate::speaker_encoder::SpeakerEncoderConfig::default(),
            &infer_dev,
        )
        .load_checkpoint(&path)
        .ok()
    });
    while !shutdown_flag.load(Ordering::Relaxed) {
        if let Some(buf) = mic.recv_timeout(Duration::from_millis(120)) {
            if let (Some(sess), Some(streamer)) =
                (speech_session.as_mut(), neural_encoders.speech_streamer())
            {
                let mono = buf.to_mono();
                if let Ok(Some(em)) = sess.push_pcm_chunk(&mono, streamer, neural_encoders.device()) {
                    let clean = em.verbatim_text.trim().to_string();
                    if !clean.is_empty() && em.confidence >= 0.45 {
                        let _ = handle.send_input(SensoryInput::Utterance {
                            lang: LanguageTag::en(),
                            text: clean,
                        });
                    }
                }
            }
            let mut last_az_est = 0.0f32;
            let mut last_focus_active = false;
            if let Ok(cue) = extract_spatial_audio_cue(&buf, 64) {
                let az_deg = (cue.azimuth_est * 90.0).clamp(-90.0, 90.0);
                let ild_db = cue.wideband_ild_db;
                let focus_active = ild_db.abs() > 1.5 || az_deg.abs() > 8.0;
                last_az_est = cue.azimuth_est;
                last_focus_active = focus_active;
                if let Ok(mut g) = shared.lock() {
                    g.audio_spatial = AudioSpatialTelemetry {
                        is_stereo: cue.is_stereo,
                        azimuth_deg: az_deg,
                        ild_db,
                        focus_active,
                        detail_entries: g.audio_spatial.detail_entries,
                    };
                }
            }
            if let Some(burst) = burst_acc.push_chunk(&buf) {
                let focus_target = if last_focus_active {
                    Some(AudioFocusTarget {
                        azimuth: Some(last_az_est),
                        pitch_band_hz: None,
                    })
                } else {
                    None
                };
                if let Ok(mut out) =
                    audio_pipe.encode_3plane(&burst, focus_target.as_ref(), 0, concept_dim)
                {
                    if let Some(ref spk_enc) = speaker_enc {
                        let mono = burst.to_mono();
                        let voiced_secs = (mono.len() as f32 / burst.sample_rate.max(1) as f32)
                            .max(0.05);
                        let infer_dev = neural_encoders.device().clone().without_autodiff();
                        if let Ok(emb) = spk_enc.encode_waveform(&mono, burst.sample_rate, &infer_dev)
                        {
                            if !emb.is_empty() {
                                out.detail_entry.speaker_embedding = Some(emb.clone());
                                let _ = handle.observe_spoken_audio(
                                    emb,
                                    mono,
                                    burst.sample_rate,
                                    voiced_secs,
                                );
                            }
                        }
                    }
                    let semantic_emb = out.semantic_frame.embedding.clone();
                    let mut frames = vec![out.semantic_frame];
                    if let Some(sf) = out.spatial_cue.spatial_frame {
                        frames.push(sf);
                    }
                    if let Some(ff) = out.focus_frame {
                        frames.push(ff);
                    }
                    let _ = handle.send_input(SensoryInput::MultiFrame(frames));
                    let _ = handle.record_acoustic_detail(out.detail_entry);
                    if let Ok(snap) = handle.engine_snapshot() {
                        if let Ok(mut g) = shared.lock() {
                            g.audio_spatial.detail_entries = snap.acoustic_detail_entries;
                        }
                        if snap.epistemic_dispersion >= 0.45 {
                            if let Ok(true) = handle.try_mental_sketch(
                                snap.epoch,
                                crate::multimodal_monitor::SketchModality::Audio,
                                snap.epistemic_dispersion,
                                semantic_emb,
                            ) {
                                if let Ok(mut g) = shared.lock() {
                                    g.mental_sketches_accepted_total =
                                        g.mental_sketches_accepted_total.saturating_add(1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    mic.stop();
}

/// Live `--cam` V4L2/PipeWire camera ingestion loop (`M64`, `R-109` `MeRoPE`, `R-112` `WorldCrafter`).
#[allow(clippy::too_many_arguments)]
fn run_daemon_camera_loop(
    handle: RuntimeHandle,
    dim: usize,
    neural_encoders: NeuralPerceptualEncoders,
    dorsal_ckpt: Option<PathBuf>,
    device_path: String,
    fps: f32,
    shared_visual_bank: Arc<Mutex<crate::imagination_renderer::VisualDetailBank>>,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown: Arc<AtomicBool>,
) {
    let Ok(mut cam) = LiveCameraSource::spawn_v4l2_wh(
        &device_path,
        fps,
        crate::camera::CAMERA_CAPTURE_WIDTH,
        crate::camera::CAMERA_CAPTURE_HEIGHT,
    ) else {
        if let Ok(mut g) = shared.lock() {
            g.camera_telemetry.active = false;
            g.camera_telemetry.device = device_path;
        }
        return;
    };
    let mut pose_canvas = PoseQueriedCanvas::new(dim, 64);
    let mut mono_pose_tracker = dorsal_ckpt
        .as_deref()
        .filter(|_| neural_encoders.vision_dual_tower().is_some())
        .and_then(|p| {
            crate::dorsal_3d::MonocularPoseTracker::load_checkpoint(p, neural_encoders.device())
                .ok()
        });
    let mut diff_grid = crate::perceptual::FrameDiffGrid::new(8, 6, 0.04);
    let mut frame_window: VecDeque<Vec<f32>> = VecDeque::with_capacity(VIDEO_CLIP_FRAMES);
    let t_start = Instant::now();
    let mut frames_captured = 0u64;
    let mut alpha_sum = 0.0f32;
    let poll_ms = ((1000.0 / fps.clamp(1.0, 30.0)) * 0.5).round() as u64;

    if let Ok(mut g) = shared.lock() {
        g.camera_telemetry.active = true;
        g.camera_telemetry.device = device_path.clone();
    }

    while !shutdown.load(Ordering::Relaxed) {
        let Some(frame) = cam.try_next_frame() else {
            std::thread::sleep(Duration::from_millis(poll_ms.clamp(20, 250)));
            continue;
        };
        frames_captured = frames_captured.saturating_add(1);
        let dirty_rois = diff_grid.update_and_dirty_rects(&frame, 3);
        let (raw_emb, raw_feat_opt, vision_slots, vision_slot_boxes) =
            match neural_encoders.encode_rgb_frame_multicrop(&frame, &dirty_rois) {
                Ok(Some(mc)) => (l2_normalize(&mc.embedding), None, mc.slots, mc.slot_boxes),
                _ => {
                    let desc = extract_vision_descriptor_96(&frame);
                    let Ok(emb) = project_perceptual_base(&ModalityId::vision(), &desc, dim) else {
                        continue;
                    };
                    (emb, Some(desc), Vec::new(), Vec::new())
                }
            };
        let pose = match (mono_pose_tracker.as_mut(), neural_encoders.vision_dual_tower()) {
            (Some(tracker), Some(dual)) => tracker
                .step_rgb_frame(dual, &frame, neural_encoders.device())
                .map(|(p, _)| p)
                .unwrap_or_default(),
            _ => CameraPose::default(),
        };
        let (canonical_emb, _revisit, alpha) = pose_canvas.observe(&raw_emb, &pose);
        alpha_sum += alpha;
        let thumb_b64 = encode_rgb_frame_png_base64(&frame, CAMERA_THUMB_SIZE).ok();

        if neural_encoders.has_temporal_vision() {
            if frame_window.len() >= VIDEO_CLIP_FRAMES {
                frame_window.pop_front();
            }
            frame_window.push_back(canonical_emb.clone());
            if frame_window.len() == VIDEO_CLIP_FRAMES
                && frames_captured.is_multiple_of(VIDEO_CLIP_FRAMES as u64)
            {
                let d = canonical_emb.len();
                let mut video_emb = vec![0.0_f32; d];
                for f in &frame_window {
                    for (dst, &v) in video_emb.iter_mut().zip(f.iter()) {
                        *dst += v;
                    }
                }
                let _ = handle.send_input(SensoryInput::PerceptualFrame(SensoryFrame {
                    modality: ModalityId::video(),
                    embedding: l2_normalize(&video_emb),
                    raw_features: None,
                    text: None,
                    salience: 0.9,
                    source_summary: Some(format!("LiveCamVideo({device_path})")),
                    is_imagination: false,
                    slots: Vec::new(),
                    slot_boxes: Vec::new(),
                }));
            }
        }

        let snap_cam = handle.engine_snapshot().ok();
        let cur_epoch = snap_cam.as_ref().map(|s| s.epoch).unwrap_or(0);
        if let Some(ref chw) = raw_feat_opt {
            if let Ok(mut bank) = shared_visual_bank.lock() {
                bank.store(
                    canonical_emb.clone(),
                    chw.clone(),
                    cur_epoch,
                    false,
                    format!("LiveCam({device_path})"),
                );
            }
        }
        let frame_in = SensoryFrame {
            modality: ModalityId::vision(),
            embedding: canonical_emb.clone(),
            raw_features: raw_feat_opt,
            text: None,
            salience: 1.0,
            source_summary: Some(format!("LiveCam({device_path})")),
            is_imagination: false,
            slots: vision_slots,
            slot_boxes: vision_slot_boxes,
        };
        let _ = handle.send_input(SensoryInput::PerceptualFrame(frame_in));
        if let Some(ref snap) = snap_cam {
            if snap.epistemic_dispersion >= 0.45 {
                if let Ok(true) = handle.try_mental_sketch(
                    frames_captured,
                    crate::multimodal_monitor::SketchModality::Visual,
                    snap.epistemic_dispersion,
                    canonical_emb,
                ) {
                    if let Ok(mut g) = shared.lock() {
                        g.mental_sketches_accepted_total =
                            g.mental_sketches_accepted_total.saturating_add(1);
                    }
                }
            }
        }

        let elapsed = t_start.elapsed().as_secs_f32().max(0.1);
        if let Ok(mut g) = shared.lock() {
            g.camera_telemetry = CameraTelemetrySnapshot {
                active: true,
                device: device_path.clone(),
                frames_captured,
                fps: frames_captured as f32 / elapsed,
                last_pose: pose,
                stored_poses: pose_canvas.num_stored_poses(),
                revisit_hits: pose_canvas.revisit_hits,
                mean_motion_alpha: alpha_sum / (frames_captured as f32),
                last_frame_epoch: cur_epoch,
            };
            if thumb_b64.is_some() {
                g.latest_camera_png_b64 = thumb_b64;
            }
        }
    }
    cam.shutdown();
    if let Ok(mut g) = shared.lock() {
        g.camera_telemetry.active = false;
    }
}

/// Synchronizes live System-2 telemetry into `System1Runtime` and forwards any System-1
/// Non-Maskable Interrupts (`NmiSignal`) back into System 2 (`M33`/`M40`).
fn sync_daemon_system1_and_nmis(
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
) -> Option<neuroaxis_core::AffectSnapshot> {
    let snap = handle.engine_snapshot().ok()?;
    let mean_step_ms = handle
        .stats()
        .map(|s| s.mean_step_ms as f32)
        .unwrap_or(0.0);
    let rss_mib = read_process_rss_mib() as f32;
    let pending_jobs = shared
        .lock()
        .map(|g| g.queue.pending.len())
        .unwrap_or(0);
    // Conservative local host budgets matching Strix Halo / typical workstation guardrails (`M68`).
    let res_pressure = neuroaxis_core::compute_resource_pressure(
        mean_step_ms,
        snap.vram_mib as f32,
        16_384.0,
        rss_mib,
        14_336.0,
        pending_jobs,
    );
    let _ = handle.set_resource_pressure(res_pressure);
    let aff = snap.affect;
    let mut obs = S1Observation {
        affect_pain: aff.pain,
        affect_overload_pain: aff.overload_pain,
        prediction_surprise: 0.0,
        timestamp_ms: unix_secs_now().saturating_mul(1000),
        ..S1Observation::default()
    };
    obs.sensor_channels[0] = aff.arousal_load.clamp(0.0, 1.0);
    obs.sensor_channels[1] = aff.joy.clamp(0.0, 1.0);
    obs.sensor_channels[2] = aff.boredom.clamp(0.0, 1.0);
    obs.sensor_channels[3] = aff.fatigue.clamp(0.0, 1.0);

    let mut nmis = Vec::new();
    if let Ok(mut g) = shared.lock() {
        g.audio_spatial.detail_entries = snap.acoustic_detail_entries;
        if let Some(ref s1) = g.s1_handle {
            s1.update_observation(obs);
            while let Some(nmi) = s1.try_recv_nmi() {
                nmis.push(nmi);
            }
        }
        if let Some(ref jepa1) = g.jepa1_handle {
            if !jepa1.is_dormant() {
                jepa1.push_observation(Jepa1Observation::from_s1(obs));
                nmis.extend(jepa1.drain_nmis());
            }
            g.jepa1_snapshot = jepa1.telemetry();
        }
    }
    for nmi in nmis {
        let reason_label = format!("resolve S1 NMI: {:?}", nmi.reason);
        let _ = handle.handle_s1_nmi(nmi);
        if let Ok(mut g) = shared.lock() {
            let non_gap_active = g
                .goal_stack
                .active_goals()
                .iter()
                .filter(|goal| !matches!(goal.kind, crate::reasoning::GoalKind::EpistemicGap { .. }))
                .count();
            if non_gap_active < 8
                && !g
                    .goal_stack
                    .active_goals()
                    .iter()
                    .any(|goal| goal.description == reason_label)
            {
                g.goal_stack.push_goal(reason_label, None);
            }
        }
    }
    Some(aff)
}

/// Persistent always-on cognitive service managing study queues, sleep consolidation,
/// per-domain safety verification, incremental checkpoints, and local IPC.
pub struct NeuroaxisDaemon {
    handle: RuntimeHandle,
    runtime: Option<CognitiveRuntime>,
    ipc_server: Option<IpcServer>,
    scheduler_handle: Option<JoinHandle<()>>,
    inner_voice_handle: Option<JoinHandle<()>>,
    mic_handle: Option<JoinHandle<()>>,
    cam_handle: Option<JoinHandle<()>>,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown_flag: Arc<AtomicBool>,
    subscriber_count: Arc<AtomicUsize>,
    wal_config: WalConfig,
    session_dir: PathBuf,
}

impl NeuroaxisDaemon {
    /// Boots the background `CognitiveRuntime`, local Unix domain socket [`IpcServer`],
    /// and resumable study/sleep/checkpoint scheduler loop.
    pub fn start(
        mut engine: CognitiveEngine,
        cfg: DaemonConfig,
        initial_jobs: Vec<StudyJobSpec>,
    ) -> Result<Self, WorkspaceError> {
        fs::create_dir_all(&cfg.session_dir).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed creating daemon session dir '{}': {e}",
                cfg.session_dir.display()
            ))
        })?;
        if let Some(sock_parent) = cfg.socket_path.parent() {
            if !sock_parent.as_os_str().is_empty() {
                fs::create_dir_all(sock_parent).map_err(|e| {
                    WorkspaceError::Store(format!(
                        "failed creating socket parent '{}': {e}",
                        sock_parent.display()
                    ))
                })?;
            }
        }

        let cursors = IngestionCursorStore::load_json(&cursors_path(&cfg.session_dir))?;
        let mut queue = StudyQueueState::load_json(&queue_path(&cfg.session_dir))?;
        for job in initial_jobs {
            queue.enqueue_unique(job);
        }
        queue.save_json(&queue_path(&cfg.session_dir))?;
        cursors.save_json(&cursors_path(&cfg.session_dir))?;

        let phys_ckpt_opt = cfg
            .checkpoint_dir
            .as_deref()
            .map(|dir| dir.join(crate::dorsal_3d::DORSAL_3D_CKPT_NAME))
            .filter(|p| p.is_file())
            .or_else(|| {
                let staged_m139 = Path::new("data/checkpoints_m139_dorsal3d")
                    .join(crate::dorsal_3d::DORSAL_3D_CKPT_NAME);
                staged_m139.is_file().then_some(staged_m139)
            })
            .or_else(|| {
                let staged = Path::new(crate::dorsal_3d::DORSAL_3D_STAGING_DIR)
                    .join(crate::dorsal_3d::DORSAL_3D_CKPT_NAME);
                staged.is_file().then_some(staged)
            });
        let cam_dorsal_ckpt = phys_ckpt_opt.clone();
        if let Some(phys_ckpt) = phys_ckpt_opt {
            let _ = engine.load_slot_physics_checkpoint(&phys_ckpt);
        }

        let engine_device = engine.device().clone();
        engine.memory_mut().set_cold_archive_path(Some(
            neuroaxis_memory::ColdEpisodeArchive::archive_path(&cfg.session_dir),
        ));
        engine.set_host_fast_path(cfg.use_host_fast_path);
        engine.set_execution_mode(cfg.execution_mode);
        engine.set_affect_meta_params_enabled(cfg.enable_affect_meta_params);
        let shared_visual_bank = Arc::new(Mutex::new(
            crate::imagination_renderer::VisualDetailBank::default(),
        ));
        let runtime_cfg = RuntimeConfig {
            tick_hz: cfg.tick_hz,
            start_paused: false,
            max_batch_frames: 8,
        };
        let mut reg = DecoderRegistry::new(None);
        reg.register(Box::new(AgentBridgeCommandDecoder::new(
            cfg.enable_agent_commands,
        )));
        let _concept_dim_pre = engine.workspace_config().dim.max(1);
        let latest_vocoder_slot: Arc<Mutex<Option<neuroaxis_core::TalkerOutput>>> =
            Arc::new(Mutex::new(None));
        let latest_verified_slot: Arc<Mutex<Option<crate::thought_realizer::VerifiedReplyMeta>>> =
            Arc::new(Mutex::new(None));
        let style_reload_generation = Arc::new(AtomicU64::new(0));
        let mut shared_visual_imagination: Option<
            Arc<Mutex<crate::imagination_renderer::ImaginationRoutedDecoder>>,
        > = None;
        let mut shared_sound_imagination: Option<
            Arc<Mutex<crate::sound_imagination::SoundImaginationRoutedDecoder>>,
        > = None;
        if cfg.enable_imagination {
            if let Some(dir) = cfg.checkpoint_dir.as_deref() {
                let arm_b_path = dir.join("imagination_arm_b_512d.bpk");
                let arm_c_path = dir.join("imagination_arm_c_ref_512d.bpk");
                if arm_b_path.is_file() {
                    let infer_dev = engine_device.clone().without_autodiff();
                    let dim_imag = engine.workspace_config().dim.max(1);
                    let arm = crate::imagination_renderer::ImaginationCondArm::Plane1PlusSpatialTap;
                    if let Ok(base_ren) = crate::imagination_renderer::ImaginationRenderer::new(
                        dim_imag,
                        arm,
                        &infer_dev,
                    )
                    .load_checkpoint(&arm_b_path)
                    {
                        let mut dec = crate::imagination_renderer::ImaginationRoutedDecoder::new(
                            "imagination_renderer_m66_m92",
                            base_ren,
                            infer_dev.clone(),
                        )
                        .with_shared_detail_bank(Arc::clone(&shared_visual_bank));
                        if arm_c_path.is_file() {
                            if let Ok(ref_ren) =
                                crate::imagination_renderer::RefGuidedImaginationRenderer::new(
                                    dim_imag,
                                    &infer_dev,
                                )
                                .load_checkpoint(&arm_c_path)
                            {
                                dec = dec.with_ref_guidance(
                                    ref_ren,
                                    crate::imagination_renderer::VisualDetailBank::default(),
                                );
                                let lora_path = dir.join(format!(
                                    "{}_{}d.bpk",
                                    crate::imagination_renderer::MOTION_LORA_CKPT_BASENAME,
                                    dim_imag
                                ));
                                if lora_path.is_file() {
                                    if let Ok(lora) =
                                        crate::imagination_renderer::MotionRegimeLoraBank::new(
                                            dim_imag,
                                            &infer_dev,
                                        )
                                        .load_checkpoint(&lora_path)
                                    {
                                        dec = dec.with_motion_lora(lora);
                                    }
                                }
                            }
                        }
                        let dual_enc_path = dir.join(format!(
                            "{}_{dim_imag}d.bpk",
                            crate::vision_dual_tower::VISION_DUAL_TOWER_CKPT_BASENAME
                        ));
                        let vis_enc_path = dir.join(format!("vision_encoder_{dim_imag}d.bpk"));
                        if dual_enc_path.is_file() {
                            use burn::module::Module;
                            if let Ok(dual_enc) =
                                crate::vision_dual_tower::VisionDualTowerEncoder::new(
                                    dim_imag,
                                    &infer_dev,
                                )
                                .load_checkpoint(&dual_enc_path)
                            {
                                dec = dec.with_dual_tower_self_monitor(
                                    dual_enc.valid().to_device(&infer_dev),
                                    crate::multimodal_monitor::MultimodalSelfMonitor::default(),
                                );
                            }
                        } else if vis_enc_path.is_file() {
                            if let Ok(vis_enc) =
                                crate::neural_encoders::NeuralVisionEncoder::new(
                                    dim_imag,
                                    &infer_dev,
                                )
                                .load_checkpoint(&vis_enc_path)
                            {
                                dec = dec.with_self_monitor(
                                    vis_enc,
                                    crate::multimodal_monitor::MultimodalSelfMonitor::default(),
                                );
                            }
                        }
                        shared_visual_imagination = Some(Arc::new(Mutex::new(dec)));
                    }
                }
                let dim_imag = engine.workspace_config().dim.max(1);
                let sound_imag_path = dir.join(format!("sound_imagination_{dim_imag}d.bpk"));
                let sound_meta =
                    crate::sound_imagination::SoundImaginationMeta::load_for_ckpt(&sound_imag_path);
                let is_gl16 = sound_meta
                    .as_ref()
                    .is_some_and(crate::sound_imagination::SoundImaginationMeta::is_sound_gl16);
                let vocos_path = dir.join("voice_vocos_16k.bpk");
                if sound_imag_path.is_file() && (is_gl16 || vocos_path.is_file()) {
                    let infer_dev = engine_device.clone().without_autodiff();
                    let s_cfg = crate::sound_imagination::SoundImaginationConfig::default();
                    let vocos_opt = if is_gl16 {
                        None
                    } else {
                        let v_cfg = crate::neural_voice::VoiceVocosConfig::default();
                        crate::neural_voice::VoiceVocosModel::new(&v_cfg, &infer_dev)
                            .load_checkpoint(&vocos_path)
                            .ok()
                    };
                    if is_gl16 || vocos_opt.is_some() {
                        if let Ok(s_ren) =
                            crate::sound_imagination::SoundImaginationRenderer::new(
                                &s_cfg, &infer_dev,
                            )
                            .load_checkpoint(&sound_imag_path)
                        {
                            let mut dec =
                                crate::sound_imagination::SoundImaginationRoutedDecoder::new(
                                    "sound_imagination_m93",
                                    s_ren,
                                    vocos_opt,
                                    infer_dev.clone(),
                                )
                                .with_meta(sound_meta);
                            if let Ok((aud_enc, _aud_ckpt)) =
                                crate::multimodal_monitor::AudioMonitorEncoder::load_preferred(
                                    dir,
                                    dim_imag,
                                    &infer_dev,
                                )
                            {
                                dec = dec.with_self_monitor(
                                    aud_enc,
                                    crate::multimodal_monitor::MultimodalSelfMonitor::default(),
                                );
                            }
                            shared_sound_imagination = Some(Arc::new(Mutex::new(dec)));
                        }
                    }
                }
            }
        }
        struct SharedRoutedDecoder<D: crate::output_pipeline::RoutedDecoder> {
            id: neuroaxis_core::DecoderId,
            channel: neuroaxis_core::DecoderChannelKind,
            inner: Arc<Mutex<D>>,
        }
        impl<D: crate::output_pipeline::RoutedDecoder> SharedRoutedDecoder<D> {
            fn wrap(
                id: neuroaxis_core::DecoderId,
                channel: neuroaxis_core::DecoderChannelKind,
                inner: Arc<Mutex<D>>,
            ) -> Self {
                Self { id, channel, inner }
            }
        }
        impl<D: crate::output_pipeline::RoutedDecoder> crate::output_pipeline::RoutedDecoder
            for SharedRoutedDecoder<D>
        {
            fn decoder_id(&self) -> &neuroaxis_core::DecoderId {
                &self.id
            }
            fn channel_kind(&self) -> neuroaxis_core::DecoderChannelKind {
                self.channel.clone()
            }
            fn on_routed(
                &mut self,
                packet: &neuroaxis_core::RoutedOutputPacket,
                engine: &CognitiveEngine,
            ) {
                if let Ok(mut g) = self.inner.lock() {
                    g.on_routed(packet, engine);
                }
            }
            fn on_dormant(&mut self, epoch: u64) {
                if let Ok(mut g) = self.inner.lock() {
                    g.on_dormant(epoch);
                }
            }
            fn render_mental_sketch(
                &mut self,
                modality: crate::multimodal_monitor::SketchModality,
                slots_flat: &[f32],
                target_z: &[f32],
                seed: u64,
            ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>>
            {
                self.inner
                    .lock()
                    .ok()
                    .and_then(|mut g| g.render_mental_sketch(modality, slots_flat, target_z, seed))
            }
        }
        let build_shared_sketch_renderer =
            |vis: &Option<Arc<Mutex<crate::imagination_renderer::ImaginationRoutedDecoder>>>,
             snd: &Option<Arc<Mutex<crate::sound_imagination::SoundImaginationRoutedDecoder>>>|
             -> Option<crate::discourse_director::ThinkMoreSketchRenderer> {
                if vis.is_none() && snd.is_none() {
                    return None;
                }
                let vis_arc = vis.clone();
                let snd_arc = snd.clone();
                Some(Box::new(move |modality, slots_flat, target_z, seed| {
                    let empty = crate::multimodal_monitor::MultimodalMonitorDecision {
                        winner: None,
                        scores: Vec::new(),
                        candidates_evaluated: 0,
                        rejected: true,
                        elapsed_ms: 0.0,
                    };
                    match modality {
                        crate::multimodal_monitor::SketchModality::Visual => vis_arc
                            .as_ref()
                            .and_then(|a| a.lock().ok())
                            .and_then(|mut g| {
                                use crate::output_pipeline::RoutedDecoder;
                                g.render_mental_sketch(modality, slots_flat, target_z, seed)
                            })
                            .unwrap_or(empty),
                        crate::multimodal_monitor::SketchModality::Audio => snd_arc
                            .as_ref()
                            .and_then(|a| a.lock().ok())
                            .and_then(|mut g| {
                                use crate::output_pipeline::RoutedDecoder;
                                g.render_mental_sketch(modality, slots_flat, target_z, seed)
                            })
                            .unwrap_or(empty),
                    }
                }))
            };
        // Wire M124-6 read-only mental sketching directly onto CognitiveEngine so `step_internal`
        // & `build_thought_ir_trajectory` work even when `TextVocoderPipeline` is off or deleted.
        if let Some(renderer) =
            build_shared_sketch_renderer(&shared_visual_imagination, &shared_sound_imagination)
        {
            engine.set_think_more_sketch_renderer(Some(renderer));
        }
        let mut realizer_loaded = false;
        let mut shared_code_realizer: Option<Arc<Mutex<crate::dedicated_realizer::DedicatedNeuralRealizer>>> =
            None;
        let resolved_realizer = if let Some(ckpt) = cfg.realizer_ckpt_path.clone() {
            let bpe = cfg.realizer_bpe_path.clone().unwrap_or_else(|| {
                let side = ckpt.with_file_name("thought_realizer_bpe.json");
                if side.is_file() {
                    side
                } else {
                    PathBuf::from("data/checkpoints_m126_realizer/thought_realizer_bpe.json")
                }
            });
            Some((ckpt, bpe, cfg.realizer_lora_dir.clone()))
        } else if cfg.enable_realizer {
            let data_root = cfg
                .checkpoint_dir
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("data"));
            crate::dedicated_realizer::default_realizer_paths(&data_root)
        } else {
            None
        };
        if let Some((realizer_ckpt, bpe_path, lora_dir)) = resolved_realizer {
            let lex_path = cfg
                .checkpoint_dir
                .as_deref()
                .map(|d| d.join("surface_lexicon.tsv"))
                .filter(|p| p.is_file())
                .or_else(|| {
                    let p = PathBuf::from("data/checkpoints/surface_lexicon.tsv");
                    p.is_file().then_some(p)
                });
            let dcfg = crate::dedicated_realizer::DedicatedRealizerConfig {
                ckpt_path: realizer_ckpt.clone(),
                bpe_path,
                lora_dir,
                surface_lexicon_path: lex_path,
                device_mode: crate::dedicated_realizer::DedicatedRealizerDeviceMode::CpuQ8,
                max_new_tokens: 160,
                ..Default::default()
            };
            match crate::dedicated_realizer::DedicatedNeuralRealizer::load(&dcfg) {
                Ok(realizer) => {
                    let mib = realizer.model_size_mib();
                    let arc = Arc::new(Mutex::new(realizer));
                    shared_code_realizer = Some(Arc::clone(&arc));
                    if cfg.broca_realizer_endpoint.is_none() {
                        let mut dec = crate::thought_realizer::ThoughtIrRoutedDecoder::new(
                            "thought_ir_dedicated_realizer_m134",
                            Box::new(crate::dedicated_realizer::SharedDedicatedRealizer(arc)),
                        )
                        .with_vocoder_slot(Arc::clone(&latest_vocoder_slot));
                        if let Some(renderer) = build_shared_sketch_renderer(
                            &shared_visual_imagination,
                            &shared_sound_imagination,
                        ) {
                            dec = dec.with_sketch_renderer(renderer);
                        }
                        reg.register(Box::new(dec));
                    }
                    realizer_loaded = true;
                    eprintln!(
                        "[daemon] M134 DedicatedNeuralRealizer (CpuQ8, {mib:.1} MiB, 0 VRAM) active from {}",
                        realizer_ckpt.display()
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[daemon] WARNING: failed to load DedicatedNeuralRealizer {}: {e}",
                        realizer_ckpt.display()
                    );
                }
            }
        }
        if let Some(broca_ep) = cfg.broca_realizer_endpoint.clone() {
            let realizer = crate::thought_realizer::LocalBrocaRealizer::new(
                crate::thought_realizer::LocalBrocaConfig::for_endpoint(broca_ep.clone()),
            );
            let mut dec = crate::thought_realizer::ThoughtIrRoutedDecoder::new(
                "thought_ir_local_broca",
                Box::new(realizer),
            )
            .with_vocoder_slot(Arc::clone(&latest_vocoder_slot));
            if let Some(renderer) =
                build_shared_sketch_renderer(&shared_visual_imagination, &shared_sound_imagination)
            {
                dec = dec.with_sketch_renderer(renderer);
            }
            reg.register(Box::new(dec));
            realizer_loaded = true;
            eprintln!(
                "[daemon] Option 2 LocalBrocaRealizer active on {}",
                broca_ep.describe()
            );
        }
        // Register AudioSpeechDecoder AFTER TextVocoderPipeline so voice speaks the M99 Broca reply (`M100`).
        let mut voice_backend = "off".to_string();
        if cfg.enable_voice_output {
            let voice_cfg = VoiceProsodyConfig {
                enable_pw_play: cfg.enable_voice_playback,
                output_wav_dir: cfg
                    .enable_voice_playback
                    .then(|| cfg.session_dir.join("voice")),
                ..VoiceProsodyConfig::default()
            };
            let mut voice_dec = AudioSpeechDecoder::new(voice_cfg)
                .with_vocoder_slot(Arc::clone(&latest_vocoder_slot));
            if let Some(dir) = cfg.checkpoint_dir.as_deref() {
                voice_dec = voice_dec.with_neural_checkpoints(dir, engine_device.clone());
            }
            voice_backend = voice_dec.voice_backend_label().to_string();
            reg.register(Box::new(voice_dec));
        }
        if let Some(vis_arc) = shared_visual_imagination {
            reg.register(Box::new(SharedRoutedDecoder::wrap(
                neuroaxis_core::DecoderId::new("imagination_renderer_m66_m92"),
                neuroaxis_core::DecoderChannelKind::VisualImagination,
                vis_arc,
            )));
        }
        if let Some(snd_arc) = shared_sound_imagination {
            reg.register(Box::new(SharedRoutedDecoder::wrap(
                neuroaxis_core::DecoderId::new("sound_imagination_m93"),
                neuroaxis_core::DecoderChannelKind::SoundImagination,
                snd_arc,
            )));
        }
        let ep = engine.epoch();
        engine
            .self_model_mut()
            .set_capability("vision_cam", cfg.enable_camera, ep, "daemon camera stream");
        engine
            .self_model_mut()
            .set_capability("mic_audio", cfg.enable_mic, ep, "daemon microphone stream");
        engine
            .self_model_mut()
            .set_capability("tactile", true, ep, "tactile perceptual pipeline");
        engine.self_model_mut().set_capability(
            "thought_realizer",
            realizer_loaded,
            ep,
            "DedicatedNeuralRealizer (136.5M CpuQ8)",
        );
        let gap_ids: Vec<ConceptId> = queue.epistemic_gaps.iter().map(|(c, _)| *c).collect();
        let closed_on_start = engine.prime_epistemic_gaps(&gap_ids);
        let runtime = CognitiveRuntime::spawn(engine, runtime_cfg, vec![Box::new(reg)])?;
        let handle = runtime.handle();
        let concept_dim = handle.engine_snapshot()?.concept_dim.max(1);
        if cfg.enable_agent_commands {
            let _ = handle.set_agent_commands_enabled(true);
        }
        if let Some(realizer_arc) = shared_code_realizer {
            let pipe = CodeRealizerPipeline::new(realizer_arc);
            if let Err(e) = handle.attach_code_realizer(pipe) {
                eprintln!("[daemon] failed attaching CodeRealizerPipeline to runtime: {e}");
            }
        }
        let neural_encoders = match cfg.checkpoint_dir.as_deref() {
            Some(dir) => NeuralPerceptualEncoders::load_from_checkpoint_dir(
                dir,
                concept_dim,
                &engine_device,
            ),
            None => NeuralPerceptualEncoders::empty(concept_dim, engine_device),
        };

        let wal_config = cfg.wal_config;
        let session_dir = cfg.session_dir.clone();
        let socket_path = cfg.socket_path.clone();

        let s1_handle = if cfg.enable_system1 {
            spawn_daemon_system1(&cfg.session_dir)
                .map_err(|e| eprintln!("[daemon] System 1 disabled: {e}"))
                .ok()
        } else {
            None
        };
        // M54: JEPA-1 starts dormant (0% CPU / 0 ticks) until an embodied stream activates it,
        // unless `activate_jepa1_immediately` is requested (e.g. extended live soak certification).
        let jepa1_handle = if cfg.enable_jepa1 {
            Jepa1Runtime::spawn(
                Arc::new(load_session_jepa1_bank(&cfg.session_dir)),
                cfg.activate_jepa1_immediately,
            )
            .ok()
        } else {
            None
        };
        let mut goal_stack = S2GoalStack::new();
        goal_stack.push_goal("continuous autonomous learning & reasoning", None);
        for (target, surface) in &queue.epistemic_gaps {
            if !closed_on_start.contains(target) {
                goal_stack.note_epistemic_gap(*target, surface);
            }
        }

        let shared = Arc::new(Mutex::new(DaemonSharedState {
            cfg: cfg.clone(),
            queue,
            cursors,
            active_job: None,
            s1_handle,
            s1_snapshot: S1TelemetrySnapshot::default(),
            jepa1_handle,
            jepa1_snapshot: Jepa1TelemetrySnapshot::default(),
            audio_spatial: AudioSpatialTelemetry::default(),
            goal_stack,
            realizer_loaded,
            camera_telemetry: CameraTelemetrySnapshot {
                active: false,
                device: cfg.camera_device.clone(),
                ..CameraTelemetrySnapshot::default()
            },
            latest_camera_png_b64: None,
            latest_vocoder_slot,
            latest_verified_slot,
            voice_backend,
            style_reload_generation,
            discourse_ruminations_total: 0,
            last_rumination_at: None,
            mental_rehearsals_total: 0,
            last_rehearsal_at: None,
            mental_sketches_accepted_total: 0,
        }));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let subscriber_count = Arc::new(AtomicUsize::new(0));

        let mic_handle = if cfg.enable_mic {
            let mic_rt = handle.clone();
            let mic_enc = neural_encoders.clone();
            let mic_ckpt = cfg.checkpoint_dir.clone();
            let mic_shared = Arc::clone(&shared);
            let mic_stop = Arc::clone(&shutdown_flag);
            std::thread::Builder::new()
                .name("neuroaxis-daemon-mic".to_string())
                .spawn(move || {
                    run_daemon_mic_loop(
                        mic_rt,
                        concept_dim,
                        mic_enc,
                        mic_ckpt,
                        mic_shared,
                        mic_stop,
                    )
                })
                .ok()
        } else {
            None
        };

        let cam_handle = if cfg.enable_camera {
            let cam_rt = handle.clone();
            let cam_enc = neural_encoders.clone();
            let cam_dorsal = cam_dorsal_ckpt.clone();
            let cam_shared = Arc::clone(&shared);
            let cam_bank = Arc::clone(&shared_visual_bank);
            let cam_stop = Arc::clone(&shutdown_flag);
            let cam_dev = cfg.camera_device.clone();
            let cam_fps = cfg.camera_fps;
            std::thread::Builder::new()
                .name("neuroaxis-daemon-cam".to_string())
                .spawn(move || {
                    run_daemon_camera_loop(
                        cam_rt,
                        concept_dim,
                        cam_enc,
                        cam_dorsal,
                        cam_dev,
                        cam_fps,
                        cam_bank,
                        cam_shared,
                        cam_stop,
                    )
                })
                .ok()
        } else {
            None
        };

        let ipc_server = IpcServer::start(
            socket_path,
            handle.clone(),
            Arc::clone(&shared),
            Arc::clone(&shutdown_flag),
            Arc::clone(&subscriber_count),
        )?;

        let inner_voice_handle = if cfg.enable_inner_voice {
            Some(spawn_async_inner_voice_worker(
                handle.clone(),
                concept_dim,
                cfg.checkpoint_dir.clone(),
                cfg.inner_voice_config.clone(),
                Arc::clone(&shutdown_flag),
            )?)
        } else {
            None
        };

        append_metric_sample(&handle, &shared, &subscriber_count);

        let sched_handle = handle.clone();
        let sched_shared = Arc::clone(&shared);
        let sched_shutdown = Arc::clone(&shutdown_flag);
        let sched_subs = Arc::clone(&subscriber_count);

        let scheduler_handle = std::thread::Builder::new()
            .name("neuroaxis-daemon-scheduler".to_string())
            .spawn(move || {
                run_scheduler_loop(
                    cfg,
                    concept_dim,
                    neural_encoders,
                    sched_handle,
                    sched_shared,
                    sched_shutdown,
                    sched_subs,
                );
            })
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!(
                    "failed spawning daemon scheduler thread: {e}"
                ))
            })?;

        Ok(Self {
            handle,
            runtime: Some(runtime),
            ipc_server: Some(ipc_server),
            scheduler_handle: Some(scheduler_handle),
            inner_voice_handle,
            mic_handle,
            cam_handle,
            shared,
            shutdown_flag,
            subscriber_count,
            wal_config,
            session_dir,
        })
    }

    pub fn runtime_handle(&self) -> &RuntimeHandle {
        &self.handle
    }

    pub fn socket_path(&self) -> PathBuf {
        self.shared
            .lock()
            .map(|g| g.cfg.socket_path.clone())
            .unwrap_or_else(|_| self.session_dir.join("neuroaxis.sock"))
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    pub fn status(&self) -> Result<DaemonStatus, WorkspaceError> {
        build_daemon_status(&self.handle, &self.shared, &self.subscriber_count)
    }

    pub fn request_shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
    }

    /// Blocks until the scheduler stops on its own (`max_epochs`, `exit_when_queue_empty`, or
    /// IPC `Shutdown`), then flushes checkpoints, stops IPC, and returns [`DaemonStopSummary`].
    pub fn wait_until_stopped(mut self) -> Result<DaemonStopSummary, WorkspaceError> {
        if let Some(jh) = self.scheduler_handle.take() {
            let _ = jh.join();
        }
        self.finalize_and_cleanup()
    }

    /// Signals graceful shutdown immediately, joins all daemon threads, persists final WAL/base
    /// state + `cursors.json` + `study_queue.json`, unlinks the socket, and stops the runtime.
    pub fn shutdown(mut self) -> Result<DaemonStopSummary, WorkspaceError> {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        if let Some(jh) = self.scheduler_handle.take() {
            let _ = jh.join();
        }
        self.finalize_and_cleanup()
    }

    fn finalize_and_cleanup(&mut self) -> Result<DaemonStopSummary, WorkspaceError> {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        persist_queue_and_cursors(&self.shared);

        let cursors_clone = self
            .shared
            .lock()
            .map(|g| g.cursors.clone())
            .unwrap_or_default();
        let wrote_final_checkpoint = if self.handle.is_running() {
            self.handle
                .save_incremental_checkpoint_with_cursors(
                    self.session_dir.clone(),
                    cursors_clone,
                    self.wal_config,
                )
                .is_ok()
        } else {
            false
        };

        append_metric_sample(&self.handle, &self.shared, &self.subscriber_count);
        let snap = self.handle.engine_snapshot().ok();
        let (items_studied_total, modality_counts, modality_dropout_applied, pending_jobs, completed_jobs) =
            self.shared
                .lock()
                .map(|g| {
                    (
                        g.queue.items_studied_total,
                        g.queue.modality_counts.clone(),
                        g.queue.modality_dropout_applied,
                        g.queue.pending.len(),
                        g.queue.completed_ids.len(),
                    )
                })
                .unwrap_or_default();

        if let Some(ipc) = self.ipc_server.take() {
            ipc.stop();
        }
        if let Ok(mut guard) = self.shared.lock() {
            if let Some(mut s1) = guard.s1_handle.take() {
                guard.s1_snapshot = s1.telemetry();
                s1.stop();
            }
            if let Some(jepa1) = guard.jepa1_handle.take() {
                guard.jepa1_snapshot = jepa1.telemetry();
                jepa1.shutdown();
            }
        }
        if let Some(mic_jh) = self.mic_handle.take() {
            let _ = mic_jh.join();
        }
        if let Some(cam_jh) = self.cam_handle.take() {
            let _ = cam_jh.join();
        }
        let returned_engine = self.runtime.take().and_then(|rt| rt.shutdown());
        if let Some(iv_jh) = self.inner_voice_handle.take() {
            let _ = iv_jh.join();
        }

        let (final_epoch, sleep_cycles, retention_rollbacks, worst_domain_retention, worst_domain) =
            if let Some(eng) = returned_engine {
                let (wdr, wd) = match eng.last_retention_report() {
                    Some(rep) => (
                        rep.worst_domain.as_ref().map(|_| rep.worst_domain_retention),
                        rep.worst_domain.clone(),
                    ),
                    None => (None, None),
                };
                (
                    eng.epoch(),
                    eng.sleep_cycles(),
                    eng.retention_rollbacks(),
                    wdr,
                    wd,
                )
            } else if let Some(s) = snap {
                (
                    s.epoch,
                    s.sleep_cycles,
                    s.retention_rollbacks,
                    s.worst_domain_retention,
                    s.worst_domain,
                )
            } else {
                (0, 0, 0, None, None)
            };

        Ok(DaemonStopSummary {
            final_epoch,
            sleep_cycles,
            items_studied_total,
            modality_counts,
            modality_dropout_applied,
            pending_jobs,
            completed_jobs,
            retention_rollbacks,
            worst_domain_retention,
            worst_domain,
            wrote_final_checkpoint,
        })
    }
}

impl Drop for NeuroaxisDaemon {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        if let Some(jh) = self.scheduler_handle.take() {
            let _ = jh.join();
        }
        if let Some(ipc) = self.ipc_server.take() {
            ipc.stop();
        }
        if let Some(rt) = self.runtime.take() {
            let _ = rt.shutdown();
        }
    }
}

fn should_stop(
    handle: &RuntimeHandle,
    shutdown_flag: &AtomicBool,
    max_epochs: Option<u64>,
) -> bool {
    if shutdown_flag.load(Ordering::Relaxed) || !handle.is_running() {
        return true;
    }
    if let Some(cap) = max_epochs {
        if let Ok(st) = handle.stats() {
            if st.epoch >= cap {
                shutdown_flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
    }
    false
}

fn sleep_checkpoint_and_verify(
    cfg: &DaemonConfig,
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
    subs: &Arc<AtomicUsize>,
    sleeps_since_ckpt: &mut u64,
    items_since_sleep: &mut u64,
) {
    // M54: Enforce strict 0.0 sleep actuator torque cutoff on JEPA-1 while JEPA-2 sleeps.
    if let Ok(g) = shared.lock() {
        if let Some(ref jepa1) = g.jepa1_handle {
            jepa1.set_sleeping(true);
        }
    }
    let sleep_res = handle.trigger_sleep(cfg.sleep_ticks.max(1));
    if let Ok(g) = shared.lock() {
        if let Some(ref jepa1) = g.jepa1_handle {
            jepa1.set_sleeping(false);
        }
    }
    if let Ok(_thought) = sleep_res {
        *items_since_sleep = 0;
        *sleeps_since_ckpt = sleeps_since_ckpt.saturating_add(1);
        maybe_consolidate_style_adapters_in_sleep(cfg, handle, shared);
        if *sleeps_since_ckpt >= cfg.checkpoint_every_sleeps.max(1) {
            let cursors_snap = shared
                .lock()
                .map(|g| g.cursors.clone())
                .unwrap_or_default();
            let _ = handle.save_incremental_checkpoint_with_cursors(
                cfg.session_dir.clone(),
                cursors_snap,
                cfg.wal_config,
            );
            persist_queue_and_cursors(shared);
            *sleeps_since_ckpt = 0;
        }
        // Offline S2->S1 skill graduation during sleep (`M33`/`M40`).
        if let Ok(Some(compiled_skill)) =
            handle.compile_s1_skill_if_ready(SkillId::new("autonomic_guard"), 16, 0.90)
        {
            let graduated = shared.lock().ok().and_then(|g| {
                g.s1_handle.as_ref().and_then(|s1| {
                    s1.install_compiled_skill(compiled_skill, true);
                    s1.bank_snapshot()
                })
            });
            // Written after the shared lock is released so its `sync_data` never blocks IPC readers.
            if let Some(bank) = graduated {
                if let Err(e) = bank.save_json(&cfg.session_dir.join(S1_SKILLS_FILE)) {
                    eprintln!("[daemon] failed saving graduated System 1 skills: {e}");
                }
            }
        }
        append_metric_sample(handle, shared, subs);
    }
}

fn should_drop_paired_text(job_id: &str, record_idx: u64, dropout_prob: f32) -> bool {
    let p = dropout_prob.clamp(0.0, 1.0);
    if p <= 0.0 {
        return false;
    }
    if p >= 1.0 {
        return true;
    }
    let mut key = Vec::with_capacity(job_id.len() + 32);
    key.extend_from_slice(b"noema:modality_dropout:v1:");
    key.extend_from_slice(job_id.as_bytes());
    key.push(b':');
    key.extend_from_slice(&record_idx.to_le_bytes());
    let h = stable_hash(&key);
    let unit = ((h & 0x00FF_FFFF) as f32) / (0x0100_0000 as f32);
    unit < p
}

#[derive(Default)]
struct CurriculumCaches {
    coco: HashMap<PathBuf, CocoCurriculumIndex>,
    permissive_vision: HashMap<PathBuf, PermissiveVisionIndex>,
    audio_folders: HashMap<PathBuf, AudioFolderCurriculumIndex>,
    tech_docs: HashMap<(PathBuf, String), Vec<CurriculumItem>>,
}

fn run_scheduler_loop(
    cfg: DaemonConfig,
    concept_dim: usize,
    neural_encoders: NeuralPerceptualEncoders,
    handle: RuntimeHandle,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown_flag: Arc<AtomicBool>,
    subs: Arc<AtomicUsize>,
) {
    let mut items_since_sleep = 0u64;
    let mut items_since_metrics = 0u64;
    let mut sleeps_since_ckpt = 0u64;
    let mut last_idle_ckpt_sleep = handle.stats().map(|s| s.sleep_cycles).unwrap_or(0);
    let mut last_idle_metric = Instant::now();
    let mut caches = CurriculumCaches::default();
    let mut job_lp: HashMap<String, f32> = HashMap::new();
    let mut job_pain: HashMap<String, f32> = HashMap::new();
    let mut last_affect = neuroaxis_core::AffectSnapshot::default();

    while !should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
        if let Some(aff) = sync_daemon_system1_and_nmis(&handle, &shared) {
            last_affect = aff;
        }
        let mut overload_pause = false;
        let maybe_job = shared.lock().ok().and_then(|mut g| {
            if g.queue.pending.len() <= 1 || !cfg.interleave_jobs {
                return g.queue.pending.front().cloned();
            }
            match select_affective_study_job_index(&g.queue.pending, &job_lp, &job_pain, &last_affect) {
                Some(idx) => {
                    if idx > 0 {
                        if let Some(chosen) = g.queue.pending.remove(idx) {
                            g.queue.pending.push_front(chosen);
                        }
                    }
                    g.queue.pending.front().cloned()
                }
                None => {
                    overload_pause = true;
                    None
                }
            }
        });
        if overload_pause {
            // Recovery sleep when AffectModule signals overload pain or high fatigue (`M32`/`M40`).
            sleep_checkpoint_and_verify(
                &cfg,
                &handle,
                &shared,
                &subs,
                &mut sleeps_since_ckpt,
                &mut items_since_sleep,
            );
            if let Some(aff) = sync_daemon_system1_and_nmis(&handle, &shared) {
                last_affect = aff;
            }
            continue;
        }

        let Some(job) = maybe_job else {
            if cfg.exit_when_queue_empty {
                if items_since_sleep > 0 {
                    sleep_checkpoint_and_verify(
                        &cfg,
                        &handle,
                        &shared,
                        &subs,
                        &mut sleeps_since_ckpt,
                        &mut items_since_sleep,
                    );
                }
                shutdown_flag.store(true, Ordering::SeqCst);
                break;
            }
            if let Ok(st) = handle.stats() {
                let ckpt_every = cfg.checkpoint_every_sleeps.max(1);
                if st.sleep_cycles >= last_idle_ckpt_sleep.saturating_add(ckpt_every) {
                    think_while_idle(&handle, &shared);
                    maybe_consolidate_style_adapters_in_sleep(&cfg, &handle, &shared);
                    let cursors_snap = shared
                        .lock()
                        .map(|g| g.cursors.clone())
                        .unwrap_or_default();
                    let _ = handle.save_incremental_checkpoint_with_cursors(
                        cfg.session_dir.clone(),
                        cursors_snap,
                        cfg.wal_config,
                    );
                    persist_queue_and_cursors(&shared);
                    append_metric_sample(&handle, &shared, &subs);
                    last_idle_ckpt_sleep = st.sleep_cycles;
                    last_idle_metric = Instant::now();
                }
            }
            if last_idle_metric.elapsed() >= Duration::from_secs(5) {
                append_metric_sample(&handle, &shared, &subs);
                last_idle_metric = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };

        if let Ok(mut guard) = shared.lock() {
            guard.active_job = Some(job.job_id.clone());
        }

        let mut cursor = shared
            .lock()
            .ok()
            .and_then(|g| g.cursors.get(&job.job_id).cloned())
            .unwrap_or_else(|| initial_cursor_for_job(&job));

        let block_limit = cfg.study_block_items.max(1);
        let mut job_done = cursor.completed;

        if !job_done {
            match &job.kind {
                StudyJobKind::TextFile { path, lang } => match File::open(path) {
                    Ok(file) => {
                        let mut reader = BufReader::new(file);
                        if cursor.byte_offset > 0
                            && reader.seek(SeekFrom::Start(cursor.byte_offset)).is_err()
                        {
                            eprintln!(
                                "[daemon] failed seeking '{}' to offset {}, completing job",
                                path.display(),
                                cursor.byte_offset
                            );
                            job_done = true;
                        } else {
                            let mut processed_in_block = 0usize;
                            let mut line_buf = String::new();
                            while processed_in_block < block_limit
                                && !should_stop(&handle, &shutdown_flag, cfg.max_epochs)
                            {
                                if let Some(cap) = job.max_items {
                                    if cursor.items_ingested >= cap as u64 {
                                        job_done = true;
                                        break;
                                    }
                                }
                                line_buf.clear();
                                match reader.read_line(&mut line_buf) {
                                    Ok(0) => {
                                        job_done = true;
                                        break;
                                    }
                                    Ok(bytes_read) => {
                                        cursor.byte_offset =
                                            cursor.byte_offset.saturating_add(bytes_read as u64);
                                        cursor.record_index =
                                            cursor.record_index.saturating_add(1);
                                        if let Some(text) = parse_text_record_line(&line_buf) {
                                            let res = handle.study_step_and_wait(
                                                SensoryInput::Utterance {
                                                    lang: lang.clone(),
                                                    text,
                                                },
                                            );
                                            if let Ok(thought) = res {
                                                let _ = handle.end_document_boundary();
                                                after_item_studied(
                                                    &thought,
                                                    "text",
                                                    false,
                                                    &mut cursor,
                                                    &cfg,
                                                    &handle,
                                                    &shared,
                                                    &subs,
                                                    &mut items_since_sleep,
                                                    &mut items_since_metrics,
                                                    &mut sleeps_since_ckpt,
                                                );
                                                processed_in_block += 1;
                                            } else {
                                                break;
                                            }
                                        } else if let Ok(mut guard) = shared.lock() {
                                            guard.cursors.update(cursor.clone());
                                        }
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "[daemon] error reading '{}': {e}",
                                            path.display()
                                        );
                                        job_done = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "[daemon] unable to open study text '{}': {e}",
                            path.display()
                        );
                        job_done = true;
                    }
                },
                StudyJobKind::TextCorpusInline { lines, lang } => {
                    let mut processed_in_block = 0usize;
                    while processed_in_block < block_limit
                        && !should_stop(&handle, &shutdown_flag, cfg.max_epochs)
                    {
                        if let Some(cap) = job.max_items {
                            if cursor.items_ingested >= cap as u64 {
                                job_done = true;
                                break;
                            }
                        }
                        let idx = cursor.record_index as usize;
                        let Some(raw) = lines.get(idx) else {
                            job_done = true;
                            break;
                        };
                        cursor.record_index = cursor.record_index.saturating_add(1);
                        if let Some(text) = parse_text_record_line(raw) {
                            if let Ok(thought) = handle.study_step_and_wait(SensoryInput::Utterance {
                                lang: lang.clone(),
                                text,
                            }) {
                                let _ = handle.end_document_boundary();
                                after_item_studied(
                                    &thought,
                                    "text",
                                    false,
                                    &mut cursor,
                                    &cfg,
                                    &handle,
                                    &shared,
                                    &subs,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                    &mut sleeps_since_ckpt,
                                );
                                processed_in_block += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                StudyJobKind::ImageFile {
                    path,
                    caption,
                    lang,
                } => {
                    match encode_image_frame(
                        path,
                        caption.as_deref(),
                        lang,
                        concept_dim,
                        &neural_encoders,
                    ) {
                        Ok(frame) => {
                            if let Ok(thought) =
                                handle.study_step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                let _ = handle.end_document_boundary();
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                after_item_studied(
                                    &thought,
                                    "vision",
                                    false,
                                    &mut cursor,
                                    &cfg,
                                    &handle,
                                    &shared,
                                    &subs,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                    &mut sleeps_since_ckpt,
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("[daemon] image study error '{}': {e}", path.display());
                        }
                    }
                    job_done = true;
                }
                StudyJobKind::AudioFile { path, label, lang } => {
                    match encode_audio_frame(
                        path,
                        label.as_deref(),
                        lang,
                        concept_dim,
                        &neural_encoders,
                    ) {
                        Ok(frame) => {
                            let detail_opt = read_wav_mono(path).ok().map(|(mono, sr)| {
                                let fine_log_mel = extract_fine_log_mel_24x16(&mono, sr);
                                let pcm_snippet =
                                    mono.iter().take(ACOUSTIC_DETAIL_MAX_PCM).copied().collect();
                                AcousticDetailEntry {
                                    semantic_key: frame.embedding.clone(),
                                    concept_id: None,
                                    sample_rate: sr,
                                    is_stereo: false,
                                    azimuth_est: 0.0,
                                    fine_log_mel,
                                    pcm_snippet,
                                    speaker_embedding: None,
                                    epoch: 0,
                                }
                            });
                            if let Ok(thought) =
                                handle.study_step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                if let Some(mut entry) = detail_opt {
                                    entry.epoch = thought.epoch;
                                    entry.concept_id =
                                        thought.telemetry.active_concepts.first().map(|(c, _, _)| *c);
                                    let _ = handle.record_acoustic_detail(entry);
                                }
                                let _ = handle.end_document_boundary();
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                after_item_studied(
                                    &thought,
                                    "audio",
                                    false,
                                    &mut cursor,
                                    &cfg,
                                    &handle,
                                    &shared,
                                    &subs,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                    &mut sleeps_since_ckpt,
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("[daemon] audio study error '{}': {e}", path.display());
                        }
                    }
                    job_done = true;
                }
                StudyJobKind::TelemetryCsv { path } => {
                    match crate::input_pipeline::InputPipeline::encode_frame(
                        &SensorTelemetryPipeline::sensor(),
                        SensorRawInput::CsvFile(path.clone()),
                        concept_dim,
                    ) {
                        Ok(frame) => {
                            if let Ok(thought) =
                                handle.study_step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                let _ = handle.end_document_boundary();
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                after_item_studied(
                                    &thought,
                                    "sensor",
                                    false,
                                    &mut cursor,
                                    &cfg,
                                    &handle,
                                    &shared,
                                    &subs,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                    &mut sleeps_since_ckpt,
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("[daemon] telemetry study error '{}': {e}", path.display());
                        }
                    }
                    job_done = true;
                }
                StudyJobKind::CurriculumStream { source } => {
                    let remaining_cap = job
                        .max_items
                        .map(|cap| (cap as u64).saturating_sub(cursor.items_ingested) as usize)
                        .unwrap_or(usize::MAX);
                    let fetch_count = block_limit.min(remaining_cap);
                    if fetch_count == 0 {
                        job_done = true;
                    } else if !should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
                        let start_rec = cursor.record_index;
                        let mut next_byte_offset = cursor.byte_offset;
                        let mut next_record_index = cursor.record_index;
                        let mut stream_exhausted = false;
                        let mut is_byte_stream = false;

                        let fetched_items: Vec<CurriculumItem> = match source {
                            CurriculumSourceKind::PermissiveTextJsonl { path, lang } => {
                                is_byte_stream = true;
                                match read_permissive_jsonl_chunk(
                                    path,
                                    lang,
                                    cursor.byte_offset,
                                    cursor.record_index,
                                    fetch_count,
                                ) {
                                    Ok(ch) => {
                                        next_byte_offset = ch.next_byte_offset;
                                        next_record_index = ch.next_record_index;
                                        stream_exhausted = ch.exhausted;
                                        ch.items
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "[daemon] permissive text curriculum error '{}': {e}",
                                            path.display()
                                        );
                                        job_done = true;
                                        Vec::new()
                                    }
                                }
                            }
                            CurriculumSourceKind::TechMarkdownDocs { path, lang } => {
                                let key = (path.clone(), lang.as_str().to_string());
                                if !caches.tech_docs.contains_key(&key) {
                                    match read_tech_docs_chunk(path, lang, 0, usize::MAX) {
                                        Ok(all) => {
                                            caches.tech_docs.insert(key.clone(), all.items);
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[daemon] tech-docs curriculum error '{}': {e}",
                                                path.display()
                                            );
                                            job_done = true;
                                        }
                                    }
                                }
                                if let Some(all_items) = caches.tech_docs.get(&key) {
                                    let start = (cursor.record_index as usize).min(all_items.len());
                                    let end = start.saturating_add(fetch_count).min(all_items.len());
                                    next_record_index = end as u64;
                                    stream_exhausted = end >= all_items.len();
                                    all_items[start..end].to_vec()
                                } else {
                                    Vec::new()
                                }
                            }
                            CurriculumSourceKind::CocoCaptions {
                                images_dir,
                                captions_json,
                                lang,
                            } => {
                                if !caches.coco.contains_key(captions_json) {
                                    match CocoCurriculumIndex::load(images_dir, captions_json) {
                                        Ok(idx) => {
                                            caches.coco.insert(captions_json.clone(), idx);
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[daemon] COCO index error '{}': {e}",
                                                captions_json.display()
                                            );
                                            job_done = true;
                                        }
                                    }
                                }
                                if let Some(idx_ref) = caches.coco.get(captions_json) {
                                    let ch = idx_ref.slice(cursor.record_index, fetch_count, lang);
                                    next_record_index = ch.next_record_index;
                                    stream_exhausted = ch.exhausted;
                                    ch.items
                                } else {
                                    Vec::new()
                                }
                            }
                            CurriculumSourceKind::PermissiveVisionManifest {
                                root_dir,
                                manifest_jsonl,
                                lang,
                            } => {
                                if !caches.permissive_vision.contains_key(manifest_jsonl) {
                                    match PermissiveVisionIndex::load(root_dir, manifest_jsonl) {
                                        Ok(idx) => {
                                            caches
                                                .permissive_vision
                                                .insert(manifest_jsonl.clone(), idx);
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[daemon] permissive vision index error '{}': {e}",
                                                manifest_jsonl.display()
                                            );
                                            job_done = true;
                                        }
                                    }
                                }
                                if let Some(idx_ref) = caches.permissive_vision.get(manifest_jsonl)
                                {
                                    let ch = idx_ref.slice(cursor.record_index, fetch_count, lang);
                                    next_record_index = ch.next_record_index;
                                    stream_exhausted = ch.exhausted;
                                    ch.items
                                } else {
                                    Vec::new()
                                }
                            }
                            CurriculumSourceKind::AudioFolder { wav_dir, lang } => {
                                if !caches.audio_folders.contains_key(wav_dir) {
                                    match AudioFolderCurriculumIndex::load(wav_dir) {
                                        Ok(idx) => {
                                            caches.audio_folders.insert(wav_dir.clone(), idx);
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "[daemon] audio-folder index error '{}': {e}",
                                                wav_dir.display()
                                            );
                                            job_done = true;
                                        }
                                    }
                                }
                                if let Some(idx_ref) = caches.audio_folders.get(wav_dir) {
                                    let ch = idx_ref.slice(cursor.record_index, fetch_count, lang);
                                    next_record_index = ch.next_record_index;
                                    stream_exhausted = ch.exhausted;
                                    ch.items
                                } else {
                                    Vec::new()
                                }
                            }
                        };

                        if !job_done && fetched_items.is_empty() {
                            let made_progress = next_byte_offset != cursor.byte_offset
                                || next_record_index != cursor.record_index;
                            cursor.byte_offset = next_byte_offset;
                            cursor.record_index = next_record_index;
                            if let Ok(mut guard) = shared.lock() {
                                guard.cursors.update(cursor.clone());
                            }
                            if stream_exhausted || !made_progress {
                                job_done = true;
                            }
                        } else if !job_done {
                            let workers = cfg.prefetch_workers.clamp(1, 4);
                            let mut stopped_early = false;

                            match fetched_items.first() {
                                Some(CurriculumItem::TextParagraph { .. }) => {
                                    for (idx, item) in fetched_items.into_iter().enumerate() {
                                        if should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
                                            stopped_early = true;
                                            break;
                                        }
                                        if let CurriculumItem::TextParagraph { lang, text, .. } = item {
                                            match handle.study_step_paragraph_and_wait(lang, text) {
                                                Ok(thought) => {
                                                    let _ = handle.end_document_boundary();
                                                    if !is_byte_stream {
                                                        cursor.record_index =
                                                            start_rec.saturating_add((idx + 1) as u64);
                                                    }
                                                    after_item_studied(
                                                        &thought,
                                                        "text",
                                                        false,
                                                        &mut cursor,
                                                        &cfg,
                                                        &handle,
                                                        &shared,
                                                        &subs,
                                                        &mut items_since_sleep,
                                                        &mut items_since_metrics,
                                                        &mut sleeps_since_ckpt,
                                                    );
                                                }
                                                Err(_) => {
                                                    stopped_early = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(CurriculumItem::CaptionedImage { .. }) => {
                                    let base_ingested = cursor.items_ingested;
                                    let specs: Vec<(PathBuf, Option<String>, LanguageTag, bool)> =
                                        fetched_items
                                            .into_iter()
                                            .enumerate()
                                            .filter_map(|(i, item)| match item {
                                                CurriculumItem::CaptionedImage {
                                                    image_path,
                                                    caption,
                                                    lang,
                                                } => {
                                                    let drop_txt = should_drop_paired_text(
                                                        &job.job_id,
                                                        base_ingested.saturating_add(i as u64),
                                                        cfg.modality_dropout_prob,
                                                    );
                                                    let cap_opt = (!drop_txt).then_some(caption);
                                                    Some((image_path, cap_opt, lang, drop_txt))
                                                }
                                                _ => None,
                                            })
                                            .collect();

                                    let encoded_batch = encode_image_block_parallel(
                                        &specs,
                                        concept_dim,
                                        &neural_encoders,
                                        workers,
                                    );
                                    for (idx, res) in encoded_batch.into_iter().enumerate() {
                                        if should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
                                            stopped_early = true;
                                            break;
                                        }
                                        let drop_txt = specs.get(idx).map(|s| s.3).unwrap_or(false);
                                        match res {
                                            Ok(frame) => {
                                                match handle.study_step_and_wait(
                                                    SensoryInput::PerceptualFrame(frame),
                                                ) {
                                                    Ok(thought) => {
                                                        let _ = handle.end_document_boundary();
                                                        cursor.record_index = start_rec
                                                            .saturating_add((idx + 1) as u64);
                                                        after_item_studied(
                                                            &thought,
                                                            "vision",
                                                            drop_txt,
                                                            &mut cursor,
                                                            &cfg,
                                                            &handle,
                                                            &shared,
                                                            &subs,
                                                            &mut items_since_sleep,
                                                            &mut items_since_metrics,
                                                            &mut sleeps_since_ckpt,
                                                        );
                                                    }
                                                    Err(_) => {
                                                        stopped_early = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                eprintln!(
                                                    "[daemon] curriculum image error '{}': {e}",
                                                    specs
                                                        .get(idx)
                                                        .map(|s| s.0.display().to_string())
                                                        .unwrap_or_default()
                                                );
                                                cursor.record_index =
                                                    start_rec.saturating_add((idx + 1) as u64);
                                                if let Ok(mut guard) = shared.lock() {
                                                    guard.cursors.update(cursor.clone());
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(CurriculumItem::LabeledAudio { .. }) => {
                                    let base_ingested = cursor.items_ingested;
                                    let specs: Vec<(PathBuf, Option<String>, LanguageTag, bool)> =
                                        fetched_items
                                            .into_iter()
                                            .enumerate()
                                            .filter_map(|(i, item)| match item {
                                                CurriculumItem::LabeledAudio {
                                                    wav_path,
                                                    label,
                                                    lang,
                                                    ..
                                                } => {
                                                    let drop_txt = should_drop_paired_text(
                                                        &job.job_id,
                                                        base_ingested.saturating_add(i as u64),
                                                        cfg.modality_dropout_prob,
                                                    );
                                                    let lbl_opt = (!drop_txt).then_some(label);
                                                    Some((wav_path, lbl_opt, lang, drop_txt))
                                                }
                                                _ => None,
                                            })
                                            .collect();

                                    let encoded_batch = encode_audio_block_parallel(
                                        &specs,
                                        concept_dim,
                                        &neural_encoders,
                                        workers,
                                    );
                                    for (idx, res) in encoded_batch.into_iter().enumerate() {
                                        if should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
                                            stopped_early = true;
                                            break;
                                        }
                                        let drop_txt = specs.get(idx).map(|s| s.3).unwrap_or(false);
                                        match res {
                                            Ok(frames) if !frames.is_empty() => {
                                                let mut last_thought = None;
                                                for frame in frames {
                                                    match handle.study_step_and_wait(
                                                        SensoryInput::PerceptualFrame(frame),
                                                    ) {
                                                        Ok(thought) => {
                                                            last_thought = Some(thought);
                                                        }
                                                        Err(_) => {
                                                            stopped_early = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                                if stopped_early {
                                                    break;
                                                }
                                                if let Some(thought) = last_thought {
                                                    let _ = handle.end_document_boundary();
                                                    cursor.record_index =
                                                        start_rec.saturating_add((idx + 1) as u64);
                                                    after_item_studied(
                                                        &thought,
                                                        "audio",
                                                        drop_txt,
                                                        &mut cursor,
                                                        &cfg,
                                                        &handle,
                                                        &shared,
                                                        &subs,
                                                        &mut items_since_sleep,
                                                        &mut items_since_metrics,
                                                        &mut sleeps_since_ckpt,
                                                    );
                                                }
                                            }
                                            Ok(_) => {
                                                cursor.record_index =
                                                    start_rec.saturating_add((idx + 1) as u64);
                                                if let Ok(mut guard) = shared.lock() {
                                                    guard.cursors.update(cursor.clone());
                                                }
                                            }
                                            Err(e) => {
                                                eprintln!(
                                                    "[daemon] curriculum audio error '{}': {e}",
                                                    specs
                                                        .get(idx)
                                                        .map(|s| s.0.display().to_string())
                                                        .unwrap_or_default()
                                                );
                                                cursor.record_index =
                                                    start_rec.saturating_add((idx + 1) as u64);
                                                if let Ok(mut guard) = shared.lock() {
                                                    guard.cursors.update(cursor.clone());
                                                }
                                            }
                                        }
                                    }
                                }
                                None => {}
                            }

                            if !stopped_early {
                                cursor.byte_offset = next_byte_offset;
                                cursor.record_index = next_record_index;
                                if let Ok(mut guard) = shared.lock() {
                                    guard.cursors.update(cursor.clone());
                                }
                                if stream_exhausted
                                    || job
                                        .max_items
                                        .is_some_and(|cap| cursor.items_ingested >= cap as u64)
                                {
                                    job_done = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        if job_done {
            cursor.completed = true;
            if let StudyJobKind::CurriculumStream { source } = &job.kind {
                match source {
                    CurriculumSourceKind::TechMarkdownDocs { path, lang } => {
                        caches
                            .tech_docs
                            .remove(&(path.clone(), lang.as_str().to_string()));
                    }
                    CurriculumSourceKind::CocoCaptions { captions_json, .. } => {
                        caches.coco.remove(captions_json);
                    }
                    CurriculumSourceKind::PermissiveVisionManifest { manifest_jsonl, .. } => {
                        caches.permissive_vision.remove(manifest_jsonl);
                    }
                    CurriculumSourceKind::AudioFolder { wav_dir, .. } => {
                        caches.audio_folders.remove(wav_dir);
                    }
                    _ => {}
                }
            }
            if let Ok(mut guard) = shared.lock() {
                guard.cursors.update(cursor.clone());
                if guard
                    .queue
                    .pending
                    .front()
                    .is_some_and(|j| j.job_id == job.job_id)
                {
                    guard.queue.pending.pop_front();
                }
                if !guard.queue.completed_ids.iter().any(|id| id == &job.job_id) {
                    guard.queue.completed_ids.push(job.job_id.clone());
                }
                guard.active_job = None;
            }
            persist_queue_and_cursors(&shared);
        } else if cfg.interleave_jobs {
            if let Ok(mut guard) = shared.lock() {
                if guard.queue.pending.len() > 1
                    && guard
                        .queue
                        .pending
                        .front()
                        .is_some_and(|j| j.job_id == job.job_id)
                {
                    if let Some(front_job) = guard.queue.pending.pop_front() {
                        guard.queue.pending.push_back(front_job);
                    }
                }
                guard.active_job = None;
            }
            if let Some(aff) = sync_daemon_system1_and_nmis(&handle, &shared) {
                last_affect = aff;
                let lp_e = job_lp.entry(job.job_id.clone()).or_insert(0.0);
                *lp_e = 0.7 * *lp_e + 0.3 * aff.joy;
                let p_e = job_pain.entry(job.job_id.clone()).or_insert(0.0);
                *p_e = 0.7 * *p_e + 0.3 * aff.pain;
            }
            persist_queue_and_cursors(&shared);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn after_item_studied(
    thought: &ThoughtState,
    modality_tag: &str,
    dropout_used: bool,
    cursor: &mut StudyCursor,
    cfg: &DaemonConfig,
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
    subs: &Arc<AtomicUsize>,
    items_since_sleep: &mut u64,
    items_since_metrics: &mut u64,
    sleeps_since_ckpt: &mut u64,
) {
    cursor.items_ingested = cursor.items_ingested.saturating_add(1);
    cursor.last_epoch = thought.epoch;
    *items_since_sleep = items_since_sleep.saturating_add(1);
    *items_since_metrics = items_since_metrics.saturating_add(1);
    if let Ok(mut guard) = shared.lock() {
        guard.queue.items_studied_total = guard.queue.items_studied_total.saturating_add(1);
        *guard
            .queue
            .modality_counts
            .entry(modality_tag.to_string())
            .or_insert(0) += 1;
        if dropout_used {
            guard.queue.modality_dropout_applied =
                guard.queue.modality_dropout_applied.saturating_add(1);
        }
        guard.cursors.update(cursor.clone());
    }
    if cfg.metrics_every_study_items > 0 && *items_since_metrics >= cfg.metrics_every_study_items {
        *items_since_metrics = 0;
        append_metric_sample(handle, shared, subs);
    }
    if cfg.sleep_every_study_items > 0 && *items_since_sleep >= cfg.sleep_every_study_items {
        sleep_checkpoint_and_verify(
            cfg,
            handle,
            shared,
            subs,
            sleeps_since_ckpt,
            items_since_sleep,
        );
    }
    if cfg.inter_item_yield_ms > 0 {
        std::thread::sleep(Duration::from_millis(cfg.inter_item_yield_ms));
    }
}

fn encode_image_frame(
    path: &Path,
    caption: Option<&str>,
    lang: &LanguageTag,
    dim: usize,
    encoders: &NeuralPerceptualEncoders,
) -> Result<SensoryFrame, WorkspaceError> {
    let mut frame =
        VisionFileOrFramePipeline::with_neural(encoders.clone()).encode_file(path, dim)?;
    frame.text = caption
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (lang.clone(), s.to_string()));
    Ok(frame)
}

fn encode_audio_frame(
    path: &Path,
    label: Option<&str>,
    lang: &LanguageTag,
    dim: usize,
    encoders: &NeuralPerceptualEncoders,
) -> Result<SensoryFrame, WorkspaceError> {
    let mut frame =
        AudioSpectrogramPipeline::with_neural(encoders.clone()).encode_wav_file(path, dim)?;
    frame.text = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (lang.clone(), s.to_string()));
    Ok(frame)
}

/// Level 1/2 parallel image block encoder: decodes RGB images and builds `128×128` CHW tensors
/// across up to `workers.clamp(1, 4)` scoped CPU threads, then runs 1 batched GPU forward pass.
fn encode_image_block_parallel(
    specs: &[(PathBuf, Option<String>, LanguageTag, bool)],
    dim: usize,
    encoders: &NeuralPerceptualEncoders,
    workers: usize,
) -> Vec<Result<SensoryFrame, WorkspaceError>> {
    if specs.is_empty() {
        return Vec::new();
    }
    let use_neural = encoders.has_vision() && encoders.dim() == dim;
    let num_workers = workers.clamp(1, 4).min(specs.len());
    let chunk_size = specs.len().div_ceil(num_workers);

    enum PreppedVision {
        Neural {
            chw: Vec<f32>,
            width: u32,
            height: u32,
            fname: String,
        },
        Handcrafted(SensoryFrame),
    }

    let prepped: Vec<Result<PreppedVision, WorkspaceError>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in specs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (path, caption, lang, _) in chunk {
                    let res = RgbImageFrame::from_file(path).and_then(|rgb| {
                        let fname = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("image")
                            .to_string();
                        if use_neural {
                            let chw = rgb_frame_to_chw(&rgb);
                            Ok(PreppedVision::Neural {
                                chw,
                                width: rgb.width,
                                height: rgb.height,
                                fname,
                            })
                        } else {
                            let raw_features = extract_vision_descriptor_96(&rgb);
                            let modality = ModalityId::vision();
                            let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
                            let text = caption
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(|s| (lang.clone(), s.to_string()));
                            Ok(PreppedVision::Handcrafted(SensoryFrame {
                                modality,
                                embedding,
                                raw_features: Some(raw_features),
                                text,
                                salience: 1.0,
                                source_summary: Some(format!(
                                    "VisionFile({}x{}, {fname})",
                                    rgb.width, rgb.height
                                )),
                                is_imagination: false,
                                slots: Vec::new(),
                                slot_boxes: Vec::new(),
                            }))
                        }
                    });
                    local.push(res);
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(specs.len());
        for h in handles {
            if let Ok(local) = h.join() {
                all.extend(local);
            }
        }
        all
    });

    if !use_neural {
        return prepped
            .into_iter()
            .map(|r| {
                r.and_then(|p| match p {
                    PreppedVision::Handcrafted(f) => Ok(f),
                    PreppedVision::Neural { .. } => Err(WorkspaceError::InvalidConfig(
                        "unexpected neural vision prep without encoder".to_string(),
                    )),
                })
            })
            .collect();
    }

    let mut chws = Vec::new();
    let mut meta: Vec<(usize, u32, u32, String)> = Vec::new();
    let mut out: Vec<Option<Result<SensoryFrame, WorkspaceError>>> =
        (0..specs.len()).map(|_| None).collect();

    for (idx, item) in prepped.into_iter().enumerate() {
        match item {
            Ok(PreppedVision::Neural {
                chw,
                width,
                height,
                fname,
            }) => {
                chws.push(chw);
                meta.push((idx, width, height, fname));
            }
            Ok(PreppedVision::Handcrafted(f)) => {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(Ok(f));
                }
            }
            Err(e) => {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(Err(e));
                }
            }
        }
    }

    if !chws.is_empty() {
        match encoders.encode_chw_batch_with_slots(&chws) {
            Ok(Some(items)) => {
                for ((idx, width, height, fname), (emb, slots)) in meta.into_iter().zip(items) {
                    let text = specs
                        .get(idx)
                        .and_then(|(_, cap, lang, _)| {
                            cap.as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(|s| (lang.clone(), s.to_string()))
                        });
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = Some(Ok(SensoryFrame {
                            modality: ModalityId::vision(),
                            embedding: l2_normalize(&emb),
                            raw_features: None,
                            text,
                            salience: 1.0,
                            source_summary: Some(format!(
                                "VisionNeuralFile({width}x{height}, {fname})"
                            )),
                            is_imagination: false,
                            slots,
                            slot_boxes: Vec::new(),
                        }));
                    }
                }
            }
            Ok(None) => {
                for (idx, _, _, _) in meta {
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = Some(Err(WorkspaceError::InvalidConfig(
                            "vision encoder unavailable during batch".to_string(),
                        )));
                    }
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for (idx, _, _, _) in meta {
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = Some(Err(WorkspaceError::TensorRead(msg.clone())));
                    }
                }
            }
        }
    }

    out.into_iter()
        .map(|opt| {
            opt.unwrap_or_else(|| {
                Err(WorkspaceError::InvalidConfig(
                    "missing image slot in parallel batch".to_string(),
                ))
            })
        })
        .collect()
}

/// Level 1/2 parallel audio block encoder: decodes WAV files and computes `40×64` log-Mel
/// spectrograms (with automatic sliding-window chunking for clips `> 6.0s`) across up to
/// `workers.clamp(1, 4)` scoped CPU threads, then runs 1 batched GPU forward pass.
fn encode_audio_block_parallel(
    specs: &[(PathBuf, Option<String>, LanguageTag, bool)],
    dim: usize,
    encoders: &NeuralPerceptualEncoders,
    workers: usize,
) -> Vec<Result<Vec<SensoryFrame>, WorkspaceError>> {
    if specs.is_empty() {
        return Vec::new();
    }
    let use_neural = encoders.has_audio() && encoders.dim() == dim;
    let num_workers = workers.clamp(1, 4).min(specs.len());
    let chunk_size = specs.len().div_ceil(num_workers);

    enum PreppedAudio {
        Neural {
            mels: Vec<Vec<f32>>,
            summaries: Vec<String>,
        },
        Handcrafted(Vec<SensoryFrame>),
    }

    let prepped: Vec<Result<PreppedAudio, WorkspaceError>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in specs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for (path, label, lang, _) in chunk {
                    let res = read_wav_mono(path).and_then(|(samples, sample_rate)| {
                        let fname = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("clip.wav");
                        let sr_f = sample_rate.max(1) as f32;
                        let duration_secs = samples.len() as f32 / sr_f;
                        let ranges = if duration_secs > 6.0 {
                            compute_audio_window_ranges(samples.len(), sample_rate, 5.0, 2.5)
                        } else {
                            vec![(0, samples.len())]
                        };
                        let total = ranges.len().max(1);
                        let label_text = label
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| (lang.clone(), s.to_string()));

                        if use_neural {
                            let mut mels = Vec::with_capacity(ranges.len());
                            let mut summaries = Vec::with_capacity(ranges.len());
                            for (w_idx, &(s, e)) in ranges.iter().enumerate() {
                                mels.push(waveform_to_log_mel_40x64(&samples[s..e], sample_rate));
                                if total == 1 {
                                    summaries.push(format!(
                                        "AudioNeuralWav({sample_rate}Hz, {} samples, {fname})",
                                        samples.len()
                                    ));
                                } else {
                                    let t0 = s as f32 / sr_f;
                                    let t1 = e as f32 / sr_f;
                                    summaries.push(format!(
                                        "AudioNeuralWavWin({}/{total}, {t0:.1}s-{t1:.1}s, {fname})",
                                        w_idx + 1
                                    ));
                                }
                            }
                            Ok(PreppedAudio::Neural { mels, summaries })
                        } else {
                            let modality = ModalityId::audio();
                            let mut frames = Vec::with_capacity(ranges.len());
                            for (w_idx, &(s, e)) in ranges.iter().enumerate() {
                                let raw_features = extract_audio_descriptor_from_waveform(
                                    &samples[s..e],
                                    sample_rate,
                                )?;
                                let embedding =
                                    project_perceptual_base(&modality, &raw_features, dim)?;
                                let summary = if total == 1 {
                                    format!(
                                        "AudioWav({sample_rate}Hz, {} samples, {fname})",
                                        samples.len()
                                    )
                                } else {
                                    let t0 = s as f32 / sr_f;
                                    let t1 = e as f32 / sr_f;
                                    format!(
                                        "AudioWavWin({}/{total}, {t0:.1}s-{t1:.1}s, {fname})",
                                        w_idx + 1
                                    )
                                };
                                frames.push(SensoryFrame {
                                    modality: modality.clone(),
                                    embedding,
                                    raw_features: Some(raw_features),
                                    text: if w_idx == 0 { label_text.clone() } else { None },
                                    salience: 1.0,
                                    source_summary: Some(summary),
                                    is_imagination: false,
                                    slots: Vec::new(),
                                    slot_boxes: Vec::new(),
                                });
                            }
                            Ok(PreppedAudio::Handcrafted(frames))
                        }
                    });
                    local.push(res);
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(specs.len());
        for h in handles {
            if let Ok(local) = h.join() {
                all.extend(local);
            }
        }
        all
    });

    if !use_neural {
        return prepped
            .into_iter()
            .map(|r| {
                r.and_then(|p| match p {
                    PreppedAudio::Handcrafted(frames) => Ok(frames),
                    PreppedAudio::Neural { .. } => Err(WorkspaceError::InvalidConfig(
                        "unexpected neural audio prep without encoder".to_string(),
                    )),
                })
            })
            .collect();
    }

    let mut all_mels = Vec::new();
    let mut owners: Vec<(usize, usize, String)> = Vec::new();
    let mut out: Vec<Option<Result<Vec<SensoryFrame>, WorkspaceError>>> =
        (0..specs.len()).map(|_| None).collect();

    for (idx, item) in prepped.into_iter().enumerate() {
        match item {
            Ok(PreppedAudio::Neural { mels, summaries }) => {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(Ok(Vec::with_capacity(mels.len())));
                }
                for (w_idx, (mel, summary)) in mels.into_iter().zip(summaries).enumerate() {
                    all_mels.push(mel);
                    owners.push((idx, w_idx, summary));
                }
            }
            Ok(PreppedAudio::Handcrafted(frames)) => {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(Ok(frames));
                }
            }
            Err(e) => {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(Err(e));
                }
            }
        }
    }

    if !all_mels.is_empty() {
        let batch_res = if encoders.has_audio_env() {
            encoders.encode_mels_dual_stream_batch(&all_mels).map(|opt| {
                opt.map(|items| {
                    items
                        .into_iter()
                        .map(|d| {
                            let slots = d.plane1_slots();
                            (d.fused_embedding, slots)
                        })
                        .collect::<Vec<_>>()
                })
            })
        } else {
            encoders.encode_mels_batch(&all_mels).map(|opt| {
                opt.map(|embs| embs.into_iter().map(|e| (e, Vec::new())).collect::<Vec<_>>())
            })
        };
        match batch_res {
            Ok(Some(items)) => {
                for ((idx, w_idx, summary), (emb, slots)) in owners.into_iter().zip(items) {
                    let text = if w_idx == 0 {
                        specs.get(idx).and_then(|(_, lbl, lang, _)| {
                            lbl.as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(|s| (lang.clone(), s.to_string()))
                        })
                    } else {
                        None
                    };
                    if let Some(Some(Ok(frames))) = out.get_mut(idx) {
                        frames.push(SensoryFrame {
                            modality: ModalityId::audio(),
                            embedding: l2_normalize(&emb),
                            raw_features: None,
                            text,
                            salience: 1.0,
                            source_summary: Some(summary),
                            is_imagination: false,
                            slots,
                            slot_boxes: Vec::new(),
                        });
                    }
                }
            }
            Ok(None) => {
                for (idx, _, _) in owners {
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = Some(Err(WorkspaceError::InvalidConfig(
                            "audio encoder unavailable during batch".to_string(),
                        )));
                    }
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for (idx, _, _) in owners {
                    if let Some(slot) = out.get_mut(idx) {
                        *slot = Some(Err(WorkspaceError::TensorRead(msg.clone())));
                    }
                }
            }
        }
    }

    out.into_iter()
        .map(|opt| {
            opt.unwrap_or_else(|| {
                Err(WorkspaceError::InvalidConfig(
                    "missing audio slot in parallel batch".to_string(),
                ))
            })
        })
        .collect()
}

/// Aggregated offline sharded reading summary produced by [`shadow_read_text_shards`]
/// and merged safely into the live engine during sleep via [`merge_shadow_summary_in_sleep`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowShardSummary {
    pub documents_read: usize,
    pub candidate_coactivations: Vec<(ConceptId, ConceptId, f32)>,
    pub candidate_relations: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)>,
}

fn resolve_grounded_shadow_concept(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    token: &str,
) -> Option<ConceptId> {
    if token.chars().count() < 3 {
        return None;
    }
    let candidates = memory.resolve_lexeme(lang, token);
    for (cid, weight) in candidates {
        if weight < 0.45 || memory.is_quarantined(cid) {
            continue;
        }
        if let Some(node) = memory.concept(cid) {
            if !node.provisional && !node.nameless {
                return Some(memory.canonical_id(cid));
            }
        }
    }
    None
}

/// Level 3 parallel offline "Shadow Reader" using [`default_grammar_rule_store`] (`M46`/`M65b`).
pub fn shadow_read_text_shards(
    memory: &AssociativeMemory,
    docs: &[(LanguageTag, String)],
    max_workers: usize,
) -> ShadowShardSummary {
    shadow_read_text_shards_with_grammar(
        memory,
        docs,
        max_workers,
        default_grammar_rule_store(),
    )
}

/// Level 3 parallel offline "Shadow Reader": borrows `&AssociativeMemory` and `&GrammarRuleStore`
/// read-only across up to `max_workers.clamp(1, 4)` scoped threads (zero memory cloning) to extract
/// corroborated co-activations and data-driven typed semantic relations across bulk text shards (`M65b`).
pub fn shadow_read_text_shards_with_grammar(
    memory: &AssociativeMemory,
    docs: &[(LanguageTag, String)],
    max_workers: usize,
    grammar: &GrammarRuleStore,
) -> ShadowShardSummary {
    if docs.is_empty() {
        return ShadowShardSummary::default();
    }
    let workers = max_workers.clamp(1, 4).min(docs.len());
    let chunk_size = docs.len().div_ceil(workers);

    type PairMap = HashMap<(ConceptId, ConceptId), u32>;
    type RelMap = HashMap<(ConceptId, SemanticRelationKind, ConceptId), u32>;

    let shard_results: Vec<(PairMap, RelMap)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in docs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut pairs: HashMap<(ConceptId, ConceptId), u32> = HashMap::new();
                let mut rels: HashMap<(ConceptId, SemanticRelationKind, ConceptId), u32> =
                    HashMap::new();
                for (lang, raw_text) in chunk {
                    let norm = normalize_discourse_text_with_grammar(raw_text, lang, false, grammar);
                    for clause in segment_clauses_with_grammar(&norm.normalized, lang, grammar) {
                        let toks = tokenize_words(&clause);
                        if toks.len() < 2 {
                            continue;
                        }
                        let mut clause_cids: Vec<ConceptId> = Vec::new();
                        for tok in &toks {
                            if let Some(cid) = resolve_grounded_shadow_concept(memory, lang, tok) {
                                if !clause_cids.contains(&cid) {
                                    clause_cids.push(cid);
                                }
                            }
                        }
                        for i in 0..clause_cids.len() {
                            for j in (i + 1)..clause_cids.len().min(i + 6) {
                                let a = clause_cids[i];
                                let b = clause_cids[j];
                                let key = if a.0 <= b.0 { (a, b) } else { (b, a) };
                                *pairs.entry(key).or_insert(0) += 1;
                            }
                        }
                        // Data-driven typed relation extraction via GrammarRuleStore (`M65b`).
                        if let Some((start_idx, pat_len, rel_kind)) =
                            grammar.match_relation_pattern(lang, &toks, false)
                        {
                            let end_idx = start_idx + pat_len;
                            if start_idx > 0 && end_idx < toks.len() {
                                if let (Some(subj), Some(obj)) = (
                                    resolve_grounded_shadow_concept(memory, lang, &toks[start_idx - 1]),
                                    resolve_grounded_shadow_concept(memory, lang, &toks[end_idx]),
                                ) {
                                    if subj != obj {
                                        *rels.entry((subj, rel_kind, obj)).or_insert(0) += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                (pairs, rels)
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(res) = h.join() {
                out.push(res);
            }
        }
        out
    });

    let mut total_pairs: HashMap<(ConceptId, ConceptId), u32> = HashMap::new();
    let mut total_rels: HashMap<(ConceptId, SemanticRelationKind, ConceptId), u32> = HashMap::new();
    for (p_map, r_map) in shard_results {
        for (k, v) in p_map {
            *total_pairs.entry(k).or_insert(0) += v;
        }
        for (k, v) in r_map {
            *total_rels.entry(k).or_insert(0) += v;
        }
    }

    let mut candidate_coactivations: Vec<(ConceptId, ConceptId, f32)> = total_pairs
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .map(|((a, b), count)| {
            let weight = (0.08 + 0.02 * (count.saturating_sub(2).min(6) as f32)).min(0.20);
            (a, b, weight)
        })
        .collect();
    candidate_coactivations.sort_by_key(|&(a, b, _)| (a.0, b.0));

    let mut candidate_relations: Vec<(ConceptId, SemanticRelationKind, ConceptId, f32)> = total_rels
        .into_iter()
        .filter(|&(_, count)| count >= 2)
        .map(|((s, r, o), count)| {
            let alpha = (0.06 + 0.02 * (count.saturating_sub(2).min(5) as f32)).min(0.16);
            (s, r, o, alpha)
        })
        .collect();
    candidate_relations.sort_by_key(|&(s, _, o, _)| (s.0, o.0));

    ShadowShardSummary {
        documents_read: docs.len(),
        candidate_coactivations,
        candidate_relations,
    }
}

/// Safely integrates a [`ShadowShardSummary`] into `engine` and executes a
/// `SleepRetentionGate`-guarded sleep consolidation cycle.
pub fn merge_shadow_summary_in_sleep(
    engine: &mut CognitiveEngine,
    summary: &ShadowShardSummary,
) -> Result<EpochTelemetry, WorkspaceError> {
    let epoch = engine.epoch();
    {
        let mem = engine.memory_mut();
        for &(a, b, weight) in &summary.candidate_coactivations {
            let cur = mem.synapse_weight(a, b);
            mem.add_synapse(a, b, (cur + weight * 0.5).min(0.20));
        }
        for &(subj, rel, obj, alpha) in &summary.candidate_relations {
            mem.learn_relation_with_source(
                subj,
                rel,
                obj,
                alpha.clamp(0.04, 0.20),
                epoch,
                RelationSource::Corpus,
            );
        }
    }

    let before_sleeps = engine.sleep_cycles();
    let mut last_thought = engine.step(SensoryInput::Idle)?;
    for _ in 0..32 {
        if engine.sleep_cycles() > before_sleeps {
            break;
        }
        last_thought = engine.step(SensoryInput::Idle)?;
    }
    Ok(last_thought)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::neural_encoders::{NeuralAudioEncoder, NeuralVisionEncoder};
    use crate::perceptual::{RgbImageFrame, write_wav_pcm16};
    use crate::session::save_live_session;
    use burn::prelude::Device;
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};
    use std::f32::consts::TAU;

    fn m77_session(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("neuroaxis_m77_daemon_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("session dir");
        dir
    }

    #[test]
    fn s1_skill_bank_bootstraps_reloads_and_leaves_bad_files_untouched() {
        let dir = m77_session("s1");
        let path = dir.join(S1_SKILLS_FILE);
        let boot = load_or_bootstrap_s1_bank(&dir).expect("bootstrap");
        assert!(path.exists(), "bootstrap bank must be saved");
        let checksum = |b: &S1SkillBank| b.active().map(|s| s.weights_checksum());
        assert!(checksum(&boot).is_some());
        assert_eq!(checksum(&load_or_bootstrap_s1_bank(&dir).expect("reload")), checksum(&boot));

        for bad in ["{not json", r#"{"active_skill":null,"skills":[]}"#] {
            fs::write(&path, bad).expect("write bad bank");
            let bank = load_or_bootstrap_s1_bank(&dir).expect("fallback");
            assert!(bank.active().is_some(), "falls back to the bootstrap skill for {bad}");
            assert_eq!(fs::read_to_string(&path).expect("read"), bad, "bad file left untouched");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_jepa1_bank_loads_when_present_else_empty() {
        let dir = m77_session("jepa1");
        assert_eq!(load_session_jepa1_bank(&dir).expert_count(), 0);
        let bank = crate::jepa1::tests::compact_test_bank();
        bank.save_json(&dir.join(JEPA1_BANK_FILE)).expect("save bank");
        let loaded = load_session_jepa1_bank(&dir);
        assert_eq!(loaded.expert_count(), 1);
        assert_eq!(loaded.bank_weights_checksum(), bank.bank_weights_checksum());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daemon_loads_neural_encoders_from_checkpoint_dir_and_ingests_media_jobs() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_daemon_neural_media_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let ckpt_dir = root.join("ckpts");
        let media_dir = root.join("media");
        let sock_path = root.join("neuroaxis.sock");
        fs::create_dir_all(&session_dir).expect("mkdir session");
        fs::create_dir_all(&ckpt_dir).expect("mkdir ckpts");
        fs::create_dir_all(&media_dir).expect("mkdir media");

        let device = Device::flex();
        device.seed(77);
        let dim = 32usize;
        let vis_enc = NeuralVisionEncoder::new(dim, &device);
        let aud_enc = NeuralAudioEncoder::new(dim, &device);
        vis_enc
            .save_checkpoint(&ckpt_dir.join(format!("vision_encoder_{dim}d.bpk")))
            .expect("save vision ckpt");
        aud_enc
            .save_checkpoint(&ckpt_dir.join(format!("audio_encoder_{dim}d.bpk")))
            .expect("save audio ckpt");

        let mut rgb = vec![0u8; 64 * 64 * 3];
        for y in 0..64 {
            for x in 0..64 {
                let off = (y * 64 + x) * 3;
                rgb[off] = ((x * 4) % 255) as u8;
                rgb[off + 1] = ((y * 4) % 255) as u8;
                rgb[off + 2] = 180;
            }
        }
        let img_path = media_dir.join("scene.png");
        RgbImageFrame::new(64, 64, rgb)
            .expect("rgb frame")
            .save_png(&img_path)
            .expect("save png");

        let sr = 16_000u32;
        let wave: Vec<f32> = (0..4000)
            .map(|i| 0.45 * (TAU * 520.0 * (i as f32) / (sr as f32)).sin())
            .collect();
        let wav_path = media_dir.join("sound.wav");
        write_wav_pcm16(&wav_path, &wave, sr).expect("write wav");

        let cfg_ws = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg_ws, &device);
        let mem = seed_english_lexicon(dim);
        let engine = CognitiveEngine::new(model, mem, cfg_ws, device.clone()).with_sleep_config(SleepConfig {
            idle_trigger_streak: 6,
            sleep_interval_ticks: 6,
            ..Default::default()
        });
        save_live_session(&engine, &session_dir).expect("seed session");

        let mut cfg = DaemonConfig::for_paths(session_dir, sock_path.clone());
        cfg.checkpoint_dir = Some(ckpt_dir);
        cfg.tick_hz = 40.0;
        cfg.sleep_every_study_items = 2;
        cfg.sleep_ticks = 6;
        cfg.inter_item_yield_ms = 0;
        cfg.exit_when_queue_empty = true;

        let jobs = vec![
            StudyJobSpec {
                job_id: "img_1".to_string(),
                kind: StudyJobKind::ImageFile {
                    path: img_path,
                    caption: None,
                    lang: LanguageTag::en(),
                },
                max_items: None,
            },
            StudyJobSpec {
                job_id: "aud_1".to_string(),
                kind: StudyJobKind::AudioFile {
                    path: wav_path,
                    label: None,
                    lang: LanguageTag::en(),
                },
                max_items: None,
            },
        ];

        let daemon = NeuroaxisDaemon::start(engine, cfg, jobs).expect("start daemon");
        let summary = daemon.wait_until_stopped().expect("daemon stopped");
        assert_eq!(summary.items_studied_total, 2);
        assert_eq!(summary.completed_jobs, 2);
        assert_eq!(summary.pending_jobs, 0);
        assert!(summary.wrote_final_checkpoint);
        assert!(!sock_path.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn curriculum_stream_interleaves_modalities_applies_dropout_and_resumes_without_duplicates() {
        use neuroaxis_ingest::curriculum::discover_curriculum_sources;

        let root = std::env::temp_dir().join(format!(
            "neuroaxis_daemon_curriculum_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let ds_dir = root.join("datasets");
        let childhood_dir = ds_dir.join("childhood_m110");
        let common_pile_dir = ds_dir.join("common_pile_m122");
        let docs_dir = root.join("docs");
        let pv_root = ds_dir.join("permissive_vision");
        let pv_imgs = pv_root.join("images/pd12m");
        let fsd_dir = ds_dir.join("fsd50k");
        let ckpt_dir = root.join("ckpts");
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");
        for d in [
            &childhood_dir,
            &common_pile_dir,
            &docs_dir,
            &pv_root,
            &pv_imgs,
            &fsd_dir,
            &ckpt_dir,
            &session_dir,
        ] {
            fs::create_dir_all(d).expect("mkdir");
        }

        // 1. Permissive text sources (EN/PT childhood, Common Pile, TechDocs)
        let mut en_lines = String::new();
        let mut pt_lines = String::new();
        let mut cp_lines = String::new();
        for i in 0..4 {
            en_lines.push_str(&format!(
                "{{\"title\": \"Topic{i}\", \"text\": \"Topic{i} travels toward the forest harbor in clean air.\"}}\n"
            ));
            pt_lines.push_str(&format!(
                "{{\"title\": \"Tema{i}\", \"text\": \"Tema{i} descreve uma arvore verde perto do rio calmo.\"}}\n"
            ));
            cp_lines.push_str(&format!(
                "{{\"text\": \"Section {i} explains how coastal currents warm the nearby harbor.\"}}\n"
            ));
        }
        fs::write(childhood_dir.join("en.jsonl"), en_lines).expect("write en");
        fs::write(childhood_dir.join("pt.jsonl"), pt_lines).expect("write pt");
        fs::write(common_pile_dir.join("libretexts.jsonl"), cp_lines).expect("write common pile");
        fs::write(
            docs_dir.join("architecture.md"),
            "The workspace loop integrates memory anchors cleanly. Sleep plasticity preserves retention.\n\nEach sensory pipeline emits normalized unit vectors.\n\nThe retention gate monitors every modality bucket.\n",
        )
        .expect("write doc");

        // 2. Paired Vision (permissive_vision manifest) & Audio (fsd50k folder) with neural 32d encoders
        let device = Device::flex();
        device.seed(99);
        let dim = 32usize;
        NeuralVisionEncoder::new(dim, &device)
            .save_checkpoint(&ckpt_dir.join(format!("vision_encoder_{dim}d.bpk")))
            .expect("save vision");
        NeuralAudioEncoder::new(dim, &device)
            .save_checkpoint(&ckpt_dir.join(format!("audio_encoder_{dim}d.bpk")))
            .expect("save audio");

        let mut pv_manifest_lines = String::new();
        let sr = 16_000u32;
        for i in 0..4 {
            let mut rgb = vec![0u8; 64 * 64 * 3];
            for y in 0..64 {
                for x in 0..64 {
                    let off = (y * 64 + x) * 3;
                    rgb[off] = ((x * 3 + i * 30) % 255) as u8;
                    rgb[off + 1] = ((y * 3 + i * 20) % 255) as u8;
                    rgb[off + 2] = (80 + i * 40) as u8;
                }
            }
            let fname = format!("img_{i}.png");
            RgbImageFrame::new(64, 64, rgb)
                .expect("rgb")
                .save_png(&pv_imgs.join(&fname))
                .expect("save png");
            pv_manifest_lines.push_str(&format!(
                "{{\"image\": \"images/pd12m/{fname}\", \"captions\": [\"A wooden boat beside coastal pine trees in scene {i}.\"], \"source\": \"pd12m\"}}\n"
            ));

            let freq = 350.0 + (i as f32) * 180.0;
            let wave: Vec<f32> = (0..4000)
                .map(|s| 0.4 * (TAU * freq * (s as f32) / (sr as f32)).sin())
                .collect();
            let wname = format!("clip_{i}.wav");
            write_wav_pcm16(&fsd_dir.join(&wname), &wave, sr).expect("write wav");
        }
        fs::write(pv_root.join("manifest.jsonl"), pv_manifest_lines)
            .expect("write permissive vision manifest");

        let cfg_ws = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg_ws, &device);
        let mem = seed_english_lexicon(dim);
        let engine = CognitiveEngine::new(model, mem, cfg_ws, device.clone()).with_sleep_config(SleepConfig {
            idle_trigger_streak: 6,
            sleep_interval_ticks: 6,
            ..Default::default()
        });
        save_live_session(&engine, &session_dir).expect("seed session");

        let specs = discover_curriculum_sources(&ds_dir, Some(&docs_dir), Some(3));
        assert_eq!(specs.len(), 6);
        let jobs = study_jobs_from_curriculum(specs);

        // Run Phase 1 bounded by max_epochs to force mid-curriculum checkpoint & cursor save.
        let mut cfg1 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg1.checkpoint_dir = Some(ckpt_dir.clone());
        cfg1.tick_hz = 1.0;
        cfg1.study_block_items = 2;
        cfg1.sleep_every_study_items = 6;
        cfg1.sleep_ticks = 6;
        cfg1.metrics_every_study_items = 2;
        cfg1.inter_item_yield_ms = 0;
        cfg1.max_epochs = Some(6);
        cfg1.modality_dropout_prob = 0.35;
        cfg1.interleave_jobs = true;

        let daemon1 = NeuroaxisDaemon::start(engine, cfg1, jobs).expect("start phase 1");
        let s1 = daemon1.wait_until_stopped().expect("phase 1 stop");
        assert!(
            s1.items_studied_total >= 4 && s1.items_studied_total < 18,
            "expected mid-curriculum stop in [4, 18), got {}",
            s1.items_studied_total
        );
        assert!(s1.wrote_final_checkpoint);

        // Phase 2: reload session without passing any jobs and finish via persisted queue & cursors.
        let (mem2, fl2) = crate::session::load_live_session(&session_dir)
            .expect("reload")
            .expect("session exists");
        let cfg_ws2 = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model2 = WorkspaceModel::new(&cfg_ws2, &device);
        let mut eng2 = CognitiveEngine::new(model2, mem2, cfg_ws2, device)
            .with_frame_learner(fl2)
            .with_sleep_config(SleepConfig {
                idle_trigger_streak: 6,
                sleep_interval_ticks: 6,
                ..Default::default()
            });
        crate::session::load_session_neural_state_into_engine(&mut eng2, &session_dir)
            .expect("restore neural state");

        let mut cfg2 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg2.checkpoint_dir = Some(ckpt_dir);
        cfg2.tick_hz = 40.0;
        cfg2.study_block_items = 2;
        cfg2.sleep_every_study_items = 6;
        cfg2.sleep_ticks = 6;
        cfg2.metrics_every_study_items = 2;
        cfg2.inter_item_yield_ms = 0;
        cfg2.exit_when_queue_empty = true;
        cfg2.modality_dropout_prob = 0.35;
        cfg2.interleave_jobs = true;

        let daemon2 = NeuroaxisDaemon::start(eng2, cfg2, Vec::new()).expect("start phase 2");
        let s2 = daemon2.wait_until_stopped().expect("phase 2 stop");
        assert_eq!(s2.completed_jobs, 6);
        assert_eq!(s2.pending_jobs, 0);
        // 5 * 3 + 3 (from 3-paragraph tech_docs) = 18 exact total items with zero duplicates.
        assert_eq!(s2.items_studied_total, 18);
        assert!(s2.modality_counts.get("text").copied().unwrap_or(0) >= 12);
        assert_eq!(s2.modality_counts.get("vision").copied(), Some(3));
        assert_eq!(s2.modality_counts.get("audio").copied(), Some(3));
        assert!(s2.modality_dropout_applied >= 1);
        assert_eq!(s2.retention_rollbacks, 0);

        let metrics = read_metrics_history(&session_dir, 64).expect("metrics history");
        assert!(!metrics.is_empty());
        assert_eq!(
            metrics.last().map(|m| m.items_studied_total),
            Some(18)
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_async_inner_voice_worker_primes_without_blocking_or_polluting_memory() {
        use crate::decoders::spawn_mock_unix_talker_server;
        use crate::ipc::IpcClient;
        use crate::model::{WorkspaceConfig, WorkspaceModel};
        use burn::prelude::*;
        use neuroaxis_core::{PartOfSpeech, SemanticCategory, deterministic_unit_vec};
        use neuroaxis_memory::AssociativeMemory;

        let root = std::env::temp_dir().join(format!(
            "neuroaxis_m24_5_daemon_iv_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("sess");
        let sock_path = root.join("daemon.sock");
        let talker_sock = root.join("talker.sock");
        let mock_talker = spawn_mock_unix_talker_server(&talker_sock).expect("spawn talker");

        let dim = 64;
        let device = Device::flex();
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut mem = AssociativeMemory::new(dim);
        for w in ["forest", "river", "water", "traveler", "walk"] {
            let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), dim);
            let cid = mem
                .insert_concept(
                    SemanticCategory::Location,
                    PartOfSpeech::Noun,
                    Some(w.to_string()),
                    emb,
                    None,
                    0,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(w, LanguageTag::en(), cid, 0.95);
        }
        let eng = CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &device), mem, ws_cfg, device);
        let mut cfg = DaemonConfig::for_paths(session_dir, sock_path.clone());
        cfg.tick_hz = 40.0;
        cfg.enable_inner_voice = true;
        cfg.talker_endpoint = Some(LlmTalkerEndpoint::UnixSocket(talker_sock));
        cfg.inner_voice_config.min_epistemic_dispersion = 0.0;
        cfg.inner_voice_config.min_router_gate = 0.0;

        let daemon = NeuroaxisDaemon::start(eng, cfg, Vec::new()).expect("start daemon");
        let client = IpcClient::connect(&sock_path).expect("connect ipc");
        let sub = client.subscribe(true, false, false).expect("subscribe eeg");
        let _ = client
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "traveler walk forest river".to_string(),
            })
            .expect("step utterance");

        let mut saw_inner_voice = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(pkt) = sub.eeg_rx.recv_timeout(Duration::from_millis(50)) {
                if pkt.thought.telemetry.is_inner_voice || pkt.thought.telemetry.is_imagination {
                    saw_inner_voice = true;
                    break;
                }
            }
        }
        drop(sub);
        drop(client);
        let summary = daemon.shutdown().expect("shutdown");
        mock_talker.shutdown();
        let _ = fs::remove_dir_all(&root);

        assert!(saw_inner_voice, "expected async daemon inner-voice worker to inject a guarded inner_voice tick");
        assert_eq!(summary.retention_rollbacks, 0);
    }

    #[test]
    fn parallel_block_media_encoding_matches_serial_and_ingests_audio_folder() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_parallel_media_audio_folder_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let ckpt_dir = root.join("ckpts");
        let media_dir = root.join("media");
        let audio_dir = root.join("audio_folder");
        let sock_path = root.join("neuroaxis.sock");
        fs::create_dir_all(&session_dir).expect("mkdir session");
        fs::create_dir_all(&ckpt_dir).expect("mkdir ckpts");
        fs::create_dir_all(&media_dir).expect("mkdir media");
        fs::create_dir_all(&audio_dir).expect("mkdir audio");

        let device = Device::flex();
        device.seed(123);
        let dim = 32usize;
        let vis_enc = NeuralVisionEncoder::new(dim, &device);
        let aud_enc = NeuralAudioEncoder::new(dim, &device);
        vis_enc
            .save_checkpoint(&ckpt_dir.join(format!("vision_encoder_{dim}d.bpk")))
            .expect("save vis");
        aud_enc
            .save_checkpoint(&ckpt_dir.join(format!("audio_encoder_{dim}d.bpk")))
            .expect("save aud");
        let encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(&ckpt_dir, dim, &device);

        // Create 2 distinct PNG images and verify parallel batch matches serial encoding.
        let mut img_paths = Vec::new();
        for idx in 0..2u8 {
            let mut rgb = vec![0u8; 64 * 64 * 3];
            for y in 0..64 {
                for x in 0..64 {
                    let off = (y * 64 + x) * 3;
                    rgb[off] = ((x as u8).wrapping_mul(3 + idx)).wrapping_add(idx * 40);
                    rgb[off + 1] = ((y as u8).wrapping_mul(2 + idx)).wrapping_add(20);
                    rgb[off + 2] = 100 + idx * 50;
                }
            }
            let p = media_dir.join(format!("img_{idx}.png"));
            RgbImageFrame::new(64, 64, rgb)
                .expect("rgb")
                .save_png(&p)
                .expect("save png");
            img_paths.push(p);
        }
        let vis_specs: Vec<(PathBuf, Option<String>, LanguageTag, bool)> = img_paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), Some(format!("scene {i}")), LanguageTag::en(), false))
            .collect();
        let par_vis = encode_image_block_parallel(&vis_specs, dim, &encoders, 2);
        assert_eq!(par_vis.len(), 2);
        for (i, res) in par_vis.into_iter().enumerate() {
            let f_par = res.expect("par vis");
            let f_ser = encode_image_frame(
                &img_paths[i],
                Some(&format!("scene {i}")),
                &LanguageTag::en(),
                dim,
                &encoders,
            )
            .expect("ser vis");
            let max_diff = f_par
                .embedding
                .iter()
                .zip(f_ser.embedding.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "parallel batched vision encoding diverged from serial by {max_diff}"
            );
        }

        // Create a long 8-second WAV + sibling .txt label in audio_dir and ingest via AudioFolder.
        let sr = 8_000u32;
        let samples: Vec<f32> = (0..(sr as usize * 8))
            .map(|i| {
                let t = i as f32 / sr as f32;
                let freq = if t < 4.0 { 440.0 } else { 880.0 };
                (TAU * freq * t).sin() * 0.6
            })
            .collect();
        let long_wav = audio_dir.join("ocean_waves.wav");
        write_wav_pcm16(&long_wav, &samples, sr).expect("write long wav");
        fs::write(audio_dir.join("ocean_waves.txt"), "ocean surf\n").expect("write txt");

        let ws_cfg = WorkspaceConfig {
            num_slots: 8,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(dim);
        let eng = CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &device), mem, ws_cfg, device);
        let mut cfg = DaemonConfig::for_paths(session_dir, sock_path);
        cfg.checkpoint_dir = Some(ckpt_dir);
        cfg.tick_hz = 40.0;
        cfg.study_block_items = 4;
        cfg.sleep_every_study_items = 1;
        cfg.sleep_ticks = 4;
        cfg.exit_when_queue_empty = true;
        cfg.use_host_fast_path = true;
        cfg.prefetch_workers = 2;

        let jobs = vec![StudyJobSpec {
            job_id: "audio_folder:test".to_string(),
            kind: StudyJobKind::CurriculumStream {
                source: CurriculumSourceKind::AudioFolder {
                    wav_dir: audio_dir,
                    lang: LanguageTag::en(),
                },
            },
            max_items: None,
        }];
        let daemon = NeuroaxisDaemon::start(eng, cfg, jobs).expect("start daemon");
        let summary = daemon.wait_until_stopped().expect("daemon done");
        let _ = fs::remove_dir_all(&root);

        assert_eq!(summary.items_studied_total, 1);
        assert_eq!(summary.completed_jobs, 1);
        assert_eq!(summary.retention_rollbacks, 0);
        assert_eq!(summary.modality_counts.get("audio").copied().unwrap_or(0), 1);
    }

    #[test]
    fn shadow_reader_parallel_shards_merge_safely_with_zero_rollbacks() {
        let device = Device::flex();
        device.seed(456);
        let dim = 32usize;
        let ws_cfg = WorkspaceConfig {
            num_slots: 8,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(dim);
        let mut eng = CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &device), mem, ws_cfg, device)
            .with_sleep_config(SleepConfig {
                idle_trigger_streak: 2,
                sleep_interval_ticks: 2,
                ..Default::default()
            });

        let en = LanguageTag::en();
        let docs = vec![
            (en.clone(), "The forest is a place with river and water.".to_string()),
            (en.clone(), "A forest is a place near river and water.".to_string()),
            (en.clone(), "The traveler walked toward forest and river.".to_string()),
            (en.clone(), "Traveler near forest sees calm water.".to_string()),
        ];

        let summary = shadow_read_text_shards(eng.memory(), &docs, 4);
        assert_eq!(summary.documents_read, 4);
        assert!(
            !summary.candidate_coactivations.is_empty(),
            "expected corroborated co-activations across parallel shards"
        );

        let before_sleeps = eng.sleep_cycles();
        let _thought = merge_shadow_summary_in_sleep(&mut eng, &summary).expect("merge shadow");
        assert!(
            eng.sleep_cycles() > before_sleeps,
            "expected sleep consolidation cycle to complete after shadow merge"
        );
        assert_eq!(eng.retention_rollbacks(), 0);
    }

    #[test]
    fn affective_study_selector_prefers_high_lp_avoids_noisy_tv_and_pauses_on_overload() {
        let mut pending = VecDeque::new();
        let make_job = |id: &str| StudyJobSpec {
            job_id: id.to_string(),
            kind: StudyJobKind::TextFile {
                path: PathBuf::from("dummy.txt"),
                lang: LanguageTag::en(),
            },
            max_items: Some(10),
        };
        pending.push_back(make_job("mastered_boring"));
        pending.push_back(make_job("noisy_tv"));
        pending.push_back(make_job("learnable_science"));

        let mut lp = std::collections::HashMap::new();
        lp.insert("mastered_boring".to_string(), 0.01);
        lp.insert("noisy_tv".to_string(), 0.02);
        lp.insert("learnable_science".to_string(), 0.42);

        let mut pain = std::collections::HashMap::new();
        pain.insert("mastered_boring".to_string(), 0.0);
        pain.insert("noisy_tv".to_string(), 0.85);
        pain.insert("learnable_science".to_string(), 0.05);

        let bored = neuroaxis_core::AffectSnapshot {
            boredom: 0.60,
            ..Default::default()
        };
        assert_eq!(
            select_affective_study_job_index(&pending, &lp, &pain, &bored),
            Some(2),
            "must select high-LP stream over boring mastered and painful Noisy-TV streams"
        );

        let overloaded = neuroaxis_core::AffectSnapshot {
            overload_pain: 0.55,
            pain: 0.55,
            ..Default::default()
        };
        assert_eq!(
            select_affective_study_job_index(&pending, &lp, &pain, &overloaded),
            None,
            "must pause study for recovery under overload pain"
        );
    }

    #[test]
    fn daemon_with_voice_output_starts_and_stops_cleanly() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_daemon_voice_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");

        let dev = burn::prelude::Device::flex();
        let ws_cfg = crate::model::WorkspaceConfig {
            dim: 32,
            ..Default::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &dev);
        let mem = neuroaxis_memory::seed_english_lexicon(ws_cfg.dim);
        let engine = CognitiveEngine::new(model, mem, ws_cfg, dev);

        let mut cfg = DaemonConfig::for_paths(session_dir, sock_path);
        cfg.tick_hz = 100.0;
        cfg.enable_system1 = true;
        cfg.enable_voice_output = true;
        cfg.enable_agent_commands = true;
        cfg.max_epochs = Some(6);
        cfg.exit_when_queue_empty = false;

        let daemon = NeuroaxisDaemon::start(engine, cfg, Vec::new()).expect("start voice daemon");
        let summary = daemon.wait_until_stopped().expect("stop voice daemon");
        let _ = fs::remove_dir_all(&root);
        assert!(summary.final_epoch >= 6);
        assert_eq!(summary.retention_rollbacks, 0);
    }

    #[test]
    fn m68_synthetic_oom_pressure_defers_study_job() {
        let mut pending = VecDeque::new();
        pending.push_back(StudyJobSpec {
            job_id: "job_heavy".to_string(),
            kind: StudyJobKind::TextFile {
                path: PathBuf::from("README.md"),
                lang: LanguageTag::en(),
            },
            max_items: Some(4),
        });
        let lp = std::collections::HashMap::new();
        let pain = std::collections::HashMap::new();

        let mut affect = neuroaxis_core::AffectModule::default();
        let mut snap = affect.step(neuroaxis_core::AffectSignals {
            resource_pressure: 0.0,
            dt_secs: 1.0,
            ..Default::default()
        });
        assert_eq!(
            select_affective_study_job_index(&pending, &lp, &pain, &snap),
            Some(0)
        );

        let pressure = neuroaxis_core::compute_resource_pressure(
            350.0, 15_500.0, 16_384.0, 13_800.0, 14_336.0, 24,
        );
        assert!(pressure > 0.85, "expected high OOM pressure, got {pressure}");
        for _ in 0..80 {
            snap = affect.step(neuroaxis_core::AffectSignals {
                resource_pressure: pressure,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert_eq!(
            select_affective_study_job_index(&pending, &lp, &pain, &snap),
            None,
            "expected heavy study job deferral under sustained OOM pressure: {snap:?}"
        );

        for _ in 0..15 {
            snap = affect.step(neuroaxis_core::AffectSignals {
                resource_pressure: pressure,
                is_sleep: true,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert_eq!(
            select_affective_study_job_index(&pending, &lp, &pain, &snap),
            Some(0),
            "expected study job resumption after recovery sleep: {snap:?}"
        );
    }
}

#[cfg(test)]
mod wiring_tests {
    use super::*;

    #[test]
    fn live_hooks_are_zero_leak_on_idle_runtime() {
        let device = burn::prelude::Device::flex();
        let dim = 64usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &device);
        let mem = AssociativeMemory::new(dim);
        let engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 0.0,
                start_paused: true,
                max_batch_frames: 4,
            },
            Vec::new(),
        )
        .expect("spawn runtime");
        let handle = runtime.handle();
        let before = handle.engine_snapshot().expect("snapshot before");

        // 1. Style consolidation with no pending recasts/halting returns Ok(None) immediately.
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_zero_leak_hooks_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir tmp");
        let style_rep = handle
            .consolidate_style_adapters_in_sleep(
                tmp.clone(),
                tmp.clone(),
                tmp.clone(),
                crate::style_consolidation::SleepStyleConsolidationConfig::default(),
            )
            .expect("style consolidation cmd");
        assert!(style_rep.is_none());

        // 2. Quarantined inner-voice clause imagination frame carries `is_imagination = true`.
        let iv_in = InnerVoiceInputPipeline::new();
        let iv_frame = iv_in.encode_clause_imagination(
            LanguageTag::new("en"),
            "check consistency".to_string(),
            dim,
        );
        match &iv_frame {
            SensoryInput::PerceptualFrame(f) => assert!(f.is_imagination),
            _ => panic!("expected PerceptualFrame"),
        }
        let _ = handle.step_and_wait(iv_frame).expect("step iv frame");

        // 3. Mental sketch at low uncertainty skips cleanly with 0 memory mutations.
        let sketched = handle
            .try_mental_sketch(
                1,
                crate::multimodal_monitor::SketchModality::Visual,
                0.05,
                vec![0.1; dim],
            )
            .expect("try mental sketch");
        assert!(!sketched);

        // 4. High-uncertainty mental sketch with no registered imagination decoder rejects cleanly
        // (never fakes `cycle_cosine: 1.0`).
        let sketched_no_dec = handle
            .try_mental_sketch(
                2,
                crate::multimodal_monitor::SketchModality::Visual,
                0.95,
                vec![0.1; dim],
            )
            .expect("try mental sketch without decoder");
        assert!(!sketched_no_dec);

        let after = handle.engine_snapshot().expect("snapshot after");
        assert_eq!(after.concepts, before.concepts, "0 spurious concept mints");
        assert_eq!(after.episodes, before.episodes, "0 leaked episodes");
        assert_eq!(after.synapses, before.synapses, "0 leaked synapses");

        let _ = fs::remove_dir_all(&tmp);
        let _ = runtime.shutdown();
    }

    #[test]
    fn p1b_daemon_rehearsal_hook_runs_quarantined_with_zero_memory_mutations() {
        use neuroaxis_core::{GroundedActionStep, GroundedAtom, PartOfSpeech, SemanticCategory};
        use neuroaxis_memory::RelationSource;

        let device = burn::prelude::Device::flex();
        let dim = 64usize;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..Default::default()
        };

        // 1. Empty memory: honest no-op, zero dummy 1-step skills fabricated.
        {
            let model = crate::model::WorkspaceModel::new(&ws_cfg, &device);
            let mem = AssociativeMemory::new(dim);
            let engine = CognitiveEngine::new(model, mem, ws_cfg.clone(), device.clone());
            let runtime = CognitiveRuntime::spawn(
                engine,
                RuntimeConfig {
                    tick_hz: 0.0,
                    ..Default::default()
                },
                Vec::new(),
            )
            .expect("spawn empty runtime");
            let rep = runtime
                .handle()
                .rehearse_in_imagination(2)
                .expect("empty rehearse_in_imagination");
            assert_eq!(rep.rollouts_run, 0, "empty memory must not fabricate rollouts");
            assert_eq!(rep.skills_rehearsed, 0, "empty memory must not fabricate dummy skills");
            assert_eq!(rep.memory_mutations, 0);
            let eng = runtime.shutdown().expect("shutdown empty runtime");
            assert_eq!(eng.memory().concept_programs().procedural_skill_count(), 0);
        }

        // 2. Seeded memory with real confirmed 2-hop causal chain + 2 baseline real skills.
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        let cid_a = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("storm".to_string()),
                neuroaxis_core::deterministic_unit_vec(101, dim),
                None,
                1,
            )
            .expect("insert a");
        let cid_b = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("flood".to_string()),
                neuroaxis_core::deterministic_unit_vec(202, dim),
                None,
                1,
            )
            .expect("insert b");
        let cid_c = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                Some("erosion".to_string()),
                neuroaxis_core::deterministic_unit_vec(303, dim),
                None,
                1,
            )
            .expect("insert c");
        mem.learn_relation_with_source(
            cid_a,
            SemanticRelationKind::Causes,
            cid_b,
            0.9,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            cid_b,
            SemanticRelationKind::Causes,
            cid_c,
            0.9,
            1,
            RelationSource::HumanDirect,
        );
        // Seed an episode mentioning `cid_a`.
        mem.store_episodic_trace(
            neuroaxis_core::deterministic_unit_vec(101, dim),
            vec![(cid_a, 1.0)],
            0.0,
            1,
        );
        // Seed 2 real 2-step baseline skills so the R-075 floor permits compiling a rehearsed macro.
        for base in 0..2u32 {
            let p = ConceptId(80_000 + base);
            let x = ConceptId(81_000 + base * 3);
            let y = ConceptId(81_001 + base * 3);
            let z = ConceptId(81_002 + base * 3);
            let compiled = mem.concept_programs_mut().compile_trace_to_skill(
                format!("real_base_{base}"),
                &[
                    GroundedActionStep {
                        action_kind: ConceptId(82_000 + base),
                        args: vec![x, y],
                        pre: vec![GroundedAtom {
                            predicate: p,
                            args: vec![x],
                        }],
                        add: vec![GroundedAtom {
                            predicate: p,
                            args: vec![y],
                        }],
                        del: Vec::new(),
                    },
                    GroundedActionStep {
                        action_kind: ConceptId(82_100 + base),
                        args: vec![y, z],
                        pre: vec![GroundedAtom {
                            predicate: p,
                            args: vec![y],
                        }],
                        add: vec![GroundedAtom {
                            predicate: p,
                            args: vec![z],
                        }],
                        del: Vec::new(),
                    },
                ],
                1,
            );
            assert!(compiled.is_some(), "expected real baseline skill {base} to compile");
        }

        let engine = CognitiveEngine::new(model, mem, ws_cfg, device);
        let runtime = CognitiveRuntime::spawn(
            engine,
            RuntimeConfig {
                tick_hz: 0.0,
                ..Default::default()
            },
            Vec::new(),
        )
        .expect("spawn runtime");
        let handle = runtime.handle();

        let before = handle.engine_snapshot().expect("snapshot before");
        let rep = handle
            .rehearse_in_imagination(2)
            .expect("rehearse_in_imagination");
        assert!(rep.rollouts_run > 0, "expected at least one multi-hop rollout");
        assert!(rep.skills_rehearsed > 0, "expected a rehearsed 2-step macro compiled");
        assert_eq!(rep.memory_mutations, 0, "rehearsal must not mutate memory");

        let after = handle.engine_snapshot().expect("snapshot after");
        assert_eq!(after.concepts, before.concepts, "0 spurious concept mints");
        assert_eq!(after.episodes, before.episodes, "0 leaked episodes");
        assert_eq!(after.synapses, before.synapses, "0 leaked synapses");

        let mut returned = runtime.shutdown().expect("shutdown seeded runtime");
        assert!(
            returned
                .memory()
                .concept_programs()
                .procedural_skills()
                .any(|s| s.rehearsed && s.steps.len() >= 2),
            "expected rehearsed macro with >= 2 steps"
        );

        // Unseen 2-hop task with identical `Causes -> Causes` structural pattern must expand fewer nodes.
        let chain_pred = ConceptId(u32::MAX - 101);
        let chain_edge_pred = ConceptId(u32::MAX - 102);
        let causes_action = ConceptId(u32::MAX - 256 + 1);
        let (x, y, z) = (ConceptId(99_001), ConceptId(99_002), ConceptId(99_003));
        let at = |c: ConceptId| GroundedAtom {
            predicate: chain_pred,
            args: vec![c],
        };
        let edge = |s: ConceptId, t: ConceptId| GroundedAtom {
            predicate: chain_edge_pred,
            args: vec![causes_action, s, t],
        };
        let e_xy = edge(x, y);
        let e_yz = edge(y, z);
        let mut init = std::collections::BTreeSet::new();
        init.insert(at(x));
        init.insert(e_xy.clone());
        init.insert(e_yz.clone());
        let goal = [at(z)];
        let ops = [
            crate::scientist::PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: causes_action,
                    args: vec![x, y],
                    pre: vec![at(x), e_xy],
                    add: vec![at(y)],
                    del: Vec::new(),
                },
            },
            crate::scientist::PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: causes_action,
                    args: vec![y, z],
                    pre: vec![at(y), e_yz],
                    add: vec![at(z)],
                    del: Vec::new(),
                },
            },
        ];
        let without_skill = crate::scientist::plan_symbolic_task(&init, &goal, &ops, None, 64, 0.2, 2);
        let with_skill = crate::scientist::plan_symbolic_task(
            &init,
            &goal,
            &ops,
            Some(returned.memory_mut().concept_programs_mut()),
            64,
            0.2,
            2,
        );
        assert!(without_skill.solved && with_skill.solved);
        assert!(
            with_skill.nodes_expanded < without_skill.nodes_expanded,
            "expected rehearsed macro to prune search depth: with={} vs without={}",
            with_skill.nodes_expanded,
            without_skill.nodes_expanded
        );
    }
}
