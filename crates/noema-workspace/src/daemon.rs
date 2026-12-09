//! Background always-on cognitive daemon (`NoemaDaemon`) hosting `CognitiveRuntime`,
//! persistent study job queues, resumable dataset cursors (`cursors.json`), automated
//! `study -> sleep -> per-domain retention check -> incremental checkpoint` cycles,
//! structured JSONL telemetry (`metrics.jsonl`), and local Unix socket IPC (`M16`).

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use noema_core::{LanguageTag, ModalityId, SensoryFrame, SensoryInput, ThoughtState};
use noema_memory::{IngestionCursorStore, StudyCursor, WalConfig};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::ipc::IpcServer;
use crate::model::WorkspaceError;
use crate::perceptual::{
    AudioSpectrogramPipeline, SensorRawInput, SensorTelemetryPipeline, VisionFileOrFramePipeline,
};
use crate::runtime::{
    CognitiveRuntime, RuntimeConfig, RuntimeEngineSnapshot, RuntimeHandle, RuntimeLoopStats,
};
use crate::soak::read_process_rss_mib;

/// Input specification for one queued autonomous study source in `NoemaDaemon`.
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
        fs::write(&tmp, bytes).map_err(|e| {
            WorkspaceError::Store(format!("failed writing '{}': {e}", tmp.display()))
        })?;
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
    pub quarantined: usize,
    pub retention_rollbacks: u64,
    pub worst_domain_retention: Option<f32>,
    pub worst_domain: Option<String>,
    pub mean_step_ms: f64,
    pub steady_step_ms: f64,
    pub rss_mib: f64,
    pub vram_mib: f64,
    pub active_job: Option<String>,
    pub pending_jobs: usize,
    pub completed_jobs: usize,
    pub items_studied_total: u64,
}

/// Full live status returned to `noema chat --attach`, `noema-inspector --attach`, or IPC tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub engine: RuntimeEngineSnapshot,
    pub loop_stats: RuntimeLoopStats,
    pub rss_mib: f64,
    pub active_job: Option<String>,
    pub pending_jobs: usize,
    pub completed_jobs: usize,
    pub items_studied_total: u64,
    pub connected_subscribers: usize,
    pub session_dir: String,
    pub socket_path: String,
}

/// Configuration for [`NoemaDaemon`].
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
            inter_item_yield_ms: 2,
            wal_config: WalConfig::default(),
        }
    }
}

/// Final telemetry summary returned when [`NoemaDaemon`] stops cleanly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaemonStopSummary {
    pub final_epoch: u64,
    pub sleep_cycles: u64,
    pub items_studied_total: u64,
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
    Ok(DaemonStatus {
        engine,
        loop_stats,
        rss_mib,
        active_job: guard.active_job.clone(),
        pending_jobs: guard.queue.pending.len(),
        completed_jobs: guard.queue.completed_ids.len(),
        items_studied_total: guard.queue.items_studied_total,
        connected_subscribers: subscriber_count.load(Ordering::Relaxed),
        session_dir: guard.cfg.session_dir.display().to_string(),
        socket_path: guard.cfg.socket_path.display().to_string(),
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
        quarantined: status.engine.quarantined,
        retention_rollbacks: status.engine.retention_rollbacks,
        worst_domain_retention: status.engine.worst_domain_retention,
        worst_domain: status.engine.worst_domain.clone(),
        mean_step_ms: status.loop_stats.mean_step_ms,
        steady_step_ms: status.loop_stats.steady_step_ms,
        rss_mib: status.rss_mib,
        vram_mib: status.engine.vram_mib,
        active_job: status.active_job,
        pending_jobs: status.pending_jobs,
        completed_jobs: status.completed_jobs,
        items_studied_total: status.items_studied_total,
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
    let Ok(guard) = shared.lock() else {
        return;
    };
    let _ = guard.queue.save_json(&queue_path(&guard.cfg.session_dir));
    let _ = guard.cursors.save_json(&cursors_path(&guard.cfg.session_dir));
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

/// Persistent always-on cognitive service managing study queues, sleep consolidation,
/// per-domain safety verification, incremental checkpoints, and local IPC.
pub struct NoemaDaemon {
    handle: RuntimeHandle,
    runtime: Option<CognitiveRuntime>,
    ipc_server: Option<IpcServer>,
    scheduler_handle: Option<JoinHandle<()>>,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown_flag: Arc<AtomicBool>,
    subscriber_count: Arc<AtomicUsize>,
    wal_config: WalConfig,
    session_dir: PathBuf,
}

impl NoemaDaemon {
    /// Boots the background `CognitiveRuntime`, local Unix domain socket [`IpcServer`],
    /// and resumable study/sleep/checkpoint scheduler loop.
    pub fn start(
        engine: CognitiveEngine,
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

        let runtime_cfg = RuntimeConfig {
            tick_hz: cfg.tick_hz,
            start_paused: false,
            max_batch_frames: 8,
        };
        let runtime = CognitiveRuntime::spawn(engine, runtime_cfg, Vec::new())?;
        let handle = runtime.handle();
        let concept_dim = handle.engine_snapshot()?.concept_dim.max(1);

        let wal_config = cfg.wal_config;
        let session_dir = cfg.session_dir.clone();
        let socket_path = cfg.socket_path.clone();

        let shared = Arc::new(Mutex::new(DaemonSharedState {
            cfg: cfg.clone(),
            queue,
            cursors,
            active_job: None,
        }));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let subscriber_count = Arc::new(AtomicUsize::new(0));

        let ipc_server = IpcServer::start(
            socket_path,
            handle.clone(),
            Arc::clone(&shared),
            Arc::clone(&shutdown_flag),
            Arc::clone(&subscriber_count),
        )?;

        append_metric_sample(&handle, &shared, &subscriber_count);

        let sched_handle = handle.clone();
        let sched_shared = Arc::clone(&shared);
        let sched_shutdown = Arc::clone(&shutdown_flag);
        let sched_subs = Arc::clone(&subscriber_count);

        let scheduler_handle = std::thread::Builder::new()
            .name("noema-daemon-scheduler".to_string())
            .spawn(move || {
                run_scheduler_loop(
                    cfg,
                    concept_dim,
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
            .unwrap_or_else(|_| self.session_dir.join("noema.sock"))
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
        let (items_studied_total, pending_jobs, completed_jobs) = self
            .shared
            .lock()
            .map(|g| {
                (
                    g.queue.items_studied_total,
                    g.queue.pending.len(),
                    g.queue.completed_ids.len(),
                )
            })
            .unwrap_or((0, 0, 0));

        if let Some(ipc) = self.ipc_server.take() {
            ipc.stop();
        }
        let returned_engine = self.runtime.take().and_then(|rt| rt.shutdown());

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
            pending_jobs,
            completed_jobs,
            retention_rollbacks,
            worst_domain_retention,
            worst_domain,
            wrote_final_checkpoint,
        })
    }
}

impl Drop for NoemaDaemon {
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
    if let Ok(_thought) = handle.trigger_sleep(cfg.sleep_ticks.max(1)) {
        *items_since_sleep = 0;
        *sleeps_since_ckpt = sleeps_since_ckpt.saturating_add(1);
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
        append_metric_sample(handle, shared, subs);
    }
}

fn run_scheduler_loop(
    cfg: DaemonConfig,
    concept_dim: usize,
    handle: RuntimeHandle,
    shared: Arc<Mutex<DaemonSharedState>>,
    shutdown_flag: Arc<AtomicBool>,
    subs: Arc<AtomicUsize>,
) {
    let mut items_since_sleep = 0u64;
    let mut items_since_metrics = 0u64;
    let mut sleeps_since_ckpt = 0u64;
    let mut last_idle_metric = Instant::now();

    while !should_stop(&handle, &shutdown_flag, cfg.max_epochs) {
        let maybe_job = shared
            .lock()
            .ok()
            .and_then(|g| g.queue.pending.front().cloned());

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
                StudyJobKind::TextFile { path, lang } => {
                    match File::open(path) {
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
                                                let res = handle.step_and_wait(
                                                    SensoryInput::Utterance {
                                                        lang: lang.clone(),
                                                        text,
                                                    },
                                                );
                                                if let Ok(thought) = res {
                                                    record_ingested_item(
                                                        &thought,
                                                        &mut cursor,
                                                        &shared,
                                                        &mut items_since_sleep,
                                                        &mut items_since_metrics,
                                                    );
                                                    processed_in_block += 1;
                                                    if cfg.metrics_every_study_items > 0
                                                        && items_since_metrics
                                                            >= cfg.metrics_every_study_items
                                                    {
                                                        items_since_metrics = 0;
                                                        append_metric_sample(
                                                            &handle, &shared, &subs,
                                                        );
                                                    }
                                                    if cfg.sleep_every_study_items > 0
                                                        && items_since_sleep
                                                            >= cfg.sleep_every_study_items
                                                    {
                                                        sleep_checkpoint_and_verify(
                                                            &cfg,
                                                            &handle,
                                                            &shared,
                                                            &subs,
                                                            &mut sleeps_since_ckpt,
                                                            &mut items_since_sleep,
                                                        );
                                                    }
                                                    if cfg.inter_item_yield_ms > 0 {
                                                        std::thread::sleep(Duration::from_millis(
                                                            cfg.inter_item_yield_ms,
                                                        ));
                                                    }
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
                    }
                }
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
                            if let Ok(thought) = handle.step_and_wait(SensoryInput::Utterance {
                                lang: lang.clone(),
                                text,
                            }) {
                                record_ingested_item(
                                    &thought,
                                    &mut cursor,
                                    &shared,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                );
                                processed_in_block += 1;
                                if cfg.metrics_every_study_items > 0
                                    && items_since_metrics >= cfg.metrics_every_study_items
                                {
                                    items_since_metrics = 0;
                                    append_metric_sample(&handle, &shared, &subs);
                                }
                                if cfg.sleep_every_study_items > 0
                                    && items_since_sleep >= cfg.sleep_every_study_items
                                {
                                    sleep_checkpoint_and_verify(
                                        &cfg,
                                        &handle,
                                        &shared,
                                        &subs,
                                        &mut sleeps_since_ckpt,
                                        &mut items_since_sleep,
                                    );
                                }
                                if cfg.inter_item_yield_ms > 0 {
                                    std::thread::sleep(Duration::from_millis(
                                        cfg.inter_item_yield_ms,
                                    ));
                                }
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
                    match encode_image_frame(path, caption.as_deref(), lang, concept_dim) {
                        Ok(frame) => {
                            if let Ok(thought) =
                                handle.step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                record_ingested_item(
                                    &thought,
                                    &mut cursor,
                                    &shared,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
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
                    match encode_audio_frame(path, label.as_deref(), lang, concept_dim) {
                        Ok(frame) => {
                            if let Ok(thought) =
                                handle.step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                record_ingested_item(
                                    &thought,
                                    &mut cursor,
                                    &shared,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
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
                                handle.step_and_wait(SensoryInput::PerceptualFrame(frame))
                            {
                                cursor.record_index = cursor.record_index.saturating_add(1);
                                record_ingested_item(
                                    &thought,
                                    &mut cursor,
                                    &shared,
                                    &mut items_since_sleep,
                                    &mut items_since_metrics,
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("[daemon] telemetry study error '{}': {e}", path.display());
                        }
                    }
                    job_done = true;
                }
            }
        }

        if job_done {
            cursor.completed = true;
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
        }
    }
}

fn record_ingested_item(
    thought: &ThoughtState,
    cursor: &mut StudyCursor,
    shared: &Arc<Mutex<DaemonSharedState>>,
    items_since_sleep: &mut u64,
    items_since_metrics: &mut u64,
) {
    cursor.items_ingested = cursor.items_ingested.saturating_add(1);
    cursor.last_epoch = thought.epoch;
    *items_since_sleep = items_since_sleep.saturating_add(1);
    *items_since_metrics = items_since_metrics.saturating_add(1);
    if let Ok(mut guard) = shared.lock() {
        guard.queue.items_studied_total = guard.queue.items_studied_total.saturating_add(1);
        guard.cursors.update(cursor.clone());
    }
}

fn encode_image_frame(
    path: &Path,
    caption: Option<&str>,
    lang: &LanguageTag,
    dim: usize,
) -> Result<SensoryFrame, WorkspaceError> {
    let mut frame = VisionFileOrFramePipeline::new().encode_file(path, dim)?;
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
) -> Result<SensoryFrame, WorkspaceError> {
    let mut frame = AudioSpectrogramPipeline::new().encode_wav_file(path, dim)?;
    frame.text = label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (lang.clone(), s.to_string()));
    Ok(frame)
}
