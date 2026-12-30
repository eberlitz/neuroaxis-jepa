//! Zero-GPU HTTP/1.1 + Server-Sent Events (SSE) Web Thinking-Flow Cockpit (`M35`, `D-015`).
//!
//! Attaches to a running `neuroaxis daemon` over its existing local Unix domain socket IPC
//! (`IpcClient` / `IpcSubscription`) with **`0.0 MiB` extra GPU VRAM**, streaming live
//! thinking-flow telemetry (System 1 vs. System 2 ticks/NMIs, Pain/Joy/Overload homeostasis,
//! stereo L/R spatial audio & focus cues, active concepts, recalled associations, concept graph,
//! OutputRouter gates, policy `G(pi)`, and interactive EN/PT chat + concept inspection) to any
//! local or remote web browser, with graceful disk-backed offline fallback when the daemon is not
//! running.

use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use neuroaxis_core::AudioSpatialTelemetry;
use neuroaxis_core::{
    AffectSnapshot, CognitiveAction, EegPacket, LanguageTag, RuntimeMemoryStats,
    S1TelemetrySnapshot, SensoryInput,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::daemon::{DaemonMetricSample, DaemonStatus, read_metrics_history};
use crate::ipc::IpcClient;
use crate::model::WorkspaceError;
use crate::reasoning::CognitiveGoal;
use crate::soak::read_process_rss_mib;

const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024;
const MAX_CONCURRENT_HTTP_CLIENTS: usize = 32;
const SSE_CLIENT_QUEUE_CAP: usize = 64;

/// Configuration for [`WebCockpitHandle`].
#[derive(Debug, Clone)]
pub struct WebCockpitConfig {
    /// TCP bind address (e.g. `"127.0.0.1:7878"` or `"127.0.0.1:0"` for ephemeral port).
    pub bind_addr: String,
    /// Path to `neuroaxis daemon`'s local Unix domain socket (`neuroaxis.sock`).
    pub socket_path: PathBuf,
    /// Session directory for offline `metrics.jsonl` fallback when daemon is unreachable.
    pub session_dir: PathBuf,
    /// Maximum number of recent [`ThinkingFlowEvent`] snapshots retained in memory.
    pub history_capacity: usize,
}

impl Default for WebCockpitConfig {
    fn default() -> Self {
        let session_dir = PathBuf::from("data/sessions/live");
        let socket_path = session_dir.join("neuroaxis.sock");
        Self {
            bind_addr: "127.0.0.1:7878".to_string(),
            socket_path,
            session_dir,
            history_capacity: 120,
        }
    }
}

/// Compact concept node for inline SVG graph rendering in the cockpit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CockpitGraphNode {
    pub id: u32,
    pub label: String,
    pub category: String,
    pub weight: f32,
    pub is_active: bool,
    pub relations: Vec<String>,
}

/// Compact edge connecting two concepts in the cockpit reasoning/association graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CockpitGraphEdge {
    pub from: u32,
    pub to: u32,
    pub weight: f32,
    pub kind: String,
}

/// Compact per-epoch thinking-flow snapshot streamed over SSE (`/events`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThinkingFlowEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub epoch: u64,
    pub step_latency_ms: f64,
    pub is_idle: bool,
    pub is_inner_voice: bool,
    #[serde(default)]
    pub is_imagination: bool,
    pub sleep_cycles: u64,
    pub input_summary: String,
    pub speech_text: Option<String>,
    pub workspace_energy: f32,
    pub slot_energies: Vec<f32>,
    pub prediction_surprise: f32,
    pub free_energy: f32,
    pub epistemic_dispersion: f32,
    #[serde(default)]
    pub aleatoric_spread: f32,
    pub affect: AffectSnapshot,
    pub s1_snapshot: S1TelemetrySnapshot,
    pub audio_spatial: AudioSpatialTelemetry,
    pub active_concepts: Vec<(u32, String, f32)>,
    pub recalled_associations: Vec<(u32, String, f32)>,
    pub router_gates: Vec<(String, f32)>,
    pub policy_probs: Vec<(String, f32)>,
    pub graph_nodes: Vec<CockpitGraphNode>,
    pub graph_edges: Vec<CockpitGraphEdge>,
    pub actions: Vec<String>,
    pub memory_stats: RuntimeMemoryStats,
    /// Optional explicit, ToM-unfolded `ThoughtIR` for live inspection (`M125-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_ir: Option<neuroaxis_core::ThoughtIR>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_ir_sexpr: Option<String>,
}

/// Live GPU VRAM and CPU RAM telemetry surfaced in the cockpit header & memory card.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResourceMemoryTelemetry {
    pub daemon_vram_mib: Option<f64>,
    pub daemon_rss_mib: Option<f64>,
    pub cockpit_rss_mib: f64,
    pub gpu_vram_used_mib: Option<f64>,
    pub gpu_vram_total_mib: Option<f64>,
    pub sys_ram_used_mib: Option<f64>,
    pub sys_ram_total_mib: Option<f64>,
}

/// JSON response payload for `GET /api/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CockpitSnapshot {
    pub daemon_connected: bool,
    pub socket_path: String,
    pub session_dir: String,
    pub sse_clients: usize,
    pub extra_gpu_vram_mib: f32,
    #[serde(default)]
    pub resources: ResourceMemoryTelemetry,
    #[serde(default)]
    pub active_goals: Vec<CognitiveGoal>,
    pub daemon_status: Option<DaemonStatus>,
    pub latest_event: Option<ThinkingFlowEvent>,
    pub recent_history: Vec<ThinkingFlowEvent>,
    pub offline_metrics_tail: Vec<DaemonMetricSample>,
}

/// Parsed HTTP/1.1 request produced by [`parse_http_request`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpRequest {
    pub method: String,
    pub path: String,
    pub query: HashMap<String, String>,
    pub body: String,
}

#[derive(Debug, Deserialize)]
struct ChatApiRequest {
    text: String,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    paragraph: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ControlApiRequest {
    action: String,
    #[serde(default)]
    ticks: Option<usize>,
}

struct SseSubscriber {
    id: u64,
    tx: mpsc::SyncSender<String>,
}

struct CockpitSharedState {
    daemon_connected: AtomicBool,
    next_seq: AtomicU64,
    next_sub_id: AtomicU64,
    active_http_clients: AtomicUsize,
    history_capacity: usize,
    history: Mutex<VecDeque<ThinkingFlowEvent>>,
    s1_snapshot: Mutex<S1TelemetrySnapshot>,
    audio_spatial: Mutex<AudioSpatialTelemetry>,
    active_goals: Mutex<Vec<CognitiveGoal>>,
    sse_subs: Mutex<Vec<SseSubscriber>>,
}

impl CockpitSharedState {
    fn new(history_capacity: usize) -> Self {
        Self {
            daemon_connected: AtomicBool::new(false),
            next_seq: AtomicU64::new(1),
            next_sub_id: AtomicU64::new(1),
            active_http_clients: AtomicUsize::new(0),
            history_capacity: history_capacity.max(16),
            history: Mutex::new(VecDeque::with_capacity(history_capacity.max(16))),
            s1_snapshot: Mutex::new(S1TelemetrySnapshot::default()),
            audio_spatial: Mutex::new(AudioSpatialTelemetry::default()),
            active_goals: Mutex::new(Vec::new()),
            sse_subs: Mutex::new(Vec::new()),
        }
    }

    fn publish_event(&self, mut ev: ThinkingFlowEvent) {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        ev.seq = seq;
        if let Ok(mut hist) = self.history.lock() {
            if hist.len() >= self.history_capacity {
                hist.pop_front();
            }
            hist.push_back(ev.clone());
        }
        if let Ok(payload) = serde_json::to_string(&ev) {
            let frame = format_sse_frame("thought", &payload);
            if let Ok(mut subs) = self.sse_subs.lock() {
                subs.retain(|sub| match sub.tx.try_send(frame.clone()) {
                    Ok(()) => true,
                    Err(mpsc::TrySendError::Full(_)) => true, // drop frame, never stall daemon
                    Err(mpsc::TrySendError::Disconnected(_)) => false,
                });
            }
        }
    }

    fn latest_event(&self) -> Option<ThinkingFlowEvent> {
        self.history
            .lock()
            .ok()
            .and_then(|h| h.back().cloned())
    }

    fn recent_history(&self, limit: usize) -> Vec<ThinkingFlowEvent> {
        let Ok(hist) = self.history.lock() else {
            return Vec::new();
        };
        let n = hist.len();
        let skip = n.saturating_sub(limit);
        hist.iter().skip(skip).cloned().collect()
    }

    fn sse_client_count(&self) -> usize {
        self.sse_subs.lock().map(|s| s.len()).unwrap_or(0)
    }
}

/// Live handle to a running zero-GPU [`WebCockpitHandle`] HTTP/SSE server and IPC bridge.
pub struct WebCockpitHandle {
    cfg: WebCockpitConfig,
    local_addr: SocketAddr,
    shared: Arc<CockpitSharedState>,
    stop: Arc<AtomicBool>,
    ipc_thread: Option<JoinHandle<()>>,
    http_thread: Option<JoinHandle<()>>,
}

impl WebCockpitHandle {
    /// Starts the pure-Rust zero-GPU HTTP/1.1 + SSE cockpit server and Unix IPC bridge thread.
    pub fn start(cfg: WebCockpitConfig) -> Result<Self, WorkspaceError> {
        let listener = TcpListener::bind(&cfg.bind_addr).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed binding web cockpit on '{}': {e}",
                cfg.bind_addr
            ))
        })?;
        let local_addr = listener.local_addr().map_err(|e| {
            WorkspaceError::Store(format!("failed reading cockpit local_addr: {e}"))
        })?;
        listener.set_nonblocking(true).map_err(|e| {
            WorkspaceError::Store(format!("failed setting cockpit listener nonblocking: {e}"))
        })?;

        let shared = Arc::new(CockpitSharedState::new(cfg.history_capacity));
        let stop = Arc::new(AtomicBool::new(false));

        let ipc_shared = Arc::clone(&shared);
        let ipc_stop = Arc::clone(&stop);
        let ipc_sock = cfg.socket_path.clone();
        let ipc_thread = thread::Builder::new()
            .name("neuroaxis-cockpit-ipc".to_string())
            .spawn(move || run_ipc_bridge_loop(ipc_sock, ipc_shared, ipc_stop))
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!("failed spawning cockpit IPC thread: {e}"))
            })?;

        let http_shared = Arc::clone(&shared);
        let http_stop = Arc::clone(&stop);
        let http_cfg = cfg.clone();
        let http_thread = thread::Builder::new()
            .name("neuroaxis-cockpit-http".to_string())
            .spawn(move || run_http_accept_loop(listener, http_cfg, http_shared, http_stop))
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!("failed spawning cockpit HTTP thread: {e}"))
            })?;

        Ok(Self {
            cfg,
            local_addr,
            shared,
            stop,
            ipc_thread: Some(ipc_thread),
            http_thread: Some(http_thread),
        })
    }

    /// Returns the bound TCP socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the clickable HTTP URL for this cockpit instance.
    pub fn url(&self) -> String {
        format!("http://{}", self.local_addr)
    }

    /// Returns the target Unix socket path configured for this cockpit.
    pub fn socket_path(&self) -> &PathBuf {
        &self.cfg.socket_path
    }

    /// Returns `true` when the IPC bridge is currently subscribed to a live `neuroaxis daemon`.
    pub fn daemon_connected(&self) -> bool {
        self.shared.daemon_connected.load(Ordering::Relaxed)
    }

    /// Updates the System 1 / Arbitrator telemetry snapshot surfaced in subsequent events & status.
    pub fn push_s1_snapshot(&self, snap: S1TelemetrySnapshot) {
        if let Ok(mut guard) = self.shared.s1_snapshot.lock() {
            *guard = snap.clone();
        }
        if let Some(mut latest) = self.shared.latest_event() {
            latest.s1_snapshot = snap;
            self.shared.publish_event(latest);
        }
    }

    /// Updates the stereo/mono audio spatial & focus telemetry surfaced in subsequent events.
    pub fn push_audio_spatial(&self, audio: AudioSpatialTelemetry) {
        if let Ok(mut guard) = self.shared.audio_spatial.lock() {
            *guard = audio.clone();
        }
        if let Some(mut latest) = self.shared.latest_event() {
            latest.audio_spatial = audio;
            self.shared.publish_event(latest);
        }
    }

    /// Injects a [`ThinkingFlowEvent`] directly into the ring buffer and all live SSE streams.
    pub fn push_synthetic_event(&self, ev: ThinkingFlowEvent) {
        self.shared.publish_event(ev);
    }

    /// Stops all background threads cleanly.
    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.http_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.ipc_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for WebCockpitHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn read_sysfs_gpu_vram_mib() -> Option<(f64, f64)> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut cards: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("card") && !n.contains('-'))
        })
        .collect();
    cards.sort();
    for card in cards {
        let dev = card.join("device");
        let used_raw = std::fs::read_to_string(dev.join("mem_info_vram_used")).ok();
        let total_raw = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok();
        if let (Some(u), Some(t)) = (used_raw, total_raw) {
            if let (Ok(ub), Ok(tb)) = (u.trim().parse::<u64>(), t.trim().parse::<u64>()) {
                if tb > 0 {
                    let mib = 1024.0 * 1024.0;
                    return Some((ub as f64 / mib, tb as f64 / mib));
                }
            }
        }
    }
    None
}

fn read_proc_meminfo_mib() -> Option<(f64, f64)> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
        if total_kb.is_some() && avail_kb.is_some() {
            break;
        }
    }
    let total = total_kb?;
    let avail = avail_kb?;
    let used = total.saturating_sub(avail);
    Some((used as f64 / 1024.0, total as f64 / 1024.0))
}

fn collect_resource_telemetry(
    daemon_status: Option<&DaemonStatus>,
    offline_tail: &[DaemonMetricSample],
) -> ResourceMemoryTelemetry {
    let daemon_vram_mib = daemon_status
        .map(|s| s.engine.vram_mib)
        .or_else(|| offline_tail.last().map(|m| m.vram_mib));
    let daemon_rss_mib = daemon_status
        .map(|s| s.rss_mib)
        .or_else(|| offline_tail.last().map(|m| m.rss_mib));
    let (gpu_vram_used_mib, gpu_vram_total_mib) = match read_sysfs_gpu_vram_mib() {
        Some((u, t)) => (Some(u), Some(t)),
        None => (None, None),
    };
    let (sys_ram_used_mib, sys_ram_total_mib) = match read_proc_meminfo_mib() {
        Some((u, t)) => (Some(u), Some(t)),
        None => (None, None),
    };
    ResourceMemoryTelemetry {
        daemon_vram_mib,
        daemon_rss_mib,
        cockpit_rss_mib: read_process_rss_mib(),
        gpu_vram_used_mib,
        gpu_vram_total_mib,
        sys_ram_used_mib,
        sys_ram_total_mib,
    }
}

/// Formats one Server-Sent Events (`text/event-stream`) message, prefixing every line with `data:`.
pub fn format_sse_frame(event_name: &str, payload: &str) -> String {
    let clean_event: String = event_name
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .collect();
    let mut out = String::with_capacity(payload.len() + clean_event.len() + 24);
    if !clean_event.is_empty() {
        out.push_str("event: ");
        out.push_str(&clean_event);
        out.push('\n');
    }
    if payload.is_empty() {
        out.push_str("data: \n");
    } else {
        for line in payload.split('\n') {
            let stripped = line.strip_suffix('\r').unwrap_or(line);
            out.push_str("data: ");
            out.push_str(stripped);
            out.push('\n');
        }
    }
    out.push('\n');
    out
}

/// Decodes `%XX` and `+` URL query escapes safely without panicking on truncated escapes.
pub fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let h1 = (bytes[i + 1] as char).to_digit(16);
                let h2 = (bytes[i + 2] as char).to_digit(16);
                if let (Some(a), Some(b)) = (h1, h2) {
                    out.push(((a << 4) | b) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parses a single bounded HTTP/1.1 request from `stream`.
pub fn parse_http_request<R: Read>(reader: &mut R) -> Result<ParsedHttpRequest, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let mut header_end: Option<usize> = None;

    while header_end.is_none() {
        match reader.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return Err("empty_request".to_string());
                }
                break;
            }
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_header_end(&buf) {
                    header_end = Some(pos);
                    break;
                }
                if buf.len() > MAX_HTTP_HEADER_BYTES {
                    return Err("http_headers_too_large".to_string());
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("http_read_error: {e}")),
        }
    }

    let hdr_end = header_end.ok_or_else(|| "malformed_http_headers".to_string())?;
    let header_str = std::str::from_utf8(&buf[..hdr_end])
        .map_err(|_| "non_utf8_http_headers".to_string())?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| "missing_request_line".to_string())?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "missing_http_method".to_string())?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| "missing_http_target".to_string())?;

    let mut content_length: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid_content_length".to_string())?;
                if content_length > MAX_HTTP_BODY_BYTES {
                    return Err("http_body_too_large".to_string());
                }
            }
        }
    }

    let body_start = hdr_end + 4;
    let mut body_bytes = if body_start <= buf.len() {
        buf[body_start..].to_vec()
    } else {
        Vec::new()
    };
    while body_bytes.len() < content_length {
        let remaining = content_length - body_bytes.len();
        let to_read = remaining.min(chunk.len());
        match reader.read(&mut chunk[..to_read]) {
            Ok(0) => break,
            Ok(n) => body_bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("http_body_read_error: {e}")),
        }
    }
    body_bytes.truncate(content_length);

    let (raw_path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target, None),
    };
    let path = percent_decode(raw_path);
    let mut query = HashMap::new();
    if let Some(qs) = raw_query {
        for pair in qs.split('&') {
            if pair.is_empty() {
                continue;
            }
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(percent_decode(k), percent_decode(v));
            } else {
                query.insert(percent_decode(pair), String::new());
            }
        }
    }

    let body = String::from_utf8(body_bytes).map_err(|_| "non_utf8_http_body".to_string())?;
    Ok(ParsedHttpRequest {
        method,
        path,
        query,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn summarize_action(a: &CognitiveAction) -> String {
    match a {
        CognitiveAction::InduceConcept {
            surface, category, ..
        } => format!("InduceConcept('{surface}' as {category:?})"),
        CognitiveAction::LearnRelation {
            subject_surface,
            relation,
            target_surface,
            ..
        } => format!("LearnRelation({subject_surface} --[{relation:?}]--> {target_surface})"),
        CognitiveAction::BindLexeme {
            surface, lang, ..
        } => format!("BindLexeme('{surface}' [{lang}])"),
        CognitiveAction::UnifyConcepts {
            keep, absorbed, ..
        } => format!("UnifyConcepts({absorbed} -> {keep})"),
        CognitiveAction::ConsolidateSleep {
            replayed_episodes,
            synapses_pruned,
            ..
        } => format!("ConsolidateSleep(replayed={replayed_episodes}, pruned={synapses_pruned})"),
        CognitiveAction::SleepRetentionCheck {
            passed,
            rolled_back,
            recall_retention,
            worst_domain_retention,
            worst_domain,
            ..
        } => {
            let dom = worst_domain.as_deref().unwrap_or("all");
            format!(
                "SleepRetentionCheck(passed={passed}, rb={rolled_back}, recall={recall_retention:.2}, worst={dom}:{worst_domain_retention:.2})"
            )
        }
        CognitiveAction::PruneQuarantine {
            expired_count,
            promoted_count,
            remaining_quarantined,
        } => format!(
            "PruneQuarantine(expired={expired_count}, promoted={promoted_count}, rem={remaining_quarantined})"
        ),
        CognitiveAction::ConsolidateNeuralWeights {
            jepa_windows,
            policy_samples,
            ..
        } => format!(
            "ConsolidateNeuralWeights(jepa_win={jepa_windows}, policy={policy_samples})"
        ),
        CognitiveAction::EmitConceptualResponse { summary, .. } => {
            format!("EmitConceptualResponse(\"{summary}\")")
        }
        CognitiveAction::ReviseBelief {
            surface,
            old_category,
            new_category,
            reason,
            ..
        } => format!("ReviseBelief('{surface}': {old_category:?} -> {new_category:?} via {reason})"),
        CognitiveAction::AskQuestion { question, .. } => format!("AskQuestion(\"{question}\")"),
        CognitiveAction::InvokeTool {
            program,
            allowed,
            expected_free_energy,
            ..
        } => format!("InvokeTool('{program}', allowed={allowed}, G={expected_free_energy:.2})"),
        CognitiveAction::EmitMotorReflex {
            concept_id,
            expert_id,
            latency_us,
            ..
        } => format!("EmitMotorReflex({concept_id}, '{expert_id}', {latency_us}us)"),
        other => format!("{other:?}"),
    }
}

/// Converts a live [`EegPacket`] (plus optional speech, S1, and spatial audio snapshots) into a
/// compact [`ThinkingFlowEvent`] for SSE streaming.
pub fn thinking_flow_event_from_eeg(
    seq: u64,
    pkt: &EegPacket,
    speech_text: Option<String>,
    s1: &S1TelemetrySnapshot,
    audio: &AudioSpatialTelemetry,
) -> ThinkingFlowEvent {
    let thought = &pkt.thought;
    let tel = &thought.telemetry;

    let active_concepts = tel
        .active_concepts
        .iter()
        .take(8)
        .map(|(cid, lbl, w)| (cid.0, lbl.clone(), *w))
        .collect();
    let recalled_associations = tel
        .recalled_associations
        .iter()
        .take(8)
        .map(|(cid, lbl, w)| (cid.0, lbl.clone(), *w))
        .collect();
    let router_gates = tel
        .router_gates
        .iter()
        .map(|(ch, p)| (format!("{ch:?}"), *p))
        .collect();
    let policy_probs = tel
        .policy_probs
        .iter()
        .map(|(act, p)| (format!("{act:?}"), *p))
        .collect();
    let graph_nodes = pkt
        .graph
        .nodes
        .iter()
        .take(16)
        .map(|n| CockpitGraphNode {
            id: n.id.0,
            label: n.label.clone(),
            category: n.category_display.clone(),
            weight: n.weight,
            is_active: n.is_active,
            relations: n.relations.clone(),
        })
        .collect();
    let graph_edges = pkt
        .graph
        .edges
        .iter()
        .take(32)
        .map(|e| CockpitGraphEdge {
            from: e.from.0,
            to: e.to.0,
            weight: e.weight,
            kind: if e.is_hypernym {
                "hypernym".to_string()
            } else {
                "hebbian".to_string()
            },
        })
        .collect();
    let actions = tel.actions.iter().take(8).map(summarize_action).collect();

    ThinkingFlowEvent {
        seq,
        timestamp_ms: now_unix_ms(),
        epoch: thought.epoch,
        step_latency_ms: thought.step_latency_ms,
        is_idle: thought.is_idle,
        is_inner_voice: tel.is_inner_voice,
        is_imagination: tel.is_imagination,
        sleep_cycles: thought.sleep_cycles,
        input_summary: tel.input_summary.clone(),
        speech_text,
        workspace_energy: tel.workspace_energy,
        slot_energies: tel.slot_energies.clone(),
        prediction_surprise: tel.prediction_surprise,
        free_energy: tel.free_energy,
        epistemic_dispersion: tel.epistemic_dispersion,
        aleatoric_spread: tel.aleatoric_spread,
        affect: tel.affect,
        s1_snapshot: s1.clone(),
        audio_spatial: audio.clone(),
        active_concepts,
        recalled_associations,
        router_gates,
        policy_probs,
        graph_nodes,
        graph_edges,
        actions,
        memory_stats: thought.memory_stats.clone(),
        thought_ir: tel.thought_ir.clone(),
        thought_ir_sexpr: tel.thought_ir.as_ref().map(|ir| ir.to_sexpr()),
    }
}

fn run_ipc_bridge_loop(
    socket_path: PathBuf,
    shared: Arc<CockpitSharedState>,
    stop: Arc<AtomicBool>,
) {
    while !stop.load(Ordering::Relaxed) {
        let Ok(client) = IpcClient::connect(&socket_path) else {
            shared.daemon_connected.store(false, Ordering::Relaxed);
            sleep_interruptible(&stop, Duration::from_millis(250));
            continue;
        };
        let Ok(sub) = client.subscribe(true, true, true) else {
            shared.daemon_connected.store(false, Ordering::Relaxed);
            sleep_interruptible(&stop, Duration::from_millis(250));
            continue;
        };
        shared.daemon_connected.store(true, Ordering::Relaxed);

        let mut last_speech: Option<String> = None;
        let mut last_status_sync = Instant::now() - Duration::from_secs(2);
        while !stop.load(Ordering::Relaxed) {
            if last_status_sync.elapsed() >= Duration::from_secs(1) {
                if let Ok(st) = client.status() {
                    if st.s1_snapshot.s1_ticks > 0 {
                        if let Ok(mut g) = shared.s1_snapshot.lock() {
                            *g = st.s1_snapshot;
                        }
                    }
                    if st.audio_spatial.is_stereo || st.audio_spatial.focus_active {
                        if let Ok(mut g) = shared.audio_spatial.lock() {
                            *g = st.audio_spatial;
                        }
                    }
                    if let Ok(mut g) = shared.active_goals.lock() {
                        *g = st.active_goals;
                    }
                }
                last_status_sync = Instant::now();
            }
            while let Ok(sp) = sub.speech_rx.try_recv() {
                last_speech = Some(sp.text);
            }
            while sub.motor_rx.try_recv().is_ok() {}

            match sub.eeg_rx.recv_timeout(Duration::from_millis(60)) {
                Ok(pkt) => {
                    while let Ok(sp) = sub.speech_rx.try_recv() {
                        last_speech = Some(sp.text);
                    }
                    let s1 = shared
                        .s1_snapshot
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let audio = shared
                        .audio_spatial
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    let ev = thinking_flow_event_from_eeg(0, &pkt, last_speech.take(), &s1, &audio);
                    shared.publish_event(ev);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Periodically check daemon liveness when idle.
                    if !socket_path.exists() {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        shared.daemon_connected.store(false, Ordering::Relaxed);
        sleep_interruptible(&stop, Duration::from_millis(150));
    }
}

fn sleep_interruptible(stop: &AtomicBool, total: Duration) {
    let start = Instant::now();
    while !stop.load(Ordering::Relaxed) && start.elapsed() < total {
        thread::sleep(Duration::from_millis(20));
    }
}

fn run_http_accept_loop(
    listener: TcpListener,
    cfg: WebCockpitConfig,
    shared: Arc<CockpitSharedState>,
    stop: Arc<AtomicBool>,
) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let prev = shared.active_http_clients.fetch_add(1, Ordering::Relaxed);
                if prev >= MAX_CONCURRENT_HTTP_CLIENTS {
                    shared.active_http_clients.fetch_sub(1, Ordering::Relaxed);
                    let mut s = stream;
                    let _ = write_http_response(
                        &mut s,
                        503,
                        "Service Unavailable",
                        "application/json",
                        r#"{"error":"too_many_clients"}"#,
                    );
                    continue;
                }
                let cfg_c = cfg.clone();
                let shared_c = Arc::clone(&shared);
                let stop_c = Arc::clone(&stop);
                let _ = thread::Builder::new()
                    .name("neuroaxis-cockpit-conn".to_string())
                    .spawn(move || {
                        handle_http_connection(stream, &cfg_c, &shared_c, &stop_c);
                        shared_c.active_http_clients.fetch_sub(1, Ordering::Relaxed);
                    });
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(15));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn handle_http_connection(
    mut stream: TcpStream,
    cfg: &WebCockpitConfig,
    shared: &Arc<CockpitSharedState>,
    stop: &Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let req = match parse_http_request(&mut stream) {
        Ok(r) => r,
        Err(reason) => {
            let body = json!({ "error": reason }).to_string();
            let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
            return;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = write_http_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                COCKPIT_HTML,
            );
        }
        ("GET", "/api/status") => {
            let (daemon_status, connected_live) = match IpcClient::connect(&cfg.socket_path)
                .and_then(|c| c.status())
            {
                Ok(st) => {
                    shared.daemon_connected.store(true, Ordering::Relaxed);
                    if st.s1_snapshot.s1_ticks > 0 {
                        if let Ok(mut g) = shared.s1_snapshot.lock() {
                            if g.s1_ticks == 0 || g.active_skill == st.s1_snapshot.active_skill {
                                *g = st.s1_snapshot.clone();
                            }
                        }
                    }
                    if st.audio_spatial.is_stereo || st.audio_spatial.focus_active {
                        if let Ok(mut g) = shared.audio_spatial.lock() {
                            *g = st.audio_spatial.clone();
                        }
                    }
                    if let Ok(mut g) = shared.active_goals.lock() {
                        *g = st.active_goals.clone();
                    }
                    (Some(st), true)
                }
                Err(_) => {
                    if !cfg.socket_path.exists() {
                        shared.daemon_connected.store(false, Ordering::Relaxed);
                    }
                    (None, shared.daemon_connected.load(Ordering::Relaxed))
                }
            };
            let offline_metrics_tail = if daemon_status.is_none() {
                read_metrics_history(&cfg.session_dir, 40).unwrap_or_default()
            } else {
                Vec::new()
            };
            let resources = collect_resource_telemetry(daemon_status.as_ref(), &offline_metrics_tail);
            let active_goals = shared
                .active_goals
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let snap = CockpitSnapshot {
                daemon_connected: connected_live,
                socket_path: cfg.socket_path.display().to_string(),
                session_dir: cfg.session_dir.display().to_string(),
                sse_clients: shared.sse_client_count(),
                extra_gpu_vram_mib: 0.0,
                resources,
                active_goals,
                daemon_status,
                latest_event: shared.latest_event(),
                recent_history: shared.recent_history(60),
                offline_metrics_tail,
            };
            let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_string());
            let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
        }
        ("GET", "/api/metrics") => {
            let max_samples = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(60)
                .clamp(1, 500);
            let samples = IpcClient::connect(&cfg.socket_path)
                .and_then(|c| c.read_metrics_history(max_samples))
                .or_else(|_| read_metrics_history(&cfg.session_dir, max_samples))
                .unwrap_or_default();
            let body = serde_json::to_string(&samples).unwrap_or_else(|_| "[]".to_string());
            let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
        }
        ("GET", "/api/inspect") => {
            let word = req
                .query
                .get("word")
                .map(|s| s.trim())
                .unwrap_or("");
            if word.is_empty() {
                let body = json!({ "error": "missing_word_query_param" }).to_string();
                let _ =
                    write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                return;
            }
            match IpcClient::connect(&cfg.socket_path).and_then(|c| c.inspect_word(word)) {
                Ok(insp) => {
                    let body = json!({ "word": word, "inspection": insp }).to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(e) => {
                    let body = json!({ "error": format!("daemon_unavailable: {e}") }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "application/json",
                        &body,
                    );
                }
            }
        }
        ("POST", "/api/chat") => {
            let parsed: ChatApiRequest = match serde_json::from_str(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let body = json!({ "error": format!("invalid_chat_json: {e}") }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &body,
                    );
                    return;
                }
            };
            let text = parsed.text.trim().to_string();
            if text.is_empty() {
                let body = json!({ "error": "empty_chat_text" }).to_string();
                let _ =
                    write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                return;
            }
            let lang = match parsed.lang.as_deref().map(str::trim) {
                Some("pt") => LanguageTag::pt(),
                Some(other) if !other.is_empty() => LanguageTag::new(other),
                _ => LanguageTag::en(),
            };
            let use_paragraph = parsed.paragraph.unwrap_or(true);
            let step_res = IpcClient::connect(&cfg.socket_path).and_then(|c| {
                let thought = if use_paragraph {
                    c.step_paragraph_and_wait(lang.clone(), text.clone())?
                } else {
                    c.step_and_wait(SensoryInput::Utterance {
                        lang: lang.clone(),
                        text: text.clone(),
                    })?
                };
                let voc = c.latest_vocoder_output().ok().flatten();
                Ok((thought, voc))
            });
            match step_res {
                Ok((thought, voc_opt)) => {
                    let tel = &thought.telemetry;
                    let broca_answer = tel
                        .actions
                        .iter()
                        .find_map(|a| match a {
                            CognitiveAction::EmitConceptualResponse { summary, .. } => {
                                Some(summary.clone())
                            }
                            _ => None,
                        })
                        .unwrap_or_else(|| {
                            let active_lbls: Vec<&str> = tel
                                .active_concepts
                                .iter()
                                .take(5)
                                .map(|(_, l, _)| l.as_str())
                                .collect();
                            if active_lbls.is_empty() {
                                tel.input_summary.clone()
                            } else {
                                format!("active: {}", active_lbls.join(", "))
                            }
                        });
                    let vocoder_out = voc_opt
                        .filter(|v| v.epoch == thought.epoch && !v.text.trim().is_empty());
                    let answer = vocoder_out
                        .as_ref()
                        .map(|v| v.text.clone())
                        .unwrap_or_else(|| broca_answer.clone());
                    let body = json!({
                        "ok": true,
                        "epoch": thought.epoch,
                        "lang": thought.preferred_lang.as_str(),
                        "input_summary": tel.input_summary,
                        "answer": answer,
                        "broca_answer": broca_answer,
                        "vocoder_source": vocoder_out.as_ref().map(|v| format!("{:?}", v.source)),
                        "thought_ir": tel.thought_ir,
                        "thought_ir_sexpr": tel.thought_ir.as_ref().map(|ir| ir.to_sexpr()),
                        "turn_speech_plan": tel.turn_speech_plan,
                        "contrast_correction": tel.contrast_correction,
                        "active_concepts": tel.active_concepts.iter().take(8).map(|(id, l, w)| (id.0, l, w)).collect::<Vec<_>>(),
                        "recalled_associations": tel.recalled_associations.iter().take(8).map(|(id, l, w)| (id.0, l, w)).collect::<Vec<_>>(),
                        "surprise": tel.prediction_surprise,
                        "free_energy": tel.free_energy,
                        "affect": tel.affect,
                        "actions": tel.actions.iter().take(8).map(summarize_action).collect::<Vec<_>>(),
                    })
                    .to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(e) => {
                    let body = json!({ "error": format!("daemon_unavailable: {e}") }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "application/json",
                        &body,
                    );
                }
            }
        }
        ("POST", "/api/control") => {
            let parsed: ControlApiRequest = match serde_json::from_str(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let body =
                        json!({ "error": format!("invalid_control_json: {e}") }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &body,
                    );
                    return;
                }
            };
            let res: Result<String, WorkspaceError> =
                IpcClient::connect(&cfg.socket_path).and_then(|c| match parsed.action.as_str() {
                    "pause" => {
                        c.set_paused(true)?;
                        Ok("paused".to_string())
                    }
                    "resume" => {
                        c.set_paused(false)?;
                        Ok("resumed".to_string())
                    }
                    "sleep" => {
                        let ticks = parsed.ticks.unwrap_or(12).clamp(1, 200);
                        let t = c.trigger_sleep(ticks)?;
                        Ok(format!("slept {} ticks (epoch {})", ticks, t.epoch))
                    }
                    "checkpoint" => c.save_checkpoint(),
                    other => Err(WorkspaceError::InvalidConfig(format!(
                        "unsupported control action '{other}'"
                    ))),
                });
            match res {
                Ok(msg) => {
                    let body = json!({ "ok": true, "message": msg }).to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(e) => {
                    let body = json!({ "ok": false, "error": e.to_string() }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "application/json",
                        &body,
                    );
                }
            }
        }
        ("POST", "/api/code") => {
            #[derive(Deserialize)]
            struct CodeApiRequest {
                #[serde(default)]
                mode: Option<String>,
                #[serde(default)]
                lang: Option<String>,
                goal: String,
                code: String,
                #[serde(default)]
                symbols: Vec<String>,
                #[serde(default)]
                tests: String,
                #[serde(default)]
                task_name: Option<String>,
            }
            let parsed: CodeApiRequest = match serde_json::from_str(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let body = json!({ "ok": false, "error": format!("invalid_code_json: {e}") }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &body,
                    );
                    return;
                }
            };
            let verifier = crate::code_sandbox::SandboxedCodeVerifier::new();
            let raw_lang = parsed
                .lang
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("rust");
            let lang = match verifier.registry().get(raw_lang) {
                Some(spec) => spec.id.to_ascii_lowercase(),
                None => {
                    let supported: Vec<&str> = verifier
                        .registry()
                        .specs()
                        .iter()
                        .map(|s| s.id.as_str())
                        .collect();
                    let body = json!({
                        "ok": false,
                        "error": format!("unsupported lang '{raw_lang}' (registered: {})", supported.join("|"))
                    })
                    .to_string();
                    let _ = write_http_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        "application/json",
                        &body,
                    );
                    return;
                }
            };
            let mode = parsed
                .mode
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_else(|| "synthesize".to_string());
            let task_name = parsed
                .task_name
                .unwrap_or_else(|| format!("cockpit_{mode}"));
            let res = IpcClient::connect(&cfg.socket_path).and_then(|c| {
                if mode == "repair" {
                    c.repair_code(
                        task_name,
                        lang,
                        parsed.goal,
                        parsed.code,
                        parsed.symbols,
                        parsed.tests,
                    )
                } else {
                    c.synthesize_code(
                        task_name,
                        lang,
                        parsed.goal,
                        parsed.code,
                        parsed.symbols,
                        parsed.tests,
                    )
                }
            });
            match res {
                Ok(outcome) => {
                    let body = json!({ "ok": true, "outcome": outcome }).to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(e) => {
                    let body = json!({ "ok": false, "error": e.to_string() }).to_string();
                    let _ = write_http_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "application/json",
                        &body,
                    );
                }
            }
        }
        ("GET", "/api/camera/frame") => {
            match IpcClient::connect(&cfg.socket_path).and_then(|c| c.latest_camera_frame()) {
                Ok((telemetry, png_base64)) => {
                    let body = json!({
                        "ok": true,
                        "telemetry": telemetry,
                        "png_base64": png_base64,
                    })
                    .to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(_) => {
                    let body = json!({
                        "ok": false,
                        "telemetry": { "active": false, "device": "/dev/video0", "frames_captured": 0, "fps": 0.0 },
                        "png_base64": null,
                    })
                    .to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
            }
        }
        ("POST", "/v1/chat/completions") => {
            let parsed: serde_json::Value = match serde_json::from_str(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let body = json!({ "error": { "message": format!("invalid_json: {e}") } }).to_string();
                    let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                    return;
                }
            };
            let text = parsed["messages"]
                .as_array()
                .and_then(|msgs| {
                    msgs.iter()
                        .rev()
                        .find(|m| m["role"].as_str() == Some("user"))
                        .or_else(|| msgs.last())
                        .and_then(|m| m["content"].as_str())
                })
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            if text.is_empty() {
                let body = json!({ "error": { "message": "empty_messages" } }).to_string();
                let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                return;
            }
            let model_name = parsed["model"].as_str().unwrap_or("neuroaxis-core-v3");
            let step_res = IpcClient::connect(&cfg.socket_path).and_then(|c| {
                let thought = c.step_paragraph_and_wait(LanguageTag::en(), text.clone())?;
                let voc = c.latest_vocoder_output().ok().flatten();
                Ok((thought, voc))
            });
            match step_res {
                Ok((thought, voc_opt)) => {
                    let tel = &thought.telemetry;
                    let broca_answer = tel
                        .actions
                        .iter()
                        .find_map(|a| match a {
                            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| tel.input_summary.clone());
                    let answer = voc_opt
                        .filter(|v| v.epoch == thought.epoch && !v.text.trim().is_empty())
                        .map(|v| v.text)
                        .unwrap_or(broca_answer);
                    let body = json!({
                        "id": format!("chatcmpl-neuroaxis-{}", thought.epoch),
                        "object": "chat.completion",
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": answer },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
                    })
                    .to_string();
                    let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
                }
                Err(e) => {
                    let body = json!({ "error": { "message": format!("daemon_unavailable: {e}") } }).to_string();
                    let _ = write_http_response(&mut stream, 503, "Service Unavailable", "application/json", &body);
                }
            }
        }
        ("POST", "/v1/embeddings") => {
            let parsed: serde_json::Value = match serde_json::from_str(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    let body = json!({ "error": { "message": format!("invalid_json: {e}") } }).to_string();
                    let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                    return;
                }
            };
            let inputs: Vec<String> = if let Some(s) = parsed["input"].as_str() {
                vec![s.to_string()]
            } else if let Some(arr) = parsed["input"].as_array() {
                arr.iter().filter_map(|v| v.as_str().map(ToOwned::to_owned)).collect()
            } else {
                Vec::new()
            };
            if inputs.is_empty() {
                let body = json!({ "error": { "message": "empty_input" } }).to_string();
                let _ = write_http_response(&mut stream, 400, "Bad Request", "application/json", &body);
                return;
            }
            let client = match IpcClient::connect(&cfg.socket_path) {
                Ok(c) => c,
                Err(e) => {
                    let body = json!({ "error": { "message": format!("daemon_unavailable: {e}") } }).to_string();
                    let _ = write_http_response(&mut stream, 503, "Service Unavailable", "application/json", &body);
                    return;
                }
            };
            let dim = client.status().map(|s| s.engine.concept_dim.max(1)).unwrap_or(512);
            let mut data = Vec::with_capacity(inputs.len());
            for (idx, text) in inputs.iter().enumerate() {
                let emb = client
                    .resolve_concept_ref(text.trim())
                    .ok()
                    .flatten()
                    .and_then(|cid| client.query_concept_embedding(cid, None).ok().flatten())
                    .map(|(_, _, v)| v)
                    .unwrap_or_else(|| {
                        neuroaxis_core::deterministic_unit_vec(neuroaxis_core::stable_hash(text.as_bytes()), dim)
                    });
                data.push(json!({
                    "object": "embedding",
                    "index": idx,
                    "embedding": emb
                }));
            }
            let body = json!({
                "object": "list",
                "data": data,
                "model": parsed["model"].as_str().unwrap_or("neuroaxis-512d")
            })
            .to_string();
            let _ = write_http_response(&mut stream, 200, "OK", "application/json", &body);
        }
        ("GET", "/events") => {
            handle_sse_stream(stream, shared, stop);
        }
        _ => {
            let body = json!({ "error": "not_found", "path": req.path }).to_string();
            let _ = write_http_response(&mut stream, 404, "Not Found", "application/json", &body);
        }
    }
}

fn handle_sse_stream(
    mut stream: TcpStream,
    shared: &Arc<CockpitSharedState>,
    stop: &Arc<AtomicBool>,
) {
    let headers = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Connection: keep-alive\r\n\
                   X-Accel-Buffering: no\r\n\r\n\
                   : connected\n\n";
    if stream.write_all(headers.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let (tx, rx) = mpsc::sync_channel::<String>(SSE_CLIENT_QUEUE_CAP);
    let sub_id = shared.next_sub_id.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut subs) = shared.sse_subs.lock() {
        subs.push(SseSubscriber { id: sub_id, tx });
    }

    if let Some(latest) = shared.latest_event() {
        if let Ok(payload) = serde_json::to_string(&latest) {
            let frame = format_sse_frame("thought", &payload);
            if stream.write_all(frame.as_bytes()).is_err() || stream.flush().is_err() {
                remove_sse_sub(shared, sub_id);
                return;
            }
        }
    }

    let mut last_keepalive = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_millis(120)) {
            Ok(frame) => {
                if stream.write_all(frame.as_bytes()).is_err() || stream.flush().is_err() {
                    break;
                }
                last_keepalive = Instant::now();
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if last_keepalive.elapsed() >= Duration::from_secs(10) {
                    if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                        break;
                    }
                    last_keepalive = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    remove_sse_sub(shared, sub_id);
}

fn remove_sse_sub(shared: &Arc<CockpitSharedState>, sub_id: u64) {
    if let Ok(mut subs) = shared.sse_subs.lock() {
        subs.retain(|s| s.id != sub_id);
    }
}

/// Self-contained zero-dependency HTML/CSS/SVG/JS thinking-flow dashboard (`0 MiB` extra VRAM).
pub const COCKPIT_HTML: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>neuroaxis — Zero-GPU Thinking-Flow Cockpit</title>
<style>
  :root {
    --bg: #0b0f17; --card: #121826; --border: #233048; --text: #e2e8f0; --muted: #8b9bb4;
    --accent: #38bdf8; --joy: #34d399; --pain: #f87171; --warn: #fbbf24; --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
           padding: 12px 18px; border-bottom: 1px solid var(--border); background: #0e1420; }
  .brand { font-weight: 700; letter-spacing: 0.04em; font-size: 16px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 11px; padding: 3px 8px; border-radius: 999px; font-weight: 600; background: #1e293b; color: var(--muted); }
  .badge.live { background: #064e3b; color: #6ee7b7; }
  .badge.off { background: #451a03; color: #fcd34d; }
  .badge.vram { background: #172554; color: #93c5fd; }
  .hdr-stats { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }
  .hdr-stats b { color: var(--text); }
  .controls { display: flex; gap: 6px; }
  button { background: #1e293b; color: var(--text); border: 1px solid var(--border); border-radius: 6px;
           padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  main { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; padding: 14px 18px; }
  section { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); display: flex; justify-content: space-between; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kv { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; padding: 3px 0; border-bottom: 1px solid #1a2335; }
  .kv b { color: var(--text); font-variant-numeric: tabular-nums; }
  .bar-row { display: grid; grid-template-columns: 95px 1fr 48px; align-items: center; gap: 8px; font-size: 11px; margin: 4px 0; }
  .bar-bg { height: 8px; background: #1c2638; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 120ms linear; }
  .bar-fill.joy { background: var(--joy); }
  .bar-fill.pain { background: var(--pain); }
  .bar-fill.warn { background: var(--warn); }
  .bar-fill.violet { background: var(--violet); }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .pill { font-size: 11px; padding: 3px 8px; border-radius: 6px; background: #1b263b; border: 1px solid #2b3c5a; }
  .pill.rec { background: #1e1b33; border-color: #3d356b; color: #c4b5fd; }
  svg { width: 100%; display: block; background: #0d131f; border-radius: 6px; border: 1px solid #1d283d; }
  .log { max-height: 150px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11px;
         background: #0d131f; border: 1px solid #1d283d; border-radius: 6px; padding: 8px; line-height: 1.45; }
  .chat-row { display: flex; gap: 6px; margin-top: 8px; }
  input, select { background: #0d131f; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12px; }
  input { flex: 1; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>NEUROAXIS THINKING-FLOW COCKPIT</span>
    <span id="conn-badge" class="badge off">OFFLINE</span>
    <span class="badge vram">EXTRA VRAM: 0.0 MiB</span>
  </div>
  <div class="hdr-stats">
    <span>Epoch <b id="h-epoch">0</b></span>
    <span>Step <b id="h-lat">0.0 ms</b></span>
    <span>Concepts <b id="h-concepts">0</b></span>
    <span>Synapses <b id="h-synapses">0</b></span>
    <span>Episodes <b id="h-episodes">0</b></span>
    <span>Quar <b id="h-quar">0</b></span>
    <span>VRAM <b id="h-vram">--</b></span>
    <span>RAM <b id="h-ram">--</b></span>
  </div>
  <div class="controls">
    <button onclick="sendControl('pause')">Pause</button>
    <button onclick="sendControl('resume')">Resume</button>
    <button onclick="sendControl('sleep')">Sleep</button>
    <button onclick="sendControl('checkpoint')">Save</button>
  </div>
</header>

<main>
  <section>
    <h2><span>System 1 (Autonomic) vs System 2 (Core v3)</span><span id="core-badge" class="badge">CoreV3 · 16s</span> <span id="s1-mode" class="badge">System1Autonomic</span></h2>
    <div class="grid2">
      <div>
        <div class="kv"><span>S1 Active Skill</span><b id="s1-skill">none</b></div>
        <div class="kv"><span>S1 Ticks</span><b id="s1-ticks">0</b></div>
        <div class="kv"><span>S1 Latency (mean/max)</span><b id="s1-lat">0 / 0 us</b></div>
        <div class="kv"><span>Safety Overrides</span><b id="s1-safe">0</b></div>
        <div class="kv"><span>NMI Interrupts</span><b id="s1-nmi">0 (none)</b></div>
      </div>
      <div>
        <div class="kv"><span>S2 Workspace Energy</span><b id="s2-energy">0.000</b></div>
        <div class="kv"><span>JEPA Surprise</span><b id="s2-surp">0.000</b></div>
        <div class="kv"><span>Free Energy F</span><b id="s2-fe">0.000</b></div>
        <div class="kv"><span>Epistemic Disp</span><b id="s2-disp">0.000</b></div>
        <div class="kv"><span>Inner Voice / Sleep</span><b id="s2-iv">false / 0</b></div>
      </div>
    </div>
    <div id="slot-bars" style="margin-top:8px;"></div>
    <div style="font-size:11px;color:var(--muted);margin-top:8px;">Active System 2 Goals</div>
    <div id="goal-pills" class="pills"></div>
  </section>

  <section>
    <h2><span>JEPA-1 Nervous System (MOSAIC) &amp; Grammar Distillation</span><span id="jepa1-state" class="badge">DORMANT</span></h2>
    <div class="grid2">
      <div>
        <div class="kv"><span>JEPA-1 Ticks</span><b id="jepa1-ticks">0</b></div>
        <div class="kv"><span>JEPA-1 Latency</span><b id="jepa1-lat">0.0 us</b></div>
        <div class="kv"><span>Active Expert</span><b id="jepa1-expert">0</b></div>
        <div class="kv"><span>NMI Escalations</span><b id="jepa1-nmi">0</b></div>
        <div class="kv"><span>Immutable Awake</span><b id="jepa1-imm">true</b></div>
      </div>
      <div>
        <div class="kv"><span>Core Profile / Mode</span><b id="core-mode">CoreV3 / Embodied</b></div>
        <div class="kv"><span>Grammar Rules (S2)</span><b id="core-grammar">0</b></div>
        <div class="kv"><span>Distilled Rules (P1)</span><b id="core-distilled">0</b></div>
        <div class="kv"><span>Deep Sleep Cycles</span><b id="core-deepsleep">0</b></div>
        <div class="kv"><span>Text Detail / Focus</span><b id="core-textdet">0 / 0</b></div>
      </div>
    </div>
  </section>

  <section>
    <h2><span>Unified 136.5M Realizer (ThoughtIR / CodeEditIR)</span><span id="voc-badge" class="badge">off</span></h2>
    <div class="grid2">
      <div class="kv"><span>Prose Realizer</span><b id="voc-text">off</b></div>
      <div class="kv"><span>Code Realizer</span><b id="voc-code">off</b></div>
      <div class="kv"><span>Code Pass / Runs</span><b id="voc-stats">0 / 0</b></div>
      <div class="kv"><span>Mean Latency</span><b id="voc-repairs">0.0 ms</b></div>
    </div>
    <div class="chat-row" style="margin-top:8px;">
      <select id="code-mode"><option value="synthesize">Synthesize</option><option value="repair">Repair</option></select>
      <select id="code-lang"><option value="rust">Rust</option><option value="python">Python</option></select>
      <input id="code-goal" type="text" placeholder="Goal (e.g. Rust function returning sum of a and b)..." />
      <button onclick="runCodeRealizer()">Run</button>
    </div>
    <div class="chat-row">
      <input id="code-syms" type="text" placeholder="Symbols CSV (e.g. a,b)" />
      <input id="code-src" type="text" placeholder="Template or broken code..." />
    </div>
    <div class="chat-row">
      <input id="code-tests" type="text" placeholder="Optional test harness..." />
    </div>
    <div id="code-out" class="log" style="margin-top:6px;max-height:110px;">Uses DedicatedNeuralRealizer (CpuQ8, 0.0 MiB VRAM) for Rust/Python synthesis or repair.</div>
  </section>

  <section>
    <h2><span>Affect &amp; Homeostasis (Pain / Joy / Overload)</span><span id="aff-val" class="badge">val +0.00</span></h2>
    <div id="affect-bars"></div>
    <svg id="affect-spark" viewBox="0 0 320 76" height="76" style="margin-top:8px;"></svg>
  </section>

  <section>
    <h2><span>Stereo L/R Spatial Audio &amp; Focus Plane</span><span id="aud-mode" class="badge">MONO</span></h2>
    <svg id="stereo-dial" viewBox="0 0 320 90" height="90"></svg>
    <div class="grid2" style="margin-top:8px;">
      <div class="kv"><span>Azimuth</span><b id="aud-az">0.0 deg</b></div>
      <div class="kv"><span>ILD</span><b id="aud-ild">0.0 dB</b></div>
      <div class="kv"><span>Plane 2 Focus</span><b id="aud-focus">idle</b></div>
      <div class="kv"><span>Plane 3 Detail Bank</span><b id="aud-detail">0</b></div>
    </div>
  </section>

  <section>
    <h2><span>Thinking Flow, Concept Graph &amp; Output Router</span><span id="ev-input" style="color:var(--muted);font-weight:400;"></span></h2>
    <svg id="concept-graph" viewBox="0 0 340 150" height="150"></svg>
    <div style="font-size:11px;color:var(--muted);margin-top:6px;">Active Concepts</div>
    <div id="active-pills" class="pills"></div>
    <div style="font-size:11px;color:var(--muted);margin-top:6px;">Recalled Associations</div>
    <div id="recalled-pills" class="pills"></div>
    <div style="font-size:11px;color:var(--muted);margin-top:8px;">Output Router Gates &amp; Policy G(&pi;)</div>
    <div id="router-bars"></div>
  </section>

  <section>
    <h2><span>Interactive Chat &amp; Concept Inspector</span></h2>
    <div id="chat-log" class="log">Ready. Send an utterance or question to live neuroaxis daemon...</div>
    <div class="chat-row">
      <select id="chat-lang"><option value="en">EN</option><option value="pt">PT</option></select>
      <input id="chat-input" type="text" placeholder="Ask or teach neuroaxis (e.g. 'what is forest?')..." onkeydown="if(event.key==='Enter')sendChat()" />
      <button onclick="sendChat()">Send</button>
    </div>
    <div class="chat-row">
      <input id="inspect-input" type="text" placeholder="Inspect concept word (e.g. forest)..." onkeydown="if(event.key==='Enter')inspectWord()" />
      <button onclick="inspectWord()">Inspect</button>
    </div>
    <div id="inspect-out" class="log" style="margin-top:8px;max-height:110px;">Concept inspection output appears here.</div>
    <pre id="thought-ir-box" class="log" style="margin-top:8px;max-height:120px;white-space:pre-wrap;word-break:break-word;">ThoughtIR S-expr appears here.</pre>
  </section>

  <section>
    <h2><span>GPU VRAM &amp; System RAM</span><span id="res-cockpit" class="badge vram">Cockpit -- MiB</span></h2>
    <div class="grid2">
      <div class="kv"><span>Daemon VRAM</span><b id="res-dvram">--</b></div>
      <div class="kv"><span>Daemon CPU RAM</span><b id="res-dram">--</b></div>
      <div class="kv"><span>GPU VRAM (Host)</span><b id="res-gvram">--</b></div>
      <div class="kv"><span>System RAM (Host)</span><b id="res-sram">--</b></div>
    </div>
    <div id="res-bars" style="margin-top:8px;"></div>
  </section>

  <section>
    <h2><span>Live Camera (--cam · MeRoPE + Pose Canvas)</span><span id="cam-status" class="badge">Inactive</span></h2>
    <div style="display:flex;gap:12px;align-items:center;">
      <img id="cam-img" alt="Live camera preview" style="width:96px;height:96px;border-radius:6px;background:#0f172a;border:1px solid #1e293b;object-fit:cover;display:none;" />
      <div class="grid2" style="flex:1;">
        <div class="kv"><span>Device</span><b id="cam-dev">/dev/video0</b></div>
        <div class="kv"><span>Frames / FPS</span><b id="cam-fps">0 / 0.0</b></div>
        <div class="kv"><span>Stored Poses</span><b id="cam-poses">0</b></div>
        <div class="kv"><span>Revisit Hits</span><b id="cam-revisit">0</b></div>
      </div>
    </div>
  </section>

  <section>
    <h2><span>Recent Reasoning &amp; Action Trace</span></h2>
    <div id="action-log" class="log" style="max-height:260px;">Waiting for live epochs via SSE (/events)...</div>
  </section>
</main>

<script>
const valHistory = [];
const painHistory = [];
const joyHistory = [];
let lastRenderedSeq = -1;
let lastLogBody = null;
let lastLogStartEpoch = null;
let lastLogCount = 0;

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function barRow(label, val, maxVal, cls) {
  const pct = Math.max(0, Math.min(100, (Math.abs(val) / (maxVal || 1)) * 100));
  return `<div class="bar-row"><span>${esc(label)}</span><div class="bar-bg"><div class="bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div><span>${val.toFixed(3)}</span></div>`;
}

function drawSparkline() {
  const svg = document.getElementById('affect-spark');
  const mkPath = (arr, color, minV, maxV) => {
    if (arr.length < 2) return '';
    const pts = arr.map((v, i) => {
      const x = (i / (arr.length - 1)) * 310 + 5;
      const t = Math.max(0, Math.min(1, (v - minV) / (maxV - minV)));
      const y = 70 - t * 62;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    return `<polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}" />`;
  };
  svg.innerHTML =
    `<line x1="0" y1="39" x2="320" y2="39" stroke="#1e293b" stroke-dasharray="3,3"/>` +
    mkPath(joyHistory, '#34d399', -1.5, 1.5) +
    mkPath(painHistory, '#f87171', -1.5, 1.5) +
    mkPath(valHistory, '#38bdf8', -1.5, 1.5);
}

function drawStereo(aud) {
  const svg = document.getElementById('stereo-dial');
  const az = Math.max(-90, Math.min(90, aud.azimuth_deg || 0));
  const rad = (az - 90) * Math.PI / 180;
  const cx = 160, cy = 80, r = 64;
  const x2 = cx + r * Math.cos(rad);
  const y2 = cy + r * Math.sin(rad);
  const col = aud.is_stereo ? (aud.focus_active ? '#34d399' : '#38bdf8') : '#64748b';
  svg.innerHTML =
    `<path d="M ${cx-r} ${cy} A ${r} ${r} 0 0 1 ${cx+r} ${cy}" fill="none" stroke="#233048" stroke-width="3"/>` +
    `<text x="18" y="82" fill="#8b9bb4" font-size="11">L -90&deg;</text>` +
    `<text x="150" y="14" fill="#8b9bb4" font-size="11">0&deg;</text>` +
    `<text x="268" y="82" fill="#8b9bb4" font-size="11">R +90&deg;</text>` +
    `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${col}" stroke-width="3" stroke-linecap="round"/>` +
    `<circle cx="${cx}" cy="${cy}" r="4" fill="${col}"/>`;
}

function drawGraph(nodes, edges) {
  const svg = document.getElementById('concept-graph');
  if (!nodes || !nodes.length) {
    svg.innerHTML = `<text x="12" y="24" fill="#64748b" font-size="11">No active concept nodes yet.</text>`;
    return;
  }
  const pos = {};
  const cx = 170, cy = 75;
  nodes.slice(0, 12).forEach((n, idx) => {
    const ang = (idx / Math.max(1, Math.min(nodes.length, 12))) * Math.PI * 2;
    const rad = n.is_active ? 34 : 62;
    pos[n.id] = { x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang), n };
  });
  let html = '';
  (edges || []).forEach(e => {
    const a = pos[e.from], b = pos[e.to];
    if (a && b) {
      const col = e.kind === 'hypernym' ? '#fbbf24' : '#334155';
      html += `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" stroke="${col}" stroke-width="${(1 + Math.min(2, e.weight)).toFixed(1)}"/>`;
    }
  });
  Object.values(pos).forEach(({x, y, n}) => {
    const fill = n.is_active ? '#38bdf8' : '#a78bfa';
    html += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${n.is_active ? 7 : 5}" fill="${fill}"/>`;
    html += `<text x="${(x + 9).toFixed(1)}" y="${(y + 4).toFixed(1)}" fill="#e2e8f0" font-size="10">${esc(n.label)}</text>`;
  });
  svg.innerHTML = html;
}

function renderEvent(ev) {
  if (!ev) return;
  if (ev.seq != null && ev.seq === lastRenderedSeq) return;
  if (ev.seq != null) lastRenderedSeq = ev.seq;
  document.getElementById('h-epoch').textContent = ev.epoch;
  document.getElementById('h-lat').textContent = `${(ev.step_latency_ms || 0).toFixed(2)} ms`;
  if (ev.memory_stats) {
    document.getElementById('h-concepts').textContent = ev.memory_stats.concept_count;
    document.getElementById('h-synapses').textContent = ev.memory_stats.synapse_count;
    document.getElementById('h-episodes').textContent = ev.memory_stats.episode_count;
    document.getElementById('h-quar').textContent = ev.memory_stats.quarantined_count;
  }
  const s1 = ev.s1_snapshot || {};
  document.getElementById('s1-mode').textContent = s1.mode || 'System1Autonomic';
  document.getElementById('s1-skill').textContent = s1.active_skill || 'none';
  document.getElementById('s1-ticks').textContent = s1.s1_ticks || 0;
  document.getElementById('s1-lat').textContent = `${(s1.s1_mean_latency_us || 0).toFixed(1)} / ${s1.s1_max_latency_us || 0} us`;
  document.getElementById('s1-safe').textContent = s1.safety_interventions || 0;
  document.getElementById('s1-nmi').textContent = `${s1.nmi_count || 0} (${s1.last_nmi || 'none'})`;

  document.getElementById('s2-energy').textContent = (ev.workspace_energy || 0).toFixed(3);
  document.getElementById('s2-surp').textContent = (ev.prediction_surprise || 0).toFixed(3);
  document.getElementById('s2-fe').textContent = (ev.free_energy || 0).toFixed(3);
  document.getElementById('s2-disp').textContent = (ev.epistemic_dispersion || 0).toFixed(3);
  document.getElementById('s2-iv').textContent = `${ev.is_inner_voice} / ${ev.sleep_cycles}`;
  document.getElementById('slot-bars').innerHTML = (ev.slot_energies || [])
    .map((v, i) => barRow(`Slot ${i}`, v, 2.0, '')).join('');

  const aff = ev.affect || {};
  document.getElementById('aff-val').textContent = `val ${(aff.valence || 0) >= 0 ? '+' : ''}${(aff.valence || 0).toFixed(3)}`;
  document.getElementById('affect-bars').innerHTML =
    barRow('Joy (LP)', aff.joy || 0, 1.5, 'joy') +
    barRow('Pain (Total)', aff.pain || 0, 2.0, 'pain') +
    barRow('Overload Pain', aff.overload_pain || 0, 2.0, 'warn') +
    barRow('Arousal', aff.arousal_load || 0, 2.5, 'violet') +
    barRow('Boredom', aff.boredom || 0, 1.0, '') +
    barRow('Empowerment', aff.empowerment || 0, 1.0, 'joy');
  valHistory.push(aff.valence || 0);
  painHistory.push(-(aff.pain || 0));
  joyHistory.push(aff.joy || 0);
  if (valHistory.length > 60) { valHistory.shift(); painHistory.shift(); joyHistory.shift(); }
  drawSparkline();

  const aud = ev.audio_spatial || {};
  document.getElementById('aud-mode').textContent = aud.is_stereo ? 'STEREO' : 'MONO';
  document.getElementById('aud-az').textContent = `${(aud.azimuth_deg || 0).toFixed(1)} deg`;
  document.getElementById('aud-ild').textContent = `${(aud.ild_db || 0).toFixed(2)} dB`;
  document.getElementById('aud-focus').textContent = aud.focus_active ? 'FOCUSED' : 'idle';
  document.getElementById('aud-detail').textContent = aud.detail_entries || 0;
  drawStereo(aud);

  document.getElementById('ev-input').textContent = ev.input_summary || '';
  if (ev.thought_ir_sexpr) {
    const tbox = document.getElementById('thought-ir-box');
    if (tbox) tbox.textContent = ev.thought_ir_sexpr;
  }
  drawGraph(ev.graph_nodes, ev.graph_edges);
  document.getElementById('active-pills').innerHTML = (ev.active_concepts || [])
    .map(([id, lbl, w]) => `<span class="pill">C${id} ${esc(lbl)} (${w.toFixed(2)})</span>`).join('');
  document.getElementById('recalled-pills').innerHTML = (ev.recalled_associations || [])
    .map(([id, lbl, w]) => `<span class="pill rec">C${id} ${esc(lbl)} (${w.toFixed(2)})</span>`).join('');
  const gatesHtml = (ev.router_gates || []).slice(0, 4).map(([k, p]) => barRow(`R:${k}`, p, 1.0, 'violet')).join('');
  const polHtml = (ev.policy_probs || []).slice(0, 4).map(([k, p]) => barRow(`P:${k}`, p, 1.0, '')).join('');
  document.getElementById('router-bars').innerHTML = gatesHtml + polHtml;

  const log = document.getElementById('action-log');
  const body = `${ev.input_summary}` +
    (ev.speech_text ? ` | speech: "${ev.speech_text}"` : '') +
    ((ev.actions && ev.actions.length) ? ` | ${ev.actions.join('; ')}` : '');
  if (lastLogBody === null) {
    log.textContent = '';
  }
  if (lastLogBody === body && log.firstChild) {
    lastLogCount += 1;
    const range = lastLogStartEpoch === ev.epoch ? `E${ev.epoch}` : `E${lastLogStartEpoch}..E${ev.epoch}`;
    log.firstChild.textContent = `[${range}] ${body} (x${lastLogCount})`;
  } else {
    lastLogBody = body;
    lastLogStartEpoch = ev.epoch;
    lastLogCount = 1;
    const div = document.createElement('div');
    div.textContent = `[E${ev.epoch}] ${body}`;
    log.prepend(div);
    while (log.children.length > 40) log.removeChild(log.lastChild);
  }
}

function renderResources(res) {
  if (!res) return;
  const fmtMiB = v => v == null ? '--' : (v >= 1024 ? `${(v/1024).toFixed(2)} GiB` : `${v.toFixed(1)} MiB`);
  const dVram = fmtMiB(res.daemon_vram_mib);
  const dRam = fmtMiB(res.daemon_rss_mib);
  const gVram = (res.gpu_vram_used_mib != null && res.gpu_vram_total_mib != null)
    ? `${(res.gpu_vram_used_mib/1024).toFixed(2)} / ${(res.gpu_vram_total_mib/1024).toFixed(1)} GiB`
    : '--';
  const sRam = (res.sys_ram_used_mib != null && res.sys_ram_total_mib != null)
    ? `${(res.sys_ram_used_mib/1024).toFixed(2)} / ${(res.sys_ram_total_mib/1024).toFixed(1)} GiB`
    : '--';
  document.getElementById('h-vram').textContent = dVram;
  document.getElementById('h-ram').textContent = dRam;
  document.getElementById('res-dvram').textContent = dVram;
  document.getElementById('res-dram').textContent = dRam;
  document.getElementById('res-gvram').textContent = gVram;
  document.getElementById('res-sram').textContent = sRam;
  document.getElementById('res-cockpit').textContent = `Cockpit ${fmtMiB(res.cockpit_rss_mib)}`;
  let bars = '';
  if (res.gpu_vram_used_mib != null && res.gpu_vram_total_mib > 0) {
    bars += barRow('GPU VRAM GiB', res.gpu_vram_used_mib / 1024, res.gpu_vram_total_mib / 1024, 'violet');
  }
  if (res.sys_ram_used_mib != null && res.sys_ram_total_mib > 0) {
    bars += barRow('Sys RAM GiB', res.sys_ram_used_mib / 1024, res.sys_ram_total_mib / 1024, '');
  }
  if (res.daemon_vram_mib != null && res.gpu_vram_total_mib > 0) {
    bars += barRow('Daemon VRAM', res.daemon_vram_mib / 1024, res.gpu_vram_total_mib / 1024, 'joy');
  }
  if (res.daemon_rss_mib != null && res.sys_ram_total_mib > 0) {
    bars += barRow('Daemon RAM', res.daemon_rss_mib / 1024, res.sys_ram_total_mib / 1024, 'joy');
  }
  document.getElementById('res-bars').innerHTML = bars;
}

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const st = await r.json();
    const badge = document.getElementById('conn-badge');
    badge.textContent = st.daemon_connected ? 'DAEMON LIVE' : 'OFFLINE FALLBACK';
    badge.className = 'badge ' + (st.daemon_connected ? 'live' : 'off');
    if (st.resources) renderResources(st.resources);
    if (st.active_goals) {
      document.getElementById('goal-pills').innerHTML = st.active_goals.length
        ? st.active_goals.map(g => `<span class="pill">#${g.id} ${esc(g.description)}</span>`).join('')
        : '<span class="pill">idle</span>';
    }
    if (st.daemon_status) {
      const ds = st.daemon_status;
      const eng = ds.engine || {};
      const prof = eng.workspace_profile || 'CoreV3';
      const slots = eng.num_slots || 16;
      const emode = eng.execution_mode || 'EmbodiedRealtime';
      const tsteps = eng.last_think_steps || 1;
      document.getElementById('core-badge').textContent = `${prof} · ${slots}s · T=${tsteps}`;
      document.getElementById('core-mode').textContent = `${prof} / ${emode}`;
      if (ds.camera_telemetry) {
        const ct = ds.camera_telemetry;
        const cb = document.getElementById('cam-status');
        if (cb) {
          cb.textContent = ct.active ? 'LIVE' : 'Inactive';
          cb.className = 'badge ' + (ct.active ? 'live' : 'off');
          document.getElementById('cam-dev').textContent = ct.device || '/dev/video0';
          document.getElementById('cam-fps').textContent = `${ct.frames_captured || 0} / ${(ct.fps || 0).toFixed(1)}`;
          document.getElementById('cam-poses').textContent = String(ct.stored_poses || 0);
          document.getElementById('cam-revisit').textContent = String(ct.revisit_hits || 0);
        }
        if (ct.active) {
          fetch('/api/camera/frame').then(r => r.json()).then(cf => {
            const img = document.getElementById('cam-img');
            if (img && cf.png_base64) {
              img.src = 'data:image/png;base64,' + cf.png_base64;
              img.style.display = 'block';
            }
          }).catch(() => {});
        }
      }
      document.getElementById('core-grammar').textContent = eng.grammar_rule_count || 0;
      document.getElementById('core-distilled').textContent = eng.distilled_rules_count || 0;
      document.getElementById('core-deepsleep').textContent = eng.deep_sleep_cycles || 0;
      document.getElementById('core-textdet').textContent = `${eng.text_detail_entries || 0} / ${eng.text_focus_activations || 0}`;
      const j1 = ds.jepa1_snapshot || {};
      const j1Badge = document.getElementById('jepa1-state');
      j1Badge.textContent = j1.dormant === false ? 'ACTIVE' : 'DORMANT';
      j1Badge.className = 'badge ' + (j1.dormant === false ? 'live' : '');
      document.getElementById('jepa1-ticks').textContent = j1.ticks || 0;
      document.getElementById('jepa1-lat').textContent = `${(j1.mean_latency_us || 0).toFixed(1)} us`;
      document.getElementById('jepa1-expert').textContent = j1.active_expert || 0;
      document.getElementById('jepa1-nmi').textContent = j1.nmi_escalations || 0;
      document.getElementById('jepa1-imm').textContent = String(j1.weights_immutable_awake !== false);
      const realizerOn = !!ds.enable_realizer || !!eng.has_code_realizer;
      document.getElementById('voc-badge').textContent = realizerOn ? 'on (CpuQ8)' : 'off';
      document.getElementById('voc-text').textContent = realizerOn ? 'loaded (136.5M)' : 'off';
      document.getElementById('voc-code').textContent = eng.has_code_realizer ? 'loaded (136.5M)' : 'off';
      const cs = eng.code_realizer_stats || {};
      const totalRuns = (cs.syntheses_run || 0) + (cs.repairs_run || 0);
      document.getElementById('voc-stats').textContent = `${cs.passed_count || 0} / ${totalRuns}`;
      document.getElementById('voc-repairs').textContent = `${(cs.mean_ms || 0).toFixed(1)} ms`;
    }
    if (st.latest_event) renderEvent(st.latest_event);
  } catch (e) {}
}

async function sendChat() {
  const inp = document.getElementById('chat-input');
  const lang = document.getElementById('chat-lang').value;
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const log = document.getElementById('chat-log');
  try {
    const r = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, lang, paragraph: true })
    });
    const res = await r.json();
    const msg = res.ok ? `You: ${text}\nNeuroaxis [E${res.epoch}]: ${res.answer}` : `Error: ${res.error}`;
    if (res.ok && res.thought_ir_sexpr) {
      const tbox = document.getElementById('thought-ir-box');
      if (tbox) tbox.textContent = res.thought_ir_sexpr;
    }
    const d = document.createElement('div'); d.style.whiteSpace = 'pre-wrap'; d.textContent = msg;
    log.prepend(d);
  } catch (e) {
    const d = document.createElement('div'); d.textContent = `Error: ${e}`; log.prepend(d);
  }
}

async function inspectWord() {
  const word = document.getElementById('inspect-input').value.trim();
  if (!word) return;
  const out = document.getElementById('inspect-out');
  try {
    const r = await fetch('/api/inspect?word=' + encodeURIComponent(word));
    const res = await r.json();
    out.textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    out.textContent = `Error: ${e}`;
  }
}

async function runCodeRealizer() {
  const mode = document.getElementById('code-mode').value;
  const lang = document.getElementById('code-lang').value;
  const goal = document.getElementById('code-goal').value.trim();
  const code = document.getElementById('code-src').value;
  const symsRaw = document.getElementById('code-syms').value.trim();
  const symbols = symsRaw ? symsRaw.split(',').map(s => s.trim()).filter(Boolean) : [];
  const tests = document.getElementById('code-tests').value;
  const out = document.getElementById('code-out');
  if (!goal || !code) {
    out.textContent = 'Enter both a goal and a template/broken code snippet.';
    return;
  }
  out.textContent = `Running ${mode} (${lang})...`;
  try {
    const r = await fetch('/api/code', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, lang, goal, code, symbols, tests })
    });
    const res = await r.json();
    if (res.ok && res.outcome) {
      const o = res.outcome;
      out.textContent = `pass=${o.compiled_and_passed} syntax=${o.syntax_valid} rounds=${o.repair_rounds} ${o.mean_block_ms.toFixed(1)}ms/blk\n${o.final_code}` + (o.last_diagnostic ? `\n--- diag ---\n${o.last_diagnostic}` : '');
    } else {
      out.textContent = `Error: ${res.error || 'unknown error'}`;
    }
  } catch (e) {
    out.textContent = `Error: ${e}`;
  }
}

async function sendControl(action) {
  try {
    await fetch('/api/control', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, ticks: 12 })
    });
    refreshStatus();
  } catch (e) {}
}

refreshStatus();
setInterval(refreshStatus, 3000);
const es = new EventSource('/events');
es.addEventListener('thought', e => {
  try { renderEvent(JSON.parse(e.data)); } catch (_) {}
});
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::{BufRead, BufReader, Cursor};

    use burn::prelude::Device;
    use neuroaxis_core::{ArbitratorMode, NmiReason};
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};

    use crate::daemon::{DaemonConfig, NeuroaxisDaemon};
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};

    fn http_exchange(addr: SocketAddr, req_raw: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect loopback");
        s.set_read_timeout(Some(Duration::from_secs(5))).expect("read timeout");
        s.set_write_timeout(Some(Duration::from_secs(5))).expect("write timeout");
        s.write_all(req_raw.as_bytes()).expect("write req");
        s.flush().expect("flush");
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    fn split_http_body(resp: &str) -> (&str, &str) {
        resp.split_once("\r\n\r\n").expect("http header/body split")
    }

    #[test]
    fn http_request_parser_parses_get_query_and_post_json_cleanly() {
        let raw_get = "GET /api/inspect?word=forest%20trail&lang=en HTTP/1.1\r\nHost: localhost\r\n\r\n";
        let req = parse_http_request(&mut Cursor::new(raw_get.as_bytes())).expect("parse GET");
        assert_eq!(req.method, "GET");
        assert_eq!(req.path, "/api/inspect");
        assert_eq!(req.query.get("word").map(String::as_str), Some("forest trail"));
        assert_eq!(req.query.get("lang").map(String::as_str), Some("en"));

        let body = r#"{"text":"hello world","lang":"en"}"#;
        let raw_post = format!(
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let req2 = parse_http_request(&mut Cursor::new(raw_post.as_bytes())).expect("parse POST");
        assert_eq!(req2.method, "POST");
        assert_eq!(req2.path, "/api/chat");
        assert_eq!(req2.body, body);
    }

    #[test]
    fn sse_frame_formatting_prefixes_every_line() {
        let frame = format_sse_frame("thought", "{\"a\":1}\n{\"b\":2}");
        assert_eq!(frame, "event: thought\ndata: {\"a\":1}\ndata: {\"b\":2}\n\n");
    }

    #[test]
    fn cockpit_percent_decode_and_malformed_request_rejection() {
        assert_eq!(percent_decode("hello+world%21%20%3F"), "hello world! ?");
        assert_eq!(percent_decode("truncated%2"), "truncated%2");
        assert!(parse_http_request(&mut Cursor::new(b"" as &[u8])).is_err());
        assert!(
            parse_http_request(&mut Cursor::new(
                b"POST /api/chat HTTP/1.1\r\nContent-Length: 999999\r\n\r\n" as &[u8]
            ))
            .is_err()
        );
    }

    #[test]
    fn cockpit_serves_html_status_and_sse_over_loopback_with_zero_gpu() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_cockpit_offline_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("mkdir");

        let cfg = WebCockpitConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            socket_path: root.join("missing.sock"),
            session_dir: root.clone(),
            history_capacity: 32,
        };
        let cockpit = WebCockpitHandle::start(cfg).expect("start cockpit");
        let addr = cockpit.local_addr();

        // 1. GET / serves complete HTML dashboard
        let html_resp = http_exchange(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (hdr, body) = split_http_body(&html_resp);
        assert!(hdr.starts_with("HTTP/1.1 200 OK"));
        assert!(body.contains("NEUROAXIS THINKING-FLOW COCKPIT"));
        assert!(body.contains("EventSource('/events')"));

        // 2. GET /api/status reports 0.0 MiB extra GPU VRAM and offline fallback
        let st_resp = http_exchange(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (st_hdr, st_body) = split_http_body(&st_resp);
        assert!(st_hdr.starts_with("HTTP/1.1 200 OK"));
        let snap: CockpitSnapshot = serde_json::from_str(st_body).expect("parse status json");
        assert!(!snap.daemon_connected);
        assert_eq!(snap.extra_gpu_vram_mib, 0.0);
        assert!(snap.resources.cockpit_rss_mib > 0.0);
        assert!(snap.resources.sys_ram_total_mib.is_some());

        // 3. Unknown route returns 404
        let nf_resp = http_exchange(addr, "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(nf_resp.starts_with("HTTP/1.1 404 Not Found"));

        // 4. Live SSE /events receives pushed ThinkingFlowEvent
        let mut sse = TcpStream::connect(addr).expect("connect sse");
        sse.set_read_timeout(Some(Duration::from_secs(3))).expect("timeout");
        sse.write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("write sse req");
        sse.flush().expect("flush");
        let mut reader = BufReader::new(sse);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read sse hdr");
            assert!(n > 0);
            if line == ": connected\n" {
                break;
            }
        }
        cockpit.push_synthetic_event(ThinkingFlowEvent {
            seq: 0,
            timestamp_ms: now_unix_ms(),
            epoch: 42,
            step_latency_ms: 1.5,
            is_idle: false,
            is_inner_voice: false,
            is_imagination: false,
            sleep_cycles: 1,
            input_summary: "synthetic_probe".to_string(),
            speech_text: Some("hello from cockpit".to_string()),
            workspace_energy: 0.9,
            slot_energies: vec![0.5; 8],
            prediction_surprise: 0.12,
            free_energy: -0.4,
            epistemic_dispersion: 0.08,
            aleatoric_spread: 0.0,
            affect: AffectSnapshot::default(),
            s1_snapshot: S1TelemetrySnapshot {
                active_skill: Some("drive_corridor".to_string()),
                mode: ArbitratorMode::System1Autonomic,
                s1_ticks: 100,
                s1_mean_latency_us: 0.8,
                s1_max_latency_us: 2,
                safety_interventions: 0,
                nmi_count: 1,
                last_nmi: Some(NmiReason::PainSpike),
                compiled_skills: 1,
            },
            audio_spatial: AudioSpatialTelemetry {
                is_stereo: true,
                azimuth_deg: 32.0,
                ild_db: 3.5,
                focus_active: true,
                detail_entries: 4,
            },
            active_concepts: vec![(1, "forest".to_string(), 0.95)],
            recalled_associations: vec![(2, "tree".to_string(), 0.80)],
            router_gates: vec![("BrocaSpeech".to_string(), 0.85)],
            policy_probs: vec![("Respond".to_string(), 0.72)],
            graph_nodes: Vec::new(),
            graph_edges: Vec::new(),
            actions: vec!["synthetic".to_string()],
            memory_stats: RuntimeMemoryStats::default(),
            thought_ir: None,
            thought_ir_sexpr: None,
        });
        let mut got_event = false;
        for _ in 0..10 {
            line.clear();
            reader.read_line(&mut line).expect("read sse data");
            if line.starts_with("data: ") && line.contains("\"epoch\":42") {
                got_event = true;
                break;
            }
        }
        assert!(got_event, "expected SSE thought frame for epoch 42");

        cockpit.stop();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cockpit_bridges_live_unix_ipc_chat_inspect_and_sse() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_cockpit_live_ipc_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");
        fs::create_dir_all(&session_dir).expect("mkdir session");

        let device = Device::flex();
        let ws_cfg = WorkspaceConfig {
            dim: 32,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mem = seed_english_lexicon(ws_cfg.dim);
        let engine = CognitiveEngine::new(model, mem, ws_cfg, device).with_sleep_config(
            SleepConfig {
                idle_trigger_streak: 50,
                sleep_interval_ticks: 50,
                ..Default::default()
            },
        );
        let mut dcfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        dcfg.tick_hz = 20.0;
        dcfg.exit_when_queue_empty = false;
        let daemon = NeuroaxisDaemon::start(engine, dcfg, Vec::new()).expect("start temp daemon");

        let cockpit = WebCockpitHandle::start(WebCockpitConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            socket_path: sock_path.clone(),
            session_dir: session_dir.clone(),
            history_capacity: 64,
        })
        .expect("start cockpit");

        let deadline = Instant::now() + Duration::from_secs(5);
        while !cockpit.daemon_connected() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(30));
        }
        assert!(cockpit.daemon_connected(), "cockpit should connect to live daemon");

        let addr = cockpit.local_addr();

        // Open SSE stream before chat so we receive live EegPacket thought frames.
        let mut sse = TcpStream::connect(addr).expect("connect sse");
        sse.set_read_timeout(Some(Duration::from_secs(5))).expect("sse timeout");
        sse.write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("send sse");
        sse.flush().expect("flush sse");
        let mut sse_reader = BufReader::new(sse);
        let mut sse_line = String::new();
        loop {
            sse_line.clear();
            let n = sse_reader.read_line(&mut sse_line).expect("read sse hdr");
            assert!(n > 0);
            if sse_line == ": connected\n" {
                break;
            }
        }

        // POST /api/chat -> forwarded to daemon via Unix IPC
        let chat_payload = r#"{"text":"the traveler walked toward forest","lang":"en"}"#;
        let chat_req = format!(
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            chat_payload.len(),
            chat_payload
        );
        let chat_resp = http_exchange(addr, &chat_req);
        let (chat_hdr, chat_body) = split_http_body(&chat_resp);
        assert!(chat_hdr.starts_with("HTTP/1.1 200 OK"), "chat_hdr={chat_hdr}");
        let chat_val: serde_json::Value = serde_json::from_str(chat_body).expect("chat json");
        assert_eq!(chat_val["ok"], serde_json::Value::Bool(true));
        assert!(chat_val.get("thought_ir").is_some(), "missing thought_ir key");
        assert!(chat_val.get("thought_ir_sexpr").is_some(), "missing thought_ir_sexpr key");
        if let Some(sexpr) = chat_val["thought_ir_sexpr"].as_str() {
            assert!(sexpr.starts_with("(thought "), "unexpected sexpr: {sexpr}");
        }

        // GET /api/status reports live daemon RSS & VRAM telemetry
        let st_resp = http_exchange(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (_, st_body) = split_http_body(&st_resp);
        let live_snap: CockpitSnapshot = serde_json::from_str(st_body).expect("live status json");
        assert!(live_snap.resources.daemon_rss_mib.is_some_and(|v| v > 0.0));
        assert!(live_snap.resources.daemon_vram_mib.is_some());
        assert!(!live_snap.active_goals.is_empty(), "expected live S2 goal stack");
        assert!(
            live_snap
                .daemon_status
                .as_ref()
                .is_some_and(|ds| ds.s1_snapshot.compiled_skills >= 1),
            "expected live System 1 autonomic skill active in daemon"
        );

        // GET /api/inspect?word=forest
        let insp_resp =
            http_exchange(addr, "GET /api/inspect?word=forest HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (insp_hdr, insp_body) = split_http_body(&insp_resp);
        assert!(insp_hdr.starts_with("HTTP/1.1 200 OK"));
        assert!(insp_body.contains("forest"));

        // Verify live SSE thought frame arrived from daemon EegPacket
        let mut saw_sse_thought = false;
        for _ in 0..40 {
            sse_line.clear();
            if sse_reader.read_line(&mut sse_line).unwrap_or(0) == 0 {
                break;
            }
            if sse_line.starts_with("data: ") && sse_line.contains("\"epoch\":") {
                saw_sse_thought = true;
                break;
            }
        }
        assert!(saw_sse_thought, "expected live SSE thought event from daemon IPC");

        assert!(
            COCKPIT_HTML.contains("aff.arousal_load"),
            "cockpit HTML must bind AffectSnapshot::arousal_load"
        );
        assert!(
            COCKPIT_HTML.contains("jepa1-ticks") && COCKPIT_HTML.contains("'/api/code'"),
            "cockpit HTML must expose JEPA-1 MOSAIC telemetry and /api/code panel"
        );

        // POST /api/code when daemon was started without a DedicatedNeuralRealizer returns clean JSON error
        // with 0.0 MiB extra GPU VRAM.
        let code_payload = r#"{"mode":"synthesize","lang":"rust","goal":"return sum","code":"fn f(a: i32, b: i32) -> i32 { /*HOLE:expr_body:16*/ }","symbols":["a","b"],"tests":""}"#;
        let code_req = format!(
            "POST /api/code HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            code_payload.len(),
            code_payload
        );
        let code_resp = http_exchange(addr, &code_req);
        let (code_hdr, code_body) = split_http_body(&code_resp);
        assert!(code_hdr.starts_with("HTTP/1.1 503"), "code_hdr={code_hdr}");
        let code_val: serde_json::Value = serde_json::from_str(code_body).expect("code json");
        assert_eq!(code_val["ok"], serde_json::Value::Bool(false));
        assert!(
            code_val["error"]
                .as_str()
                .is_some_and(|e| e.contains("DedicatedNeuralRealizer")),
            "unexpected /api/code error: {code_val}"
        );
        if let Ok(c) = IpcClient::connect(&sock_path) {
            let _ = c.shutdown_daemon();
        }
        let _ = daemon.wait_until_stopped();
        cockpit.stop();
        let _ = fs::remove_dir_all(&root);
    }
}
