//! Local Unix domain socket NDJSON IPC server and client (`IpcServer` / `IpcClient`)
//! powering `neuroaxis daemon`, `neuroaxis chat --attach`, `neuroaxis-inspector --attach`, and
//! future external agent bridges (`M16`).

use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use neuroaxis_core::{
    ConceptId, DecoderChannelKind, EegPacket, ElectricalSignalFrame, LanguageTag, ModalityId,
    MotorCommand, PartOfSpeech, PolicyActionKind, RoutedOutputPacket, SensoryInput, SpeechOutput,
    ThoughtState,
};
use serde::{Deserialize, Serialize};

use crate::daemon::{
    DaemonMetricSample, DaemonSharedState, DaemonStatus, StudyJobSpec, build_daemon_status,
    read_metrics_history,
};
use crate::decoders::ElectricalSignalDecoder;
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::{
    LanguageOutputPipeline, MotorActuatorOutputPipeline, OutputPipeline, OutputSubscriber,
    build_eeg_packet,
};
use crate::camera::CameraTelemetrySnapshot;
use crate::code_vocoder_pipeline::CodeSynthesisOutcome;
use crate::runtime::{ConceptInspection, RuntimeHandle, RuntimeLoopStats};
use neuroaxis_grounding::CodeLang;

/// Single request frame serialized as one JSON line over a Unix domain socket.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcRequest {
    Ping,
    Subscribe {
        eeg: bool,
        speech: bool,
        motor: bool,
        #[serde(default)]
        electrical: bool,
        #[serde(default)]
        routed_channels: Vec<DecoderChannelKind>,
    },
    StepInput {
        input: SensoryInput,
    },
    StepParagraph {
        lang: LanguageTag,
        text: String,
    },
    SendInput {
        input: SensoryInput,
    },
    TriggerSleep {
        ticks: usize,
    },
    SetPreferredLang {
        lang: LanguageTag,
    },
    SetPaused {
        paused: bool,
    },
    SetTickHz {
        tick_hz: f32,
    },
    BindTranslation {
        source_lang: LanguageTag,
        source_word: String,
        target_lang: LanguageTag,
        target_word: String,
        pos_hint: Option<PartOfSpeech>,
    },
    TeachIdentity {
        a: ConceptId,
        b: ConceptId,
    },
    ResolveConceptRef {
        query: String,
    },
    RecordFeedback {
        preferred: Option<PolicyActionKind>,
        reward: f32,
    },
    QueryVisualLabels,
    QueryVisualPrototype {
        cid: ConceptId,
    },
    QueryConceptEmbedding {
        cid: ConceptId,
        modality: Option<ModalityId>,
    },
    InspectWord {
        word: String,
    },
    SaveCheckpoint,
    GetStats,
    GetStatus,
    ReadMetricsHistory {
        max_samples: usize,
    },
    EnqueueStudyJob {
        job: StudyJobSpec,
    },
    RunSandboxedCommand {
        program: String,
        #[serde(default)]
        args: Vec<String>,
    },
    SynthesizeCode {
        task_name: String,
        lang: CodeLang,
        goal: String,
        template_src: String,
        #[serde(default)]
        symbol_table: Vec<String>,
        #[serde(default)]
        test_harness: String,
    },
    RepairCode {
        task_name: String,
        lang: CodeLang,
        goal: String,
        broken_code: String,
        #[serde(default)]
        symbol_table: Vec<String>,
        #[serde(default)]
        test_harness: String,
    },
    GetLatestCameraFrame,
    GetLatestVocoderOutput,
    Shutdown,
}

/// Response frame matching one [`IpcRequest`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcResponse {
    Ok,
    Pong,
    Subscribed,
    Thought(Box<ThoughtState>),
    Concept(Option<ConceptId>),
    Bool(bool),
    VisualLabels(Vec<(ConceptId, String)>),
    Embedding(Option<Vec<f32>>),
    ConceptEmbedding(Option<(ConceptId, String, Vec<f32>)>),
    ConceptInspection(Option<ConceptInspection>),
    CheckpointSaved { message: String },
    LoopStats(RuntimeLoopStats),
    Status(Box<DaemonStatus>),
    MetricsHistory(Vec<DaemonMetricSample>),
    JobEnqueued { job_id: String, queue_len: usize },
    CommandResult {
        allowed: bool,
        exit_code: Option<i32>,
        stdout: String,
        stderr: String,
        rejection_reason: Option<String>,
    },
    CodeSynthesis(Box<CodeSynthesisOutcome>),
    CameraFrame {
        telemetry: CameraTelemetrySnapshot,
        png_base64: Option<String>,
    },
    VocoderOutput(Option<neuroaxis_core::TalkerOutput>),
    Error { message: String },
}

/// Asynchronous live telemetry packet streamed after `IpcRequest::Subscribe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IpcEvent {
    Eeg(Box<EegPacket>),
    Speech(SpeechOutput),
    Motor(MotorCommand),
    Electrical(ElectricalSignalFrame),
    Routed(Box<RoutedOutputPacket>),
}

struct SubClient {
    id: u64,
    send_eeg: bool,
    send_speech: bool,
    send_motor: bool,
    send_electrical: bool,
    routed_channels: Vec<DecoderChannelKind>,
    tx: mpsc::SyncSender<IpcEvent>,
}

struct IpcFanoutSubscriber {
    clients: Arc<Mutex<Vec<SubClient>>>,
    client_count: Arc<AtomicUsize>,
    lang_pipe: LanguageOutputPipeline,
    motor_pipe: MotorActuatorOutputPipeline,
    elec_pipe: ElectricalSignalDecoder,
}

impl OutputSubscriber for IpcFanoutSubscriber {
    fn name(&self) -> &'static str {
        "daemon_ipc_fanout"
    }

    fn on_epoch(&mut self, thought: &ThoughtState, engine: &CognitiveEngine) {
        // Always advance pipeline state so repeat cooldown tracks epochs consistently.
        let speech_opt = self.lang_pipe.process_thought(thought);
        let motor_opt = self.motor_pipe.process_thought(thought);

        let Ok(mut guard) = self.clients.lock() else {
            return;
        };
        if guard.is_empty() {
            self.client_count.store(0, Ordering::Relaxed);
            return;
        }

        let need_eeg = guard.iter().any(|c| c.send_eeg);
        let eeg_opt = need_eeg.then(|| build_eeg_packet(thought, engine));

        let need_elec = guard.iter().any(|c| c.send_electrical);
        let elec_opt = if need_elec {
            self.elec_pipe.process_thought(thought)
        } else {
            None
        };

        let need_routed = guard.iter().any(|c| !c.routed_channels.is_empty());
        let routed_pkts: Vec<RoutedOutputPacket> = if need_routed
            && !thought.telemetry.router_gates.is_empty()
        {
            let gates = &thought.telemetry.router_gates;
            let top_is_silent = gates
                .first()
                .is_some_and(|(k, p)| *k == DecoderChannelKind::Silent && *p >= 0.55);
            if top_is_silent {
                Vec::new()
            } else {
                let ws_summary = engine.workspace_summary();
                gates
                    .iter()
                    .filter(|(k, p)| *k != DecoderChannelKind::Silent && *p >= 0.20)
                    .take(2)
                    .filter(|(k, _)| guard.iter().any(|c| c.routed_channels.contains(k)))
                    .map(|(k, p)| RoutedOutputPacket {
                        epoch: thought.epoch,
                        decoder_id: k.default_decoder_id(),
                        channel: k.clone(),
                        gate_prob: *p,
                        workspace_summary: ws_summary.to_vec(),
                        context_state: thought.context_state.clone(),
                        active_concepts: thought.telemetry.active_concepts.clone(),
                        recalled_associations: thought.telemetry.recalled_associations.clone(),
                        thought: thought.clone(),
                    })
                    .collect()
            }
        } else {
            Vec::new()
        };

        guard.retain(|client| {
            let mut keep = true;
            if client.send_eeg {
                if let Some(ref pkt) = eeg_opt {
                    if let Err(mpsc::TrySendError::Disconnected(_)) =
                        client.tx.try_send(IpcEvent::Eeg(Box::new(pkt.clone())))
                    {
                        keep = false;
                    }
                }
            }
            if keep && client.send_speech {
                if let Some(ref sp) = speech_opt {
                    if let Err(mpsc::TrySendError::Disconnected(_)) =
                        client.tx.try_send(IpcEvent::Speech(sp.clone()))
                    {
                        keep = false;
                    }
                }
            }
            if keep && client.send_motor {
                if let Some(ref mc) = motor_opt {
                    if let Err(mpsc::TrySendError::Disconnected(_)) =
                        client.tx.try_send(IpcEvent::Motor(mc.clone()))
                    {
                        keep = false;
                    }
                }
            }
            if keep && client.send_electrical {
                if let Some(ref ef) = elec_opt {
                    if let Err(mpsc::TrySendError::Disconnected(_)) =
                        client.tx.try_send(IpcEvent::Electrical(ef.clone()))
                    {
                        keep = false;
                    }
                }
            }
            if keep && !client.routed_channels.is_empty() {
                for pkt in &routed_pkts {
                    if client.routed_channels.contains(&pkt.channel) {
                        if let Err(mpsc::TrySendError::Disconnected(_)) =
                            client.tx.try_send(IpcEvent::Routed(Box::new(pkt.clone())))
                        {
                            keep = false;
                            break;
                        }
                    }
                }
            }
            keep
        });
        self.client_count.store(guard.len(), Ordering::Relaxed);
    }
}

/// Non-blocking Unix domain socket server attached to a running `NeuroaxisDaemon`.
pub struct IpcServer {
    socket_path: PathBuf,
    local_stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl IpcServer {
    pub fn start(
        socket_path: PathBuf,
        handle: RuntimeHandle,
        shared: Arc<Mutex<DaemonSharedState>>,
        daemon_shutdown: Arc<AtomicBool>,
        subscriber_count: Arc<AtomicUsize>,
    ) -> Result<Self, WorkspaceError> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    WorkspaceError::Store(format!(
                        "failed creating IPC dir '{}': {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }

        let listener = UnixListener::bind(&socket_path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed binding Unix socket '{}': {e}",
                socket_path.display()
            ))
        })?;
        listener.set_nonblocking(true).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed setting nonblocking on '{}': {e}",
                socket_path.display()
            ))
        })?;

        let clients: Arc<Mutex<Vec<SubClient>>> = Arc::new(Mutex::new(Vec::new()));
        let fanout = IpcFanoutSubscriber {
            clients: Arc::clone(&clients),
            client_count: Arc::clone(&subscriber_count),
            lang_pipe: LanguageOutputPipeline::new(),
            motor_pipe: MotorActuatorOutputPipeline::new(),
            elec_pipe: ElectricalSignalDecoder::default(),
        };
        handle.attach_subscriber(Box::new(fanout))?;

        let local_stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&local_stop);
        let next_client_id = Arc::new(AtomicU64::new(1));

        let accept_thread = std::thread::Builder::new()
            .name("neuroaxis-ipc-accept".to_string())
            .spawn(move || {
                let mut workers: Vec<JoinHandle<()>> = Vec::new();
                while !stop_flag.load(Ordering::Relaxed)
                    && !daemon_shutdown.load(Ordering::Relaxed)
                {
                    match listener.accept() {
                        Ok((stream, _addr)) => {
                            let c_handle = handle.clone();
                            let c_shared = Arc::clone(&shared);
                            let c_clients = Arc::clone(&clients);
                            let c_sub_count = Arc::clone(&subscriber_count);
                            let c_local_stop = Arc::clone(&stop_flag);
                            let c_daemon_stop = Arc::clone(&daemon_shutdown);
                            let cid = next_client_id.fetch_add(1, Ordering::Relaxed);
                            if let Ok(jh) = std::thread::Builder::new()
                                .name(format!("neuroaxis-ipc-client-{cid}"))
                                .spawn(move || {
                                    serve_client_connection(
                                        cid,
                                        stream,
                                        c_handle,
                                        c_shared,
                                        c_clients,
                                        c_sub_count,
                                        c_local_stop,
                                        c_daemon_stop,
                                    );
                                })
                            {
                                workers.push(jh);
                            }
                            workers.retain(|w| !w.is_finished());
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    }
                }
                for w in workers {
                    let _ = w.join();
                }
            })
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!("failed spawning IPC accept thread: {e}"))
            })?;

        Ok(Self {
            socket_path,
            local_stop,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.local_stop.store(true, Ordering::SeqCst);
        if let Some(jh) = self.accept_thread.take() {
            let _ = jh.join();
        }
        if self.socket_path.exists() {
            let _ = fs::remove_file(&self.socket_path);
        }
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_client_connection(
    client_id: u64,
    stream: UnixStream,
    handle: RuntimeHandle,
    shared: Arc<Mutex<DaemonSharedState>>,
    clients: Arc<Mutex<Vec<SubClient>>>,
    sub_count: Arc<AtomicUsize>,
    local_stop: Arc<AtomicBool>,
    daemon_shutdown: Arc<AtomicBool>,
) {
    // macOS hands the listener's non-blocking mode to accepted sockets, which cuts long replies.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let Ok(write_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = write_stream;
    let mut line_buf: Vec<u8> = Vec::new();

    while !local_stop.load(Ordering::Relaxed) && !daemon_shutdown.load(Ordering::Relaxed) {
        // After a read timeout `line_buf` holds raw bytes of a partial request (safe even if a
        // multi-byte UTF-8 sequence is split across the timeout boundary).
        match reader.read_until(b'\n', &mut line_buf) {
            Ok(0) => break,
            Ok(_) => {
                let raw = std::mem::take(&mut line_buf);
                let line = match std::str::from_utf8(&raw) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = write_json_line(
                            &mut writer,
                            &IpcResponse::Error {
                                message: format!("invalid UTF-8 IPC request: {e}"),
                            },
                        );
                        continue;
                    }
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let req = match serde_json::from_str::<IpcRequest>(trimmed) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = write_json_line(
                            &mut writer,
                            &IpcResponse::Error {
                                message: format!("invalid IPC request: {e}"),
                            },
                        );
                        continue;
                    }
                };

                if let IpcRequest::Subscribe {
                    eeg,
                    speech,
                    motor,
                    electrical,
                    routed_channels,
                } = req
                {
                    let (tx, rx) = mpsc::sync_channel::<IpcEvent>(128);
                    if let Ok(mut g) = clients.lock() {
                        g.push(SubClient {
                            id: client_id,
                            send_eeg: eeg,
                            send_speech: speech,
                            send_motor: motor,
                            send_electrical: electrical,
                            routed_channels,
                            tx,
                        });
                        sub_count.store(g.len(), Ordering::Relaxed);
                    }
                    if write_json_line(&mut writer, &IpcResponse::Subscribed).is_err() {
                        remove_subscriber(&clients, &sub_count, client_id);
                        return;
                    }
                    while !local_stop.load(Ordering::Relaxed)
                        && !daemon_shutdown.load(Ordering::Relaxed)
                    {
                        match rx.recv_timeout(Duration::from_millis(100)) {
                            Ok(ev) => {
                                if write_json_line(&mut writer, &ev).is_err() {
                                    break;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    remove_subscriber(&clients, &sub_count, client_id);
                    return;
                }

                let is_shutdown = matches!(req, IpcRequest::Shutdown);
                let resp = handle_rpc_request(req, &handle, &shared, &sub_count);
                if write_json_line(&mut writer, &resp).is_err() {
                    break;
                }
                if is_shutdown {
                    daemon_shutdown.store(true, Ordering::SeqCst);
                    break;
                }
            }
            Err(e)
                if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
}

fn remove_subscriber(
    clients: &Arc<Mutex<Vec<SubClient>>>,
    sub_count: &Arc<AtomicUsize>,
    client_id: u64,
) {
    if let Ok(mut g) = clients.lock() {
        g.retain(|c| c.id != client_id);
        sub_count.store(g.len(), Ordering::Relaxed);
    }
}

fn write_json_line<T: Serialize>(writer: &mut UnixStream, msg: &T) -> Result<(), WorkspaceError> {
    let encoded = serde_json::to_string(msg)
        .map_err(|e| WorkspaceError::Store(format!("IPC serialize error: {e}")))?;
    writer
        .write_all(encoded.as_bytes())
        .and_then(|_| writer.write_all(b"\n"))
        .and_then(|_| writer.flush())
        .map_err(|e| WorkspaceError::Store(format!("IPC write error: {e}")))
}

fn handle_rpc_request(
    req: IpcRequest,
    handle: &RuntimeHandle,
    shared: &Arc<Mutex<DaemonSharedState>>,
    sub_count: &Arc<AtomicUsize>,
) -> IpcResponse {
    match req {
        IpcRequest::Ping => IpcResponse::Pong,
        IpcRequest::Subscribe { .. } => IpcResponse::Error {
            message: "internal subscribe dispatch error".to_string(),
        },
        IpcRequest::StepInput { input } => {
            let is_human_utterance = matches!(input, SensoryInput::Utterance { .. });
            match handle.step_and_wait(input) {
                Ok(t) => {
                    if is_human_utterance {
                        let verified = shared
                            .lock()
                            .ok()
                            .and_then(|s| s.latest_verified_slot.lock().ok().and_then(|mut g| g.take()));
                        if let Some(meta) = verified {
                            if meta.epoch == t.epoch {
                                let _ = handle.record_verified_dialogue_turn(meta);
                            }
                        }
                    }
                    IpcResponse::Thought(Box::new(t))
                }
                Err(e) => IpcResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        IpcRequest::StepParagraph { lang, text } => {
            match handle.step_paragraph_and_wait(lang, text) {
                Ok(t) => {
                    let verified = shared
                        .lock()
                        .ok()
                        .and_then(|s| s.latest_verified_slot.lock().ok().and_then(|mut g| g.take()));
                    if let Some(meta) = verified {
                        if meta.epoch == t.epoch {
                            let _ = handle.record_verified_dialogue_turn(meta);
                        }
                    }
                    IpcResponse::Thought(Box::new(t))
                }
                Err(e) => IpcResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        IpcRequest::SendInput { input } => match handle.send_input(input) {
            Ok(()) => IpcResponse::Ok,
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::TriggerSleep { ticks } => match handle.trigger_sleep(ticks) {
            Ok(t) => IpcResponse::Thought(Box::new(t)),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::SetPreferredLang { lang } => match handle.set_preferred_lang(lang) {
            Ok(()) => IpcResponse::Ok,
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::SetPaused { paused } => match handle.set_paused(paused) {
            Ok(()) => IpcResponse::Ok,
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::SetTickHz { tick_hz } => match handle.set_tick_hz(tick_hz) {
            Ok(()) => IpcResponse::Ok,
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::BindTranslation {
            source_lang,
            source_word,
            target_lang,
            target_word,
            pos_hint,
        } => match handle.bind_translation(
            source_lang,
            source_word,
            target_lang,
            target_word,
            pos_hint,
        ) {
            Ok(res) => IpcResponse::Concept(res),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::TeachIdentity { a, b } => match handle.teach_identity(a, b) {
            Ok(ok) => IpcResponse::Bool(ok),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::ResolveConceptRef { query } => match handle.resolve_concept_ref(&query) {
            Ok(res) => IpcResponse::Concept(res),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::RecordFeedback { preferred, reward } => {
            match handle.record_feedback(preferred, reward) {
                Ok(ok) => IpcResponse::Bool(ok),
                Err(e) => IpcResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        IpcRequest::QueryVisualLabels => match handle.query_visual_labels() {
            Ok(labels) => IpcResponse::VisualLabels(labels),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::QueryVisualPrototype { cid } => match handle.query_visual_prototype(cid) {
            Ok(p) => IpcResponse::Embedding(p),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::QueryConceptEmbedding { cid, modality } => {
            match handle.query_concept_embedding(cid, modality) {
                Ok(res) => IpcResponse::ConceptEmbedding(res),
                Err(e) => IpcResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        IpcRequest::InspectWord { word } => match handle.inspect_word(&word) {
            Ok(res) => IpcResponse::ConceptInspection(res),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::SaveCheckpoint => {
            let (session_dir, wal_cfg, cursors) = match shared.lock() {
                Ok(g) => {
                    let _ = g.queue.save_json(&g.cfg.session_dir.join("study_queue.json"));
                    (g.cfg.session_dir.clone(), g.cfg.wal_config, g.cursors.clone())
                }
                Err(_) => {
                    return IpcResponse::Error {
                        message: "daemon shared state lock poisoned".to_string(),
                    };
                }
            };
            match handle.save_incremental_checkpoint_with_cursors(session_dir, cursors, wal_cfg) {
                Ok(rep) => IpcResponse::CheckpointSaved {
                    message: format!(
                        "seq={} bytes={} compacted={} wal_frames={} neural={} cursors={}",
                        rep.delta_stats.seq,
                        rep.delta_stats.bytes_written,
                        rep.delta_stats.compacted,
                        rep.delta_stats.wal_frames_after,
                        rep.wrote_neural_weights,
                        rep.wrote_cursors
                    ),
                },
                Err(e) => IpcResponse::Error {
                    message: e.to_string(),
                },
            }
        }
        IpcRequest::GetStats => match handle.stats() {
            Ok(st) => IpcResponse::LoopStats(st),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::GetStatus => match build_daemon_status(handle, shared, sub_count) {
            Ok(st) => IpcResponse::Status(Box::new(st)),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::ReadMetricsHistory { max_samples } => {
            let session_dir = shared
                .lock()
                .map(|g| g.cfg.session_dir.clone())
                .ok();
            match session_dir {
                Some(dir) => match read_metrics_history(&dir, max_samples) {
                    Ok(samples) => IpcResponse::MetricsHistory(samples),
                    Err(e) => IpcResponse::Error {
                        message: e.to_string(),
                    },
                },
                None => IpcResponse::Error {
                    message: "daemon shared state lock poisoned".to_string(),
                },
            }
        }
        IpcRequest::EnqueueStudyJob { job } => match shared.lock() {
            Ok(mut g) => {
                let job_id = job.job_id.clone();
                g.queue.enqueue_unique(job);
                let _ = g.queue.save_json(&g.cfg.session_dir.join("study_queue.json"));
                IpcResponse::JobEnqueued {
                    job_id,
                    queue_len: g.queue.pending.len(),
                }
            }
            Err(_) => IpcResponse::Error {
                message: "daemon shared state lock poisoned".to_string(),
            },
        },
        IpcRequest::RunSandboxedCommand { program, args } => {
            let exec = crate::reasoning::SandboxedCommandExecutor::default();
            let req = crate::reasoning::AgentCommandRequest { program, args };
            let res = exec.execute(&req);
            IpcResponse::CommandResult {
                allowed: res.allowed,
                exit_code: res.exit_code,
                stdout: res.stdout,
                stderr: res.stderr,
                rejection_reason: res.rejection_reason,
            }
        }
        IpcRequest::SynthesizeCode {
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
        } => match handle.synthesize_code(
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
        ) {
            Ok(outcome) => IpcResponse::CodeSynthesis(Box::new(outcome)),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::RepairCode {
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
        } => match handle.repair_code(
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
        ) {
            Ok(outcome) => IpcResponse::CodeSynthesis(Box::new(outcome)),
            Err(e) => IpcResponse::Error {
                message: e.to_string(),
            },
        },
        IpcRequest::GetLatestCameraFrame => match shared.lock() {
            Ok(guard) => IpcResponse::CameraFrame {
                telemetry: guard.camera_telemetry.clone(),
                png_base64: guard.latest_camera_png_b64.clone(),
            },
            Err(_) => IpcResponse::Error {
                message: "daemon shared state lock poisoned".to_string(),
            },
        },
        IpcRequest::GetLatestVocoderOutput => match shared.lock() {
            Ok(guard) => {
                let out = guard
                    .latest_vocoder_slot
                    .lock()
                    .ok()
                    .and_then(|v| v.clone());
                IpcResponse::VocoderOutput(out)
            }
            Err(_) => IpcResponse::Error {
                message: "daemon shared state lock poisoned".to_string(),
            },
        },
        IpcRequest::Shutdown => IpcResponse::Ok,
    }
}

/// Active live telemetry subscription channels opened via [`IpcClient::subscribe`].
pub struct IpcSubscription {
    pub eeg_rx: mpsc::Receiver<EegPacket>,
    pub speech_rx: mpsc::Receiver<SpeechOutput>,
    pub motor_rx: mpsc::Receiver<MotorCommand>,
    pub electrical_rx: mpsc::Receiver<ElectricalSignalFrame>,
    pub routed_rx: mpsc::Receiver<RoutedOutputPacket>,
    stop: Arc<AtomicBool>,
    reader_thread: Option<JoinHandle<()>>,
}

impl Drop for IpcSubscription {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(jh) = self.reader_thread.take() {
            let _ = jh.join();
        }
    }
}

/// Synchronous local IPC client used by `neuroaxis chat --attach` and `neuroaxis-inspector --attach`.
pub struct IpcClient {
    socket_path: PathBuf,
    conn: Mutex<(BufReader<UnixStream>, UnixStream)>,
}

impl IpcClient {
    pub fn connect(socket_path: &Path) -> Result<Self, WorkspaceError> {
        let stream = UnixStream::connect(socket_path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed connecting to neuroaxis daemon socket '{}': {e}",
                socket_path.display()
            ))
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let write_stream = stream.try_clone().map_err(|e| {
            WorkspaceError::Store(format!("failed cloning IPC Unix stream: {e}"))
        })?;
        Ok(Self {
            socket_path: socket_path.to_path_buf(),
            conn: Mutex::new((BufReader::new(stream), write_stream)),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn request(&self, req: &IpcRequest) -> Result<IpcResponse, WorkspaceError> {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| WorkspaceError::Store("IPC client mutex poisoned".to_string()))?;
        let (ref mut reader, ref mut writer) = *guard;
        write_json_line(writer, req)?;
        let mut resp_line = String::new();
        let n = reader.read_line(&mut resp_line).map_err(|e| {
            WorkspaceError::Store(format!("IPC read error from daemon: {e}"))
        })?;
        if n == 0 {
            return Err(WorkspaceError::Store(
                "daemon closed IPC connection".to_string(),
            ));
        }
        let resp: IpcResponse = serde_json::from_str(resp_line.trim()).map_err(|e| {
            WorkspaceError::Store(format!("invalid IPC response from daemon: {e}"))
        })?;
        if let IpcResponse::Error { message } = resp {
            return Err(WorkspaceError::Store(message));
        }
        Ok(resp)
    }

    pub fn subscribe(
        &self,
        eeg: bool,
        speech: bool,
        motor: bool,
    ) -> Result<IpcSubscription, WorkspaceError> {
        self.subscribe_with_channels(eeg, speech, motor, Vec::new())
    }

    pub fn subscribe_with_channels(
        &self,
        eeg: bool,
        speech: bool,
        motor: bool,
        routed_channels: Vec<DecoderChannelKind>,
    ) -> Result<IpcSubscription, WorkspaceError> {
        self.subscribe_with_options(eeg, speech, motor, false, routed_channels)
    }

    pub fn subscribe_with_options(
        &self,
        eeg: bool,
        speech: bool,
        motor: bool,
        electrical: bool,
        routed_channels: Vec<DecoderChannelKind>,
    ) -> Result<IpcSubscription, WorkspaceError> {
        let stream = UnixStream::connect(&self.socket_path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed opening subscription to '{}': {e}",
                self.socket_path.display()
            ))
        })?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut writer = stream.try_clone().map_err(|e| {
            WorkspaceError::Store(format!("failed cloning subscription stream: {e}"))
        })?;
        let mut reader = BufReader::new(stream);
        write_json_line(
            &mut writer,
            &IpcRequest::Subscribe {
                eeg,
                speech,
                motor,
                electrical,
                routed_channels,
            },
        )?;

        let mut ack = String::new();
        let n = reader.read_line(&mut ack).map_err(|e| {
            WorkspaceError::Store(format!("failed reading subscribe ack: {e}"))
        })?;
        if n == 0 {
            return Err(WorkspaceError::Store(
                "daemon closed subscription before ack".to_string(),
            ));
        }
        match serde_json::from_str::<IpcResponse>(ack.trim()) {
            Ok(IpcResponse::Subscribed) => {}
            Ok(IpcResponse::Error { message }) => return Err(WorkspaceError::Store(message)),
            Ok(other) => {
                return Err(WorkspaceError::Store(format!(
                    "unexpected subscribe response: {other:?}"
                )));
            }
            Err(e) => {
                return Err(WorkspaceError::Store(format!(
                    "invalid subscribe ack: {e}"
                )));
            }
        }

        let _ = reader
            .get_ref()
            .set_read_timeout(Some(Duration::from_millis(120)));

        let (eeg_tx, eeg_rx) = mpsc::channel();
        let (speech_tx, speech_rx) = mpsc::channel();
        let (motor_tx, motor_rx) = mpsc::channel();
        let (elec_tx, electrical_rx) = mpsc::channel();
        let (routed_tx, routed_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let reader_thread = std::thread::Builder::new()
            .name("neuroaxis-ipc-sub".to_string())
            .spawn(move || {
                let mut line = String::new();
                while !stop_flag.load(Ordering::Relaxed) {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if let Ok(ev) = serde_json::from_str::<IpcEvent>(trimmed) {
                                match ev {
                                    IpcEvent::Eeg(pkt) => {
                                        let _ = eeg_tx.send(*pkt);
                                    }
                                    IpcEvent::Speech(sp) => {
                                        let _ = speech_tx.send(sp);
                                    }
                                    IpcEvent::Motor(mc) => {
                                        let _ = motor_tx.send(mc);
                                    }
                                    IpcEvent::Electrical(ef) => {
                                        let _ = elec_tx.send(ef);
                                    }
                                    IpcEvent::Routed(pkt) => {
                                        let _ = routed_tx.send(*pkt);
                                    }
                                }
                            }
                        }
                        Err(e)
                            if e.kind() == ErrorKind::WouldBlock
                                || e.kind() == ErrorKind::TimedOut =>
                        {
                            continue;
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| {
                WorkspaceError::InvalidConfig(format!("failed spawning IPC sub reader: {e}"))
            })?;

        Ok(IpcSubscription {
            eeg_rx,
            speech_rx,
            motor_rx,
            electrical_rx,
            routed_rx,
            stop,
            reader_thread: Some(reader_thread),
        })
    }

    pub fn ping(&self) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::Ping)? {
            IpcResponse::Pong => Ok(()),
            other => Err(WorkspaceError::Store(format!("unexpected ping reply: {other:?}"))),
        }
    }

    pub fn step_and_wait(&self, input: SensoryInput) -> Result<ThoughtState, WorkspaceError> {
        match self.request(&IpcRequest::StepInput { input })? {
            IpcResponse::Thought(t) => Ok(*t),
            other => Err(WorkspaceError::Store(format!(
                "unexpected step reply: {other:?}"
            ))),
        }
    }

    pub fn step_paragraph_and_wait(
        &self,
        lang: LanguageTag,
        text: String,
    ) -> Result<ThoughtState, WorkspaceError> {
        match self.request(&IpcRequest::StepParagraph { lang, text })? {
            IpcResponse::Thought(t) => Ok(*t),
            other => Err(WorkspaceError::Store(format!(
                "unexpected step_paragraph reply: {other:?}"
            ))),
        }
    }

    pub fn send_input(&self, input: SensoryInput) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::SendInput { input })? {
            IpcResponse::Ok => Ok(()),
            other => Err(WorkspaceError::Store(format!(
                "unexpected send_input reply: {other:?}"
            ))),
        }
    }

    pub fn trigger_sleep(&self, ticks: usize) -> Result<ThoughtState, WorkspaceError> {
        match self.request(&IpcRequest::TriggerSleep { ticks })? {
            IpcResponse::Thought(t) => Ok(*t),
            other => Err(WorkspaceError::Store(format!(
                "unexpected trigger_sleep reply: {other:?}"
            ))),
        }
    }

    pub fn set_preferred_lang(&self, lang: LanguageTag) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::SetPreferredLang { lang })? {
            IpcResponse::Ok => Ok(()),
            other => Err(WorkspaceError::Store(format!(
                "unexpected set_preferred_lang reply: {other:?}"
            ))),
        }
    }

    pub fn set_paused(&self, paused: bool) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::SetPaused { paused })? {
            IpcResponse::Ok => Ok(()),
            other => Err(WorkspaceError::Store(format!(
                "unexpected set_paused reply: {other:?}"
            ))),
        }
    }

    pub fn set_tick_hz(&self, tick_hz: f32) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::SetTickHz { tick_hz })? {
            IpcResponse::Ok => Ok(()),
            other => Err(WorkspaceError::Store(format!(
                "unexpected set_tick_hz reply: {other:?}"
            ))),
        }
    }

    pub fn bind_translation(
        &self,
        source_lang: LanguageTag,
        source_word: String,
        target_lang: LanguageTag,
        target_word: String,
        pos_hint: Option<PartOfSpeech>,
    ) -> Result<Option<ConceptId>, WorkspaceError> {
        match self.request(&IpcRequest::BindTranslation {
            source_lang,
            source_word,
            target_lang,
            target_word,
            pos_hint,
        })? {
            IpcResponse::Concept(c) => Ok(c),
            other => Err(WorkspaceError::Store(format!(
                "unexpected bind_translation reply: {other:?}"
            ))),
        }
    }

    pub fn teach_identity(&self, a: ConceptId, b: ConceptId) -> Result<bool, WorkspaceError> {
        match self.request(&IpcRequest::TeachIdentity { a, b })? {
            IpcResponse::Bool(b) => Ok(b),
            other => Err(WorkspaceError::Store(format!(
                "unexpected teach_identity reply: {other:?}"
            ))),
        }
    }

    pub fn resolve_concept_ref(&self, query: &str) -> Result<Option<ConceptId>, WorkspaceError> {
        match self.request(&IpcRequest::ResolveConceptRef {
            query: query.to_string(),
        })? {
            IpcResponse::Concept(c) => Ok(c),
            other => Err(WorkspaceError::Store(format!(
                "unexpected resolve_concept_ref reply: {other:?}"
            ))),
        }
    }

    pub fn record_feedback(
        &self,
        preferred: Option<PolicyActionKind>,
        reward: f32,
    ) -> Result<bool, WorkspaceError> {
        match self.request(&IpcRequest::RecordFeedback { preferred, reward })? {
            IpcResponse::Bool(ok) => Ok(ok),
            other => Err(WorkspaceError::Store(format!(
                "unexpected record_feedback reply: {other:?}"
            ))),
        }
    }

    pub fn query_visual_labels(&self) -> Result<Vec<(ConceptId, String)>, WorkspaceError> {
        match self.request(&IpcRequest::QueryVisualLabels)? {
            IpcResponse::VisualLabels(v) => Ok(v),
            other => Err(WorkspaceError::Store(format!(
                "unexpected query_visual_labels reply: {other:?}"
            ))),
        }
    }

    pub fn query_visual_prototype(&self, cid: ConceptId) -> Result<Option<Vec<f32>>, WorkspaceError> {
        match self.request(&IpcRequest::QueryVisualPrototype { cid })? {
            IpcResponse::Embedding(v) => Ok(v),
            other => Err(WorkspaceError::Store(format!(
                "unexpected query_visual_prototype reply: {other:?}"
            ))),
        }
    }

    pub fn query_concept_embedding(
        &self,
        cid: ConceptId,
        modality: Option<ModalityId>,
    ) -> Result<Option<(ConceptId, String, Vec<f32>)>, WorkspaceError> {
        match self.request(&IpcRequest::QueryConceptEmbedding { cid, modality })? {
            IpcResponse::ConceptEmbedding(v) => Ok(v),
            other => Err(WorkspaceError::Store(format!(
                "unexpected query_concept_embedding reply: {other:?}"
            ))),
        }
    }

    pub fn inspect_word(&self, word: &str) -> Result<Option<ConceptInspection>, WorkspaceError> {
        match self.request(&IpcRequest::InspectWord {
            word: word.to_string(),
        })? {
            IpcResponse::ConceptInspection(v) => Ok(v),
            other => Err(WorkspaceError::Store(format!(
                "unexpected inspect_word reply: {other:?}"
            ))),
        }
    }

    pub fn save_checkpoint(&self) -> Result<String, WorkspaceError> {
        match self.request(&IpcRequest::SaveCheckpoint)? {
            IpcResponse::CheckpointSaved { message } => Ok(message),
            other => Err(WorkspaceError::Store(format!(
                "unexpected save_checkpoint reply: {other:?}"
            ))),
        }
    }

    pub fn stats(&self) -> Result<RuntimeLoopStats, WorkspaceError> {
        match self.request(&IpcRequest::GetStats)? {
            IpcResponse::LoopStats(st) => Ok(st),
            other => Err(WorkspaceError::Store(format!(
                "unexpected stats reply: {other:?}"
            ))),
        }
    }

    pub fn status(&self) -> Result<DaemonStatus, WorkspaceError> {
        match self.request(&IpcRequest::GetStatus)? {
            IpcResponse::Status(st) => Ok(*st),
            other => Err(WorkspaceError::Store(format!(
                "unexpected status reply: {other:?}"
            ))),
        }
    }

    pub fn read_metrics_history(
        &self,
        max_samples: usize,
    ) -> Result<Vec<DaemonMetricSample>, WorkspaceError> {
        match self.request(&IpcRequest::ReadMetricsHistory { max_samples })? {
            IpcResponse::MetricsHistory(samples) => Ok(samples),
            other => Err(WorkspaceError::Store(format!(
                "unexpected read_metrics_history reply: {other:?}"
            ))),
        }
    }

    pub fn enqueue_study_job(&self, job: StudyJobSpec) -> Result<usize, WorkspaceError> {
        match self.request(&IpcRequest::EnqueueStudyJob { job })? {
            IpcResponse::JobEnqueued { queue_len, .. } => Ok(queue_len),
            other => Err(WorkspaceError::Store(format!(
                "unexpected enqueue_study_job reply: {other:?}"
            ))),
        }
    }

    pub fn run_sandboxed_command(
        &self,
        program: &str,
        args: &[String],
    ) -> Result<crate::reasoning::AgentCommandResult, WorkspaceError> {
        match self.request(&IpcRequest::RunSandboxedCommand {
            program: program.to_string(),
            args: args.to_vec(),
        })? {
            IpcResponse::CommandResult {
                allowed,
                exit_code,
                stdout,
                stderr,
                rejection_reason,
            } => Ok(crate::reasoning::AgentCommandResult {
                allowed,
                exit_code,
                stdout,
                stderr,
                rejection_reason,
            }),
            other => Err(WorkspaceError::Store(format!(
                "unexpected run_sandboxed_command reply: {other:?}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_code(
        &self,
        task_name: String,
        lang: CodeLang,
        goal: String,
        template_src: String,
        symbol_table: Vec<String>,
        test_harness: String,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        match self.request(&IpcRequest::SynthesizeCode {
            task_name,
            lang,
            goal,
            template_src,
            symbol_table,
            test_harness,
        })? {
            IpcResponse::CodeSynthesis(out) => Ok(*out),
            other => Err(WorkspaceError::Store(format!(
                "unexpected synthesize_code reply: {other:?}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repair_code(
        &self,
        task_name: String,
        lang: CodeLang,
        goal: String,
        broken_code: String,
        symbol_table: Vec<String>,
        test_harness: String,
    ) -> Result<CodeSynthesisOutcome, WorkspaceError> {
        match self.request(&IpcRequest::RepairCode {
            task_name,
            lang,
            goal,
            broken_code,
            symbol_table,
            test_harness,
        })? {
            IpcResponse::CodeSynthesis(out) => Ok(*out),
            other => Err(WorkspaceError::Store(format!(
                "unexpected repair_code reply: {other:?}"
            ))),
        }
    }

    pub fn latest_camera_frame(
        &self,
    ) -> Result<(CameraTelemetrySnapshot, Option<String>), WorkspaceError> {
        match self.request(&IpcRequest::GetLatestCameraFrame)? {
            IpcResponse::CameraFrame {
                telemetry,
                png_base64,
            } => Ok((telemetry, png_base64)),
            other => Err(WorkspaceError::Store(format!(
                "unexpected latest_camera_frame reply: {other:?}"
            ))),
        }
    }

    pub fn latest_vocoder_output(
        &self,
    ) -> Result<Option<neuroaxis_core::TalkerOutput>, WorkspaceError> {
        match self.request(&IpcRequest::GetLatestVocoderOutput)? {
            IpcResponse::VocoderOutput(out) => Ok(out),
            other => Err(WorkspaceError::Store(format!(
                "unexpected latest_vocoder_output reply: {other:?}"
            ))),
        }
    }

    pub fn shutdown_daemon(&self) -> Result<(), WorkspaceError> {
        match self.request(&IpcRequest::Shutdown)? {
            IpcResponse::Ok => Ok(()),
            other => Err(WorkspaceError::Store(format!(
                "unexpected shutdown reply: {other:?}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::{DaemonConfig, DaemonMetricSample, NeuroaxisDaemon, StudyJobKind, StudyJobSpec};
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::session::{load_live_session, save_live_session};
    use burn::prelude::Device;
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};
    use std::io::Write as IoWrite;

    fn make_daemon_engine(dim: usize) -> CognitiveEngine {
        let device = Device::flex();
        device.seed(31337);
        let cfg = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = seed_english_lexicon(cfg.dim);
        CognitiveEngine::new(model, mem, cfg, device).with_sleep_config(SleepConfig {
            idle_trigger_streak: 6,
            sleep_interval_ticks: 6,
            ..Default::default()
        })
    }

    #[test]
    fn daemon_runs_study_queue_sleeps_checkpoints_and_resumes_cursors_without_duplicates() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_daemon_cursor_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");
        let corpus_path = root.join("study_20.txt");
        fs::create_dir_all(&session_dir).expect("create session dir");

        {
            let mut f = fs::File::create(&corpus_path).expect("create study corpus");
            for i in 0..20 {
                writeln!(f, "the traveler walked toward forest_{i}").expect("write line");
            }
        }

        // Seed initial memory.cbor so incremental WAL + restart reload identically.
        let engine1 = make_daemon_engine(32);
        save_live_session(&engine1, &session_dir).expect("seed base session");

        let mut cfg1 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg1.tick_hz = 40.0;
        cfg1.study_block_items = 2;
        cfg1.sleep_every_study_items = 6;
        cfg1.sleep_ticks = 6;
        cfg1.metrics_every_study_items = 4;
        cfg1.inter_item_yield_ms = 0;
        // Stop early on Daemon #1 before all 20 items finish.
        cfg1.max_epochs = Some(14);
        cfg1.exit_when_queue_empty = true;

        let job = StudyJobSpec {
            job_id: "corpus_20".to_string(),
            kind: StudyJobKind::TextFile {
                path: corpus_path.clone(),
                lang: LanguageTag::en(),
            },
            max_items: None,
        };

        let daemon1 = NeuroaxisDaemon::start(engine1, cfg1, vec![job.clone()]).expect("start daemon 1");
        let summary1 = daemon1.wait_until_stopped().expect("daemon 1 stopped");
        assert!(summary1.wrote_final_checkpoint);
        assert!(
            summary1.items_studied_total > 0 && summary1.items_studied_total < 20,
            "expected partial progress before max_epochs, got {}",
            summary1.items_studied_total
        );
        assert!(!sock_path.exists(), "socket should be unlinked after daemon exit");

        let metrics_raw =
            fs::read_to_string(session_dir.join("metrics.jsonl")).expect("read metrics.jsonl");
        let metric_lines: Vec<&str> = metrics_raw.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(!metric_lines.is_empty(), "expected metrics.jsonl samples");
        let _last_sample: DaemonMetricSample =
            serde_json::from_str(metric_lines.last().expect("last line")).expect("parse metric");

        // Reload saved WAL/base session into Daemon #2 with the same initial_jobs -> must resume from cursor with 0 duplicates!
        let (reloaded_mem, reloaded_fl) = load_live_session(&session_dir)
            .expect("reload session")
            .expect("session exists");
        let device2 = Device::flex();
        device2.seed(31337);
        let ws_cfg2 = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model2 = WorkspaceModel::new(&ws_cfg2, &device2);
        let engine2 = CognitiveEngine::new(model2, reloaded_mem, ws_cfg2, device2)
            .with_frame_learner(reloaded_fl)
            .with_sleep_config(SleepConfig {
                idle_trigger_streak: 6,
                sleep_interval_ticks: 6,
                ..Default::default()
            });

        let mut cfg2 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg2.tick_hz = 40.0;
        cfg2.study_block_items = 4;
        cfg2.sleep_every_study_items = 8;
        cfg2.sleep_ticks = 6;
        cfg2.inter_item_yield_ms = 0;
        cfg2.exit_when_queue_empty = true;

        let daemon2 = NeuroaxisDaemon::start(engine2, cfg2, vec![job]).expect("start daemon 2");
        let summary2 = daemon2.wait_until_stopped().expect("daemon 2 completed");
        assert_eq!(
            summary2.items_studied_total, 20,
            "expected exact 20 total items studied across restart without duplicates"
        );
        assert_eq!(summary2.pending_jobs, 0);
        assert_eq!(summary2.completed_jobs, 1);
        assert!(summary2.sleep_cycles >= 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_ipc_supports_repeated_attach_detach_and_live_streaming() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_daemon_ipc_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");
        fs::create_dir_all(&session_dir).expect("create session dir");

        let engine = make_daemon_engine(32);
        let mut cfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg.tick_hz = 25.0;
        cfg.exit_when_queue_empty = false;

        let daemon = NeuroaxisDaemon::start(engine, cfg, Vec::new()).expect("start daemon");

        // Client 1 attaches, subscribes to live streams, interacts, inspects, and detaches.
        {
            let c1 = IpcClient::connect(&sock_path).expect("connect client 1");
            c1.ping().expect("ping 1");

            // A request that stalls past the server's read timeout is still answered.
            let mut slow = UnixStream::connect(&sock_path).expect("connect slow client");
            slow.set_read_timeout(Some(Duration::from_secs(5))).expect("timeout");
            slow.write_all(b"\"Pi").expect("first half");
            std::thread::sleep(Duration::from_millis(400));
            slow.write_all(b"ng\"\n").expect("second half");
            let mut reply = String::new();
            let mut slow = BufReader::new(slow);
            slow.read_line(&mut reply).expect("reply to slow client");
            assert!(reply.contains("Pong"), "{reply}");

            // Split multi-byte UTF-8 across the server's read timeout must still decode cleanly.
            let msg = "\"Ping\"\n";
            let _ = msg;
            let utf8_req = "{\"InspectWord\":{\"word\":\"café\"}}\n".as_bytes();
            let split_at = utf8_req.iter().position(|&b| b == 0xC3).expect("é lead byte") + 1;
            slow.get_mut().write_all(&utf8_req[..split_at]).expect("utf8 first half");
            std::thread::sleep(Duration::from_millis(250));
            slow.get_mut().write_all(&utf8_req[split_at..]).expect("utf8 second half");
            reply.clear();
            slow.read_line(&mut reply).expect("utf8 reply");
            assert!(reply.ends_with('\n') && !reply.contains("invalid UTF-8"), "{reply}");

            // The error for an unknown request quotes it, which makes a reply of over 200 KB.
            let unknown = format!("\"{}\"\n", "x".repeat(200_000));
            slow.get_mut().write_all(unknown.as_bytes()).expect("long request");
            reply.clear();
            slow.read_line(&mut reply).expect("long reply");
            assert!(reply.len() > 200_000 && reply.ends_with('\n'), "cut at {}", reply.len());

            let sub1 = c1.subscribe(true, true, true).expect("subscribe 1");
            let thought = c1
                .step_and_wait(SensoryInput::Utterance {
                    lang: LanguageTag::en(),
                    text: "the traveler walked toward forest".to_string(),
                })
                .expect("step utterance");
            assert!(thought.epoch >= 1);

            let pt_id = c1
                .bind_translation(
                    LanguageTag::en(),
                    "forest".to_string(),
                    LanguageTag::pt(),
                    "floresta".to_string(),
                    None,
                )
                .expect("bind pt");
            assert!(pt_id.is_some());

            let insp = c1
                .inspect_word("forest")
                .expect("inspect")
                .expect("forest exists");
            assert_eq!(insp.concept_id, pt_id.expect("pt id"));

            let mut saw_eeg = false;
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                if sub1.eeg_rx.recv_timeout(Duration::from_millis(50)).is_ok() {
                    saw_eeg = true;
                    break;
                }
            }
            assert!(saw_eeg, "expected live EegPacket over IPC subscription");

            let st1 = c1.status().expect("status 1");
            assert!(st1.connected_subscribers >= 1);
            assert!(st1.engine.concepts > 0);
        }

        // Daemon must still be alive after Client 1 dropped; Client 2 attaches and triggers sleep + study job + checkpoint.
        {
            let c2 = IpcClient::connect(&sock_path).expect("connect client 2");
            let _ = c2.trigger_sleep(8).expect("trigger sleep");
            let qlen = c2
                .enqueue_study_job(StudyJobSpec {
                    job_id: "inline_check".to_string(),
                    kind: StudyJobKind::TextCorpusInline {
                        lines: vec!["the ocean is deep".to_string()],
                        lang: LanguageTag::en(),
                    },
                    max_items: None,
                })
                .expect("enqueue job");
            assert!(qlen <= 1);
            let msg = c2.save_checkpoint().expect("save checkpoint");
            assert!(msg.contains("seq="));
            let st2 = c2.status().expect("status 2");
            assert!(st2.engine.sleep_cycles >= 1);
        }

        let summary = daemon.shutdown().expect("shutdown daemon");
        assert!(summary.wrote_final_checkpoint);
        assert!(!sock_path.exists(), "socket should be removed cleanly on shutdown");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ipc_selective_routed_channel_subscription_filters_packets() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_ipc_routed_filter_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let sess_dir = root.join("session");
        let sock_path = root.join("routed.sock");

        let device = burn::prelude::Device::flex();
        device.seed(33);
        let dim = 32;
        let ws_cfg = crate::model::WorkspaceConfig {
            dim,
            ..crate::model::WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &device);
        let mem = neuroaxis_memory::seed_english_lexicon(dim);
        let router_cfg = crate::output_router::OutputRouterConfig::for_dim(dim);
        let router_mod = crate::output_router::OutputRouterModule::new(&router_cfg, &device);
        let router_cache =
            crate::output_router::HostOutputRouterCache::from_module(&router_mod, router_cfg)
                .expect("router cache");
        let engine = CognitiveEngine::new(model, mem, ws_cfg, device)
            .with_output_router(router_cache);

        let mut dcfg = crate::daemon::DaemonConfig::for_paths(sess_dir, sock_path.clone());
        dcfg.tick_hz = 25.0;
        let daemon = crate::daemon::NeuroaxisDaemon::start(engine, dcfg, Vec::new())
            .expect("start daemon with router");

        {
            let client = IpcClient::connect(&sock_path).expect("connect");
            let sub_all = client
                .subscribe_with_channels(
                    false,
                    false,
                    false,
                    DecoderChannelKind::builtin_all()
                        .into_iter()
                        .filter(|c| *c != DecoderChannelKind::Silent)
                        .collect(),
                )
                .expect("subscribe all non-silent");
            let sub_custom = client
                .subscribe_with_channels(
                    false,
                    false,
                    false,
                    vec![DecoderChannelKind::Custom("never_routed_custom".to_string())],
                )
                .expect("subscribe unmatched custom");

            let thought = client
                .step_and_wait(SensoryInput::Utterance {
                    lang: LanguageTag::en(),
                    text: "the traveler walked to the beach".to_string(),
                })
                .expect("step");
            assert!(
                !thought.telemetry.router_gates.is_empty(),
                "expected router_gates populated when OutputRouter is attached"
            );

            let mut received_any = false;
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                if let Ok(pkt) = sub_all.routed_rx.recv_timeout(Duration::from_millis(50)) {
                    assert_eq!(pkt.workspace_summary.len(), dim);
                    assert_ne!(pkt.channel, DecoderChannelKind::Silent);
                    received_any = true;
                    break;
                }
            }
            assert!(received_any, "expected routed packet on matching channel subscriber");
            assert!(
                sub_custom
                    .routed_rx
                    .recv_timeout(Duration::from_millis(120))
                    .is_err(),
                "unmatched channel subscriber must receive zero routed packets"
            );
        }

        let _ = daemon.shutdown();
        let _ = fs::remove_dir_all(&root);
    }
}
