//! Model Context Protocol (MCP) JSON-RPC 2.0 stdio proxy bridging AI clients
//! (Antigravity, Claude Code, etc.) to a live [`NeuroaxisDaemon`](crate::daemon::NeuroaxisDaemon)
//! over its local Unix domain socket IPC (`IpcClient`), with disk-backed fallback
//! inspection for offline `metrics.jsonl`, `study_queue.json`, and `cursors.json`.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use neuroaxis_core::{
    CognitiveAction, LanguageTag, PolicyActionKind, SensoryInput, ThoughtState,
};
use neuroaxis_memory::IngestionCursorStore;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::daemon::{
    DaemonMetricSample, DaemonStatus, StudyJobKind, StudyJobSpec, StudyQueueState,
    read_metrics_history,
};
use crate::decoders::{LlmTalkerBridge, LlmTalkerConfig, LlmTalkerEndpoint};
use crate::discourse;
use crate::ipc::IpcClient;
use crate::model::WorkspaceError;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Deserialize)]
struct JsonRpcReq {
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct MetricsHistoryArgs {
    max_samples: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ChatArgs {
    text: String,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    paragraph: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct InspectConceptArgs {
    word: String,
}

#[derive(Debug, Deserialize)]
struct TeachTranslationArgs {
    source_word: String,
    target_word: String,
    #[serde(default)]
    target_lang: Option<String>,
    #[serde(default)]
    source_lang: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TeachIdentityArgs {
    concept_a: String,
    concept_b: String,
}

#[derive(Debug, Deserialize)]
struct FeedbackArgs {
    reward: f32,
    #[serde(default)]
    preferred_action: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TriggerSleepArgs {
    ticks: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct DaemonControlArgs {
    action: String,
    #[serde(default)]
    tick_hz: Option<f32>,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    max_items: Option<usize>,
}

struct ToolDef {
    name: &'static str,
    description: &'static str,
    input_schema: Value,
}

fn tool_definitions() -> Vec<Value> {
    let defs = [
        ToolDef {
            name: "version",
            description: "Report Neuroaxis MCP proxy metadata, target Unix socket/session paths, and whether `neuroaxis daemon` is currently reachable.",
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "status",
            description: "Monitor live `neuroaxis daemon` training, curriculum progress, concept/quarantine/merge counts, per-domain retentions, active study job, and RSS/VRAM usage (falls back to disk telemetry when daemon is offline).",
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "metrics_history",
            description: "Read recent longitudinal samples from `<session_dir>/metrics.jsonl` (via live daemon IPC or offline disk fallback) plus summary training deltas, throughput, rollbacks, and peak RSS/VRAM.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "max_samples": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "description": "Maximum number of tail metric samples to return (default 50, clamped to 1..=500)."
                    }
                },
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "study_queue",
            description: "Inspect active, pending, and completed curriculum/study jobs, per-modality item counts, modality dropout counts, and resumable `cursors.json` offsets.",
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "chat",
            description: "Send a live English or Portuguese message, question, or multi-clause paragraph to `neuroaxis daemon` and return Broca/Q&A conceptual responses, active concepts, recalled associations, surprise, free energy, and actions.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Utterance, question, or multi-clause paragraph to process in live workspace memory."
                    },
                    "lang": {
                        "type": "string",
                        "description": "BCP-47 / short language code (default \"en\", e.g. \"en\" or \"pt\")."
                    },
                    "paragraph": {
                        "type": "boolean",
                        "description": "Force multi-clause paragraph mode (true) or single utterance mode (false). When omitted, auto-detects multi-clause statements while keeping questions single-step for Q&A."
                    }
                },
                "required": ["text"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "inspect_concept",
            description: "Inspect a lexical concept or `C<id>` in live daemon memory: category, part of speech, provisional/nameless flags, gloss definition, typed semantic relations, and nearest associative neighbors.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "Surface word or `C<id>` reference (e.g. \"forest\" or \"C34\")."
                    }
                },
                "required": ["word"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "teach_translation",
            description: "Bind a translation word in another language (e.g. Portuguese) onto the same language-agnostic ConceptId as an existing source word without creating duplicate concepts.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "source_word": { "type": "string", "description": "Existing word in source_lang (default English)." },
                    "target_word": { "type": "string", "description": "Translation surface form to bind in target_lang." },
                    "target_lang": { "type": "string", "description": "Target language code (default \"pt\")." },
                    "source_lang": { "type": "string", "description": "Source language code (default \"en\")." }
                },
                "required": ["source_word", "target_word"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "teach_identity",
            description: "Link two concepts (by surface word or `C<id>`) as referring to the same entity/concept for unification during sleep consolidation.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "concept_a": { "type": "string", "description": "First concept (surface word or `C<id>`)." },
                    "concept_b": { "type": "string", "description": "Second concept (surface word or `C<id>`)." }
                },
                "required": ["concept_a", "concept_b"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "feedback",
            description: "Record reinforcement feedback (`reward` in -1.0..=1.0) and optional preferred Active Inference policy action for the most recent interaction.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "reward": {
                        "type": "number",
                        "minimum": -1.0,
                        "maximum": 1.0,
                        "description": "Scalar reinforcement reward in -1.0..=1.0."
                    },
                    "preferred_action": {
                        "type": "string",
                        "enum": [
                            "internal_ruminate",
                            "ruminate",
                            "focus_association",
                            "focus",
                            "store_episode",
                            "store",
                            "emit_conceptual_response",
                            "emit_response",
                            "respond"
                        ],
                        "description": "Optional preferred policy action to reinforce."
                    }
                },
                "required": ["reward"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "trigger_sleep",
            description: "Trigger immediate offline sleep consolidation ticks (`1..=64`, default `12`) on the running daemon (replay, JEPA/policy plasticity, perceptual adapter updates, retention gate verification).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "ticks": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "description": "Number of consecutive sleep consolidation ticks (default 12, clamped 1..=64)."
                    }
                },
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "save_checkpoint",
            description: "Persist an incremental WAL delta, cursors, and neural weights checkpoint on the running daemon.",
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "daemon_control",
            description: "Control the running `neuroaxis daemon` loop: pause, resume, set_tick_hz, set_lang, enqueue_text_file, or cleanly shutdown.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["pause", "resume", "set_tick_hz", "set_lang", "enqueue_text_file", "shutdown"],
                        "description": "Control command to execute."
                    },
                    "tick_hz": {
                        "type": "number",
                        "description": "Target loop tick rate in Hz (required for `set_tick_hz`, must be > 0)."
                    },
                    "lang": {
                        "type": "string",
                        "description": "Language tag (`en`, `pt`, etc.) for `set_lang` or optional language for `enqueue_text_file`."
                    },
                    "path": {
                        "type": "string",
                        "description": "Path to `.txt` or `.jsonl` file (required for `enqueue_text_file`)."
                    },
                    "job_id": {
                        "type": "string",
                        "description": "Optional unique job ID for `enqueue_text_file`."
                    },
                    "max_items": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional max item cap for `enqueue_text_file`."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "synthesize_code",
            description: "Synthesize a scoped function in any language registered in config/code_langs.json using Neuroaxis's unified 136.5M DedicatedNeuralRealizer (EmitCodeEdit) + sandboxed CodeLangRegistry verification.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "lang": { "type": "string", "description": "Target language ID or alias from config/code_langs.json (e.g. rust, python, typescript, javascript, go, zig, html, css)." },
                    "goal": { "type": "string", "description": "Natural-language specification of the function body to synthesize." },
                    "template_src": { "type": "string", "description": "Source template containing a scoped AST hole (e.g. `/*HOLE:expr_body:16*/`)." },
                    "symbol_table": { "type": "array", "items": { "type": "string" }, "description": "In-scope variable identifiers for Plane-3 verbatim copy." },
                    "test_harness": { "type": "string", "description": "Optional language test harness to verify synthesis." },
                    "task_name": { "type": "string", "description": "Optional label for telemetry." }
                },
                "required": ["lang", "goal", "template_src"],
                "additionalProperties": false
            }),
        },
        ToolDef {
            name: "repair_code",
            description: "Auto-localize and repair a failing scoped function in any language registered in config/code_langs.json using Neuroaxis's unified 136.5M DedicatedNeuralRealizer (EmitCodeEdit) + sandboxed diagnostics.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "lang": { "type": "string", "description": "Target language ID or alias from config/code_langs.json (e.g. rust, python, typescript, javascript, go, zig, html, css)." },
                    "goal": { "type": "string", "description": "Intended specification of the function." },
                    "broken_code": { "type": "string", "description": "Raw broken function source (no manual holes required)." },
                    "symbol_table": { "type": "array", "items": { "type": "string" }, "description": "In-scope variable identifiers for Plane-3 verbatim copy." },
                    "test_harness": { "type": "string", "description": "Optional test harness that triggers failure diagnostics." },
                    "task_name": { "type": "string", "description": "Optional label for telemetry." }
                },
                "required": ["lang", "goal", "broken_code"],
                "additionalProperties": false
            }),
        },
    ];

    defs.into_iter()
        .map(|d| {
            json!({
                "name": d.name,
                "description": d.description,
                "inputSchema": d.input_schema
            })
        })
        .collect()
}

/// Zero-GPU-overhead JSON-RPC 2.0 MCP proxy talking to `neuroaxis daemon` via [`IpcClient`]
/// and falling back to session disk artifacts (`metrics.jsonl`, `study_queue.json`, `cursors.json`)
/// when the daemon is offline.
pub struct NeuroaxisMcpProxy {
    socket_path: PathBuf,
    session_dir: PathBuf,
    client: Option<IpcClient>,
    talker: Option<LlmTalkerBridge>,
    broca_realizer: Option<crate::thought_realizer::LocalBrocaRealizer>,
}

impl NeuroaxisMcpProxy {
    pub fn new(socket_path: PathBuf, session_dir: PathBuf) -> Self {
        Self {
            socket_path,
            session_dir,
            client: None,
            talker: None,
            broca_realizer: None,
        }
    }

    /// Attaches an optional local OpenAI-compatible Broca realizer endpoint so MCP `chat` can
    /// transform `ThoughtIR` into fluid natural prose without mutating memory or core state.
    pub fn with_broca_endpoint(
        mut self,
        endpoint: crate::thought_realizer::LocalBrocaEndpoint,
    ) -> Self {
        self.broca_realizer = Some(crate::thought_realizer::LocalBrocaRealizer::new(
            crate::thought_realizer::LocalBrocaConfig::for_endpoint(endpoint),
        ));
        self
    }

    /// Attaches an optional external [`LlmTalkerEndpoint`] so MCP `chat` returns both native
    /// Broca v2 output and Talker verbalization (with automatic Broca v2 failover).
    pub fn with_talker_endpoint(mut self, endpoint: LlmTalkerEndpoint) -> Self {
        self.talker = Some(LlmTalkerBridge::new(LlmTalkerConfig {
            endpoint,
            ..LlmTalkerConfig::default()
        }));
        self
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    /// Serves newline-delimited JSON-RPC 2.0 MCP messages over `stdin` / `stdout` until EOF.
    pub fn serve_stdio(&mut self) -> Result<(), String> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let mut out = stdout.lock();

        for line_res in stdin.lock().lines() {
            let line = line_res.map_err(|e| format!("MCP stdin read error: {e}"))?;
            if let Some(reply) = self.handle_line(&line) {
                out.write_all(reply.as_bytes())
                    .and_then(|_| out.write_all(b"\n"))
                    .and_then(|_| out.flush())
                    .map_err(|e| format!("MCP stdout write error: {e}"))?;
            }
        }
        Ok(())
    }

    /// Processes a single JSON-RPC 2.0 request line, returning `None` for notifications.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req: JsonRpcReq = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                return Some(
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("parse error: {e}") }
                    })
                    .to_string(),
                );
            }
        };

        // Notifications omit `id` and must receive no reply.
        let id = req.id?;

        let response = match req.method.as_str() {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {
                        "name": "neuroaxis-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "capabilities": {
                        "tools": {},
                        "resources": {}
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => self.handle_tool_call(id, req.params),
            "resources/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resources": [
                        {
                            "uri": "neuroaxis://status",
                            "name": "Daemon Live Status",
                            "description": "Live `neuroaxis daemon` cognitive engine, study progress, per-domain retention, and memory snapshot (or offline disk fallback).",
                            "mimeType": "application/json"
                        },
                        {
                            "uri": "neuroaxis://metrics/recent",
                            "name": "Recent Training Metrics",
                            "description": "Recent `metrics.jsonl` longitudinal training samples and summarized trend deltas.",
                            "mimeType": "application/json"
                        },
                        {
                            "uri": "neuroaxis://study/queue",
                            "name": "Study Queue & Cursors",
                            "description": "Active, pending, and completed curriculum/study jobs alongside resumable `cursors.json` progress.",
                            "mimeType": "application/json"
                        }
                    ]
                }
            }),
            "resources/read" => self.handle_resource_read(id, req.params),
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {other}") }
            }),
        };

        Some(response.to_string())
    }

    fn with_client<T, F>(&mut self, op: F) -> Result<T, String>
    where
        F: Fn(&IpcClient) -> Result<T, WorkspaceError>,
    {
        if self.client.is_none() {
            let client = IpcClient::connect(&self.socket_path).map_err(|e| {
                format!(
                    "neuroaxis daemon is not reachable at '{}': {e}. Start live training/service with `neuroaxis-cli daemon --curriculum` (or check `--socket` / `NEUROAXIS_SOCKET`).",
                    self.socket_path.display()
                )
            })?;
            self.client = Some(client);
        }

        if let Some(ref client) = self.client {
            if let Ok(res) = op(client) {
                return Ok(res);
            }
        }

        // Reconnect once in case the daemon restarted and rebound the socket.
        self.client = None;
        let fresh = IpcClient::connect(&self.socket_path).map_err(|e| {
            format!(
                "neuroaxis daemon is not reachable at '{}': {e}. Start live training/service with `neuroaxis-cli daemon --curriculum` (or check `--socket` / `NEUROAXIS_SOCKET`).",
                self.socket_path.display()
            )
        })?;
        match op(&fresh) {
            Ok(res) => {
                self.client = Some(fresh);
                Ok(res)
            }
            Err(err) => Err(err.to_string()),
        }
    }

    fn probe_status_optional(&mut self) -> Option<DaemonStatus> {
        self.with_client(|c| c.status()).ok()
    }

    fn handle_tool_call(&mut self, id: Value, params: Value) -> Value {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": "missing tool `name`" }
            });
        };
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        match self.dispatch_tool(name, args) {
            Ok(payload) => match text_content(payload) {
                Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
                Err(msg) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "isError": true,
                        "content": [{ "type": "text", "text": msg }]
                    }
                }),
            },
            Err(msg) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "isError": true,
                    "content": [{ "type": "text", "text": msg }]
                }
            }),
        }
    }

    fn handle_resource_read(&mut self, id: Value, params: Value) -> Value {
        let Some(uri) = params.get("uri").and_then(Value::as_str) else {
            return json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": "missing resource `uri`" }
            });
        };

        let res = match uri {
            "neuroaxis://status" => self.tool_status(),
            "neuroaxis://metrics/recent" => self.tool_metrics_history(json!({ "max_samples": 50 })),
            "neuroaxis://study/queue" => self.tool_study_queue(),
            _ => Err(format!("unknown resource URI `{uri}`")),
        };

        match res {
            Ok(val) => match serde_json::to_string_pretty(&val) {
                Ok(text) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text
                        }]
                    }
                }),
                Err(e) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32603, "message": format!("serialization error: {e}") }
                }),
            },
            Err(msg) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": msg }
            }),
        }
    }

    fn dispatch_tool(&mut self, name: &str, args: Value) -> Result<Value, String> {
        match name {
            "version" => self.tool_version(),
            "status" => self.tool_status(),
            "metrics_history" => self.tool_metrics_history(args),
            "study_queue" => self.tool_study_queue(),
            "chat" => self.tool_chat(args),
            "inspect_concept" => self.tool_inspect_concept(args),
            "teach_translation" => self.tool_teach_translation(args),
            "teach_identity" => self.tool_teach_identity(args),
            "feedback" => self.tool_feedback(args),
            "trigger_sleep" => self.tool_trigger_sleep(args),
            "save_checkpoint" => self.tool_save_checkpoint(),
            "daemon_control" => self.tool_daemon_control(args),
            "synthesize_code" => self.tool_synthesize_code(args),
            "repair_code" => self.tool_repair_code(args),
            other => Err(format!("unknown tool `{other}`")),
        }
    }

    fn tool_version(&mut self) -> Result<Value, String> {
        let status = self.probe_status_optional();
        let daemon_running = status.is_some();
        let live_summary = status.as_ref().map(format_status_line);
        Ok(json!({
            "server": "neuroaxis-mcp",
            "crate_version": env!("CARGO_PKG_VERSION"),
            "protocol_version": MCP_PROTOCOL_VERSION,
            "daemon_running": daemon_running,
            "socket_path": self.socket_path.display().to_string(),
            "session_dir": self.session_dir.display().to_string(),
            "live_summary": live_summary
        }))
    }

    fn tool_status(&mut self) -> Result<Value, String> {
        if let Some(status) = self.probe_status_optional() {
            let summary = format_status_line(&status);
            return Ok(json!({
                "daemon_running": true,
                "summary": summary,
                "status": status
            }));
        }

        let offline_queue = StudyQueueState::load_json(&self.session_dir.join("study_queue.json"))
            .ok();
        let latest_metric = read_metrics_history(&self.session_dir, 1)
            .ok()
            .and_then(|v| v.into_iter().last());
        Ok(json!({
            "daemon_running": false,
            "socket_path": self.socket_path.display().to_string(),
            "session_dir": self.session_dir.display().to_string(),
            "offline_queue": offline_queue,
            "latest_metric": latest_metric,
            "hint": format!(
                "No daemon listening at '{}'. Launch `neuroaxis-cli daemon --curriculum` (or point `NEUROAXIS_SOCKET` / `--socket` to a running socket).",
                self.socket_path.display()
            )
        }))
    }

    fn tool_metrics_history(&mut self, args: Value) -> Result<Value, String> {
        let parsed: MetricsHistoryArgs = if args.is_null() {
            MetricsHistoryArgs::default()
        } else {
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?
        };
        let max_samples = parsed.max_samples.unwrap_or(50).clamp(1, 500);

        let (source, samples) = match self.with_client(|c| c.read_metrics_history(max_samples)) {
            Ok(s) => ("live_ipc", s),
            Err(_) => {
                let disk = read_metrics_history(&self.session_dir, max_samples)
                    .map_err(|e| e.to_string())?;
                ("disk_fallback", disk)
            }
        };

        let trend = compute_metrics_trend(&samples);
        Ok(json!({
            "source": source,
            "session_dir": self.session_dir.display().to_string(),
            "max_samples": max_samples,
            "trend": trend,
            "samples": samples
        }))
    }

    fn tool_study_queue(&mut self) -> Result<Value, String> {
        let live_status = self.probe_status_optional();
        let disk_queue = StudyQueueState::load_json(&self.session_dir.join("study_queue.json"))
            .map_err(|e| e.to_string())?;
        let cursors = IngestionCursorStore::load_json(&self.session_dir.join("cursors.json"))
            .map_err(|e| e.to_string())?;

        let pending_jobs: Vec<Value> = disk_queue
            .pending
            .iter()
            .map(summarize_study_job)
            .collect();

        let (active_job, pending_count, completed_count, items_total, modality_counts, dropout_applied) =
            if let Some(ref st) = live_status {
                (
                    st.active_job.clone(),
                    st.pending_jobs,
                    st.completed_jobs,
                    st.items_studied_total,
                    st.modality_counts.clone(),
                    st.modality_dropout_applied,
                )
            } else {
                (
                    None,
                    disk_queue.pending.len(),
                    disk_queue.completed_ids.len(),
                    disk_queue.items_studied_total,
                    disk_queue.modality_counts.clone(),
                    disk_queue.modality_dropout_applied,
                )
            };

        Ok(json!({
            "daemon_running": live_status.is_some(),
            "session_dir": self.session_dir.display().to_string(),
            "active_job": active_job,
            "pending_jobs_count": pending_count,
            "completed_jobs_count": completed_count,
            "items_studied_total": items_total,
            "modality_counts": modality_counts,
            "modality_dropout_applied": dropout_applied,
            "pending_jobs": pending_jobs,
            "completed_ids": disk_queue.completed_ids,
            "cursors": cursors.cursors
        }))
    }

    fn tool_chat(&mut self, args: Value) -> Result<Value, String> {
        let parsed: ChatArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err("chat `text` must not be empty".to_string());
        }
        let lang_str = parsed
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("en");
        let lang = LanguageTag::new(lang_str);

        let use_paragraph = match parsed.paragraph {
            Some(flag) => flag,
            None => !trimmed.ends_with('?') && discourse::segment_clauses(&trimmed).len() > 1,
        };

        let thought = if use_paragraph {
            let text_clone = trimmed.clone();
            let lang_clone = lang.clone();
            self.with_client(|c| c.step_paragraph_and_wait(lang_clone.clone(), text_clone.clone()))?
        } else {
            let input = SensoryInput::Utterance {
                lang: lang.clone(),
                text: trimmed.clone(),
            };
            self.with_client(|c| c.step_and_wait(input.clone()))?
        };

        let talker_json = self
            .talker
            .as_mut()
            .and_then(|tb| tb.verbalize_thought(&thought))
            .or_else(|| {
                self.with_client(|c| c.latest_vocoder_output())
                    .ok()
                    .flatten()
                    .filter(|v| v.epoch == thought.epoch && !v.text.trim().is_empty())
            })
            .map(|out| {
                json!({
                    "source": format!("{:?}", out.source),
                    "text": out.text,
                    "latency_ms": out.latency_ms,
                    "fallback_reason": out.fallback_reason
                })
            });

        let thought_ir_json = thought.telemetry.thought_ir.as_ref();
        let thought_ir_sexpr = thought_ir_json.map(|ir| ir.to_sexpr());
        let (realized_text, realizer_json) = match (self.broca_realizer.as_ref(), thought_ir_json) {
            (Some(realizer), Some(ir)) => {
                use crate::thought_realizer::ThoughtIrRealizer;
                match realizer.realize(ir) {
                    Ok(ut) => (
                        Some(ut.text.clone()),
                        Some(json!({
                            "backend": format!("{:?}", ut.backend),
                            "text": ut.text,
                            "latency_ms": ut.latency_ms,
                            "faithful": ut.faithfulness.faithful,
                            "warnings": ut.faithfulness.warnings,
                            "fallback_reason": ut.fallback_reason,
                        })),
                    ),
                    Err(err) => (
                        None,
                        Some(json!({
                            "error": err.to_string(),
                        })),
                    ),
                }
            }
            _ => (None, None),
        };

        Ok(json!({
            "mode": if use_paragraph { "paragraph" } else { "utterance" },
            "input": { "lang": lang.as_str(), "text": trimmed },
            "talker": talker_json,
            "thought_ir": thought_ir_json,
            "thought_ir_sexpr": thought_ir_sexpr,
            "realized_text": realized_text,
            "realizer": realizer_json,
            "thought": format_thought_summary(&thought)
        }))
    }

    fn tool_inspect_concept(&mut self, args: Value) -> Result<Value, String> {
        let parsed: InspectConceptArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let query = parsed.word.trim().to_string();
        if query.is_empty() {
            return Err("`word` must not be empty".to_string());
        }

        let inspection = self.with_client(|c| c.inspect_word(&query))?;
        match inspection {
            Some(info) => Ok(json!({
                "found": true,
                "query": query,
                "inspection": info
            })),
            None => Ok(json!({
                "found": false,
                "query": query
            })),
        }
    }

    fn tool_teach_translation(&mut self, args: Value) -> Result<Value, String> {
        let parsed: TeachTranslationArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let src_word = parsed.source_word.trim().to_string();
        let tgt_word = parsed.target_word.trim().to_string();
        if src_word.is_empty() || tgt_word.is_empty() {
            return Err("`source_word` and `target_word` must not be empty".to_string());
        }
        let src_lang = LanguageTag::new(
            parsed
                .source_lang
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("en"),
        );
        let tgt_lang = LanguageTag::new(
            parsed
                .target_lang
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("pt"),
        );

        let cid = self.with_client(|c| {
            c.bind_translation(
                src_lang.clone(),
                src_word.clone(),
                tgt_lang.clone(),
                tgt_word.clone(),
                None,
            )
        })?;

        Ok(json!({
            "bound": cid.is_some(),
            "concept_id": cid,
            "source": { "lang": src_lang.as_str(), "word": src_word },
            "target": { "lang": tgt_lang.as_str(), "word": tgt_word }
        }))
    }

    fn tool_teach_identity(&mut self, args: Value) -> Result<Value, String> {
        let parsed: TeachIdentityArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let q_a = parsed.concept_a.trim().to_string();
        let q_b = parsed.concept_b.trim().to_string();
        if q_a.is_empty() || q_b.is_empty() {
            return Err("`concept_a` and `concept_b` must not be empty".to_string());
        }

        let (cid_a, cid_b, linked) = self.with_client(|c| {
            let a = c.resolve_concept_ref(&q_a)?;
            let b = c.resolve_concept_ref(&q_b)?;
            match (a, b) {
                (Some(ca), Some(cb)) => {
                    let ok = c.teach_identity(ca, cb)?;
                    Ok((Some(ca), Some(cb), ok))
                }
                _ => Ok((a, b, false)),
            }
        })?;

        match (cid_a, cid_b) {
            (Some(ca), Some(cb)) => Ok(json!({
                "linked": linked,
                "concept_a": { "query": q_a, "concept_id": ca },
                "concept_b": { "query": q_b, "concept_id": cb },
                "note": "Sleep consolidation will unify compatible identity-linked concepts."
            })),
            _ => Err(format!(
                "could not resolve concept references: concept_a='{}' -> {:?}, concept_b='{}' -> {:?}",
                q_a, cid_a, q_b, cid_b
            )),
        }
    }

    fn tool_feedback(&mut self, args: Value) -> Result<Value, String> {
        let parsed: FeedbackArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        if !parsed.reward.is_finite() {
            return Err("`reward` must be a finite number".to_string());
        }
        let reward = parsed.reward.clamp(-1.0, 1.0);
        let preferred = match parsed.preferred_action.as_deref() {
            Some(raw) => Some(parse_policy_action(raw)?),
            None => None,
        };

        let recorded = self.with_client(|c| c.record_feedback(preferred, reward))?;
        Ok(json!({
            "recorded": recorded,
            "reward": reward,
            "preferred_action": preferred.map(|p| p.label())
        }))
    }

    fn tool_trigger_sleep(&mut self, args: Value) -> Result<Value, String> {
        let parsed: TriggerSleepArgs = if args.is_null() {
            TriggerSleepArgs::default()
        } else {
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?
        };
        let ticks = parsed.ticks.unwrap_or(12).clamp(1, 64);

        let thought = self.with_client(|c| c.trigger_sleep(ticks))?;
        Ok(json!({
            "sleep_ticks_requested": ticks,
            "thought": format_thought_summary(&thought)
        }))
    }

    fn tool_save_checkpoint(&mut self) -> Result<Value, String> {
        let report = self.with_client(|c| c.save_checkpoint())?;
        Ok(json!({
            "saved": true,
            "report": report
        }))
    }

    fn tool_synthesize_code(&mut self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct SynthArgs {
            lang: String,
            goal: String,
            template_src: String,
            #[serde(default)]
            symbol_table: Vec<String>,
            #[serde(default)]
            test_harness: String,
            #[serde(default)]
            task_name: Option<String>,
        }
        let parsed: SynthArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let lang = parse_code_lang(&parsed.lang)?;
        let task_name = parsed
            .task_name
            .unwrap_or_else(|| "mcp_synthesize".to_string());
        let outcome = self.with_client(|c| {
            c.synthesize_code(
                task_name.clone(),
                lang.clone(),
                parsed.goal.clone(),
                parsed.template_src.clone(),
                parsed.symbol_table.clone(),
                parsed.test_harness.clone(),
            )
        })?;
        Ok(json!({ "outcome": outcome }))
    }

    fn tool_repair_code(&mut self, args: Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct RepairArgs {
            lang: String,
            goal: String,
            broken_code: String,
            #[serde(default)]
            symbol_table: Vec<String>,
            #[serde(default)]
            test_harness: String,
            #[serde(default)]
            task_name: Option<String>,
        }
        let parsed: RepairArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let lang = parse_code_lang(&parsed.lang)?;
        let task_name = parsed
            .task_name
            .unwrap_or_else(|| "mcp_repair".to_string());
        let outcome = self.with_client(|c| {
            c.repair_code(
                task_name.clone(),
                lang.clone(),
                parsed.goal.clone(),
                parsed.broken_code.clone(),
                parsed.symbol_table.clone(),
                parsed.test_harness.clone(),
            )
        })?;
        Ok(json!({ "outcome": outcome }))
    }

    fn tool_daemon_control(&mut self, args: Value) -> Result<Value, String> {
        let parsed: DaemonControlArgs =
            serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let action = parsed.action.trim().to_ascii_lowercase();

        match action.as_str() {
            "pause" => {
                self.with_client(|c| c.set_paused(true))?;
                Ok(json!({ "ok": true, "action": "pause", "paused": true }))
            }
            "resume" => {
                self.with_client(|c| c.set_paused(false))?;
                Ok(json!({ "ok": true, "action": "resume", "paused": false }))
            }
            "set_tick_hz" => {
                let hz = parsed
                    .tick_hz
                    .ok_or_else(|| "`tick_hz` is required for action `set_tick_hz`".to_string())?;
                if !hz.is_finite() || hz <= 0.0 {
                    return Err("`tick_hz` must be a finite number > 0".to_string());
                }
                self.with_client(|c| c.set_tick_hz(hz))?;
                Ok(json!({ "ok": true, "action": "set_tick_hz", "tick_hz": hz }))
            }
            "set_lang" => {
                let raw_lang = parsed
                    .lang
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "`lang` is required for action `set_lang`".to_string())?;
                let lang = LanguageTag::new(raw_lang);
                self.with_client(|c| c.set_preferred_lang(lang.clone()))?;
                Ok(json!({ "ok": true, "action": "set_lang", "lang": lang.as_str() }))
            }
            "enqueue_text_file" => {
                let raw_path = parsed
                    .path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "`path` is required for action `enqueue_text_file`".to_string()
                    })?;
                let path = PathBuf::from(raw_path);
                let lang = LanguageTag::new(
                    parsed
                        .lang
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("en"),
                );
                let job_id = parsed
                    .job_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        format!(
                            "mcp_text:{}:{:08x}",
                            lang.as_str(),
                            neuroaxis_core::stable_hash(path.to_string_lossy().as_bytes()) as u32
                        )
                    });
                let spec = StudyJobSpec {
                    job_id: job_id.clone(),
                    kind: StudyJobKind::TextFile {
                        path: path.clone(),
                        lang: lang.clone(),
                    },
                    max_items: parsed.max_items.map(|n| n.max(1)),
                };
                let queue_len = self.with_client(|c| c.enqueue_study_job(spec.clone()))?;
                Ok(json!({
                    "ok": true,
                    "action": "enqueue_text_file",
                    "job_id": job_id,
                    "path": path.display().to_string(),
                    "lang": lang.as_str(),
                    "max_items": spec.max_items,
                    "queue_len": queue_len
                }))
            }
            "shutdown" => {
                self.with_client(|c| c.shutdown_daemon())?;
                self.client = None;
                Ok(json!({ "ok": true, "action": "shutdown", "daemon_stopped": true }))
            }
            other => Err(format!("unsupported daemon_control action `{other}`")),
        }
    }
}

fn text_content(payload: Value) -> Result<Value, String> {
    let pretty =
        serde_json::to_string_pretty(&payload).map_err(|e| format!("JSON encode error: {e}"))?;
    Ok(json!({
        "content": [{ "type": "text", "text": pretty }]
    }))
}

fn parse_policy_action(raw: &str) -> Result<PolicyActionKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ruminate" | "internal_ruminate" => Ok(PolicyActionKind::InternalRuminate),
        "focus" | "focus_association" => Ok(PolicyActionKind::FocusAssociation),
        "store" | "store_episode" => Ok(PolicyActionKind::StoreEpisode),
        "respond" | "emit" | "emit_response" | "emit_conceptual_response" => {
            Ok(PolicyActionKind::EmitConceptualResponse)
        }
        other => Err(format!(
            "unknown `preferred_action` '{other}' (expected ruminate, focus, store, or respond)"
        )),
    }
}

fn format_status_line(st: &DaemonStatus) -> String {
    let e = &st.engine;
    let worst = st
        .engine
        .worst_domain_retention
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "-".to_string());
    let j1_state = if st.jepa1_snapshot.dormant {
        "dormant"
    } else {
        "active"
    };
    let r_state = if st.enable_realizer || e.has_code_realizer {
        "on"
    } else {
        "off"
    };
    format!(
        "epoch={} | sleeps={} | core={}({}s,{:?},T={}) | jepa1={}(ticks={}) | realizer={} | concepts={} (nameless={}, merged={}, quar={}) | rb={} worst_dom={:?}:{} | active={:?} | pending={} done={} items={} | step={:.2}ms | rss={:.1}MiB vram={:.2}MiB",
        e.epoch,
        e.sleep_cycles,
        e.workspace_profile,
        e.num_slots,
        e.execution_mode,
        e.last_think_steps,
        j1_state,
        st.jepa1_snapshot.ticks,
        r_state,
        e.concepts,
        e.nameless,
        e.merged,
        e.quarantined,
        e.retention_rollbacks,
        e.worst_domain,
        worst,
        st.active_job,
        st.pending_jobs,
        st.completed_jobs,
        st.items_studied_total,
        st.loop_stats.steady_step_ms,
        st.rss_mib,
        e.vram_mib,
    )
}

fn parse_code_lang(raw: &str) -> Result<String, String> {
    let verifier = crate::code_sandbox::SandboxedCodeVerifier::new();
    let needle = raw.trim().to_ascii_lowercase();
    if let Some(spec) = verifier.registry().get(&needle) {
        return Ok(spec.id.to_ascii_lowercase());
    }
    let supported: Vec<&str> = verifier
        .registry()
        .specs()
        .iter()
        .map(|s| s.id.as_str())
        .collect();
    Err(format!(
        "unsupported lang '{needle}' (registered: {})",
        supported.join("|")
    ))
}

fn format_thought_summary(thought: &ThoughtState) -> Value {
    let tel = &thought.telemetry;
    let responses: Vec<Value> = tel
        .actions
        .iter()
        .filter_map(|a| match a {
            CognitiveAction::EmitConceptualResponse {
                active_concepts,
                summary,
            } => Some(json!({
                "kind": "conceptual_response",
                "summary": summary,
                "active_concepts": active_concepts
            })),
            CognitiveAction::AskQuestion {
                target,
                question,
                uncertainty,
            } => Some(json!({
                "kind": "ask_question",
                "target": target,
                "question": question,
                "uncertainty": uncertainty
            })),
            _ => None,
        })
        .collect();

    let active_concepts: Vec<Value> = tel
        .active_concepts
        .iter()
        .take(8)
        .map(|(cid, label, score)| json!({ "id": cid, "label": label, "score": score }))
        .collect();

    let recalled_associations: Vec<Value> = tel
        .recalled_associations
        .iter()
        .take(8)
        .map(|(cid, label, score)| json!({ "id": cid, "label": label, "score": score }))
        .collect();

    let active_specialists: Vec<Value> = tel
        .active_specialists
        .iter()
        .map(|(kind, w)| json!({ "specialist": format!("{kind:?}"), "weight": w }))
        .collect();

    let active_dynamic_specialists: Vec<Value> = tel
        .active_dynamic_specialists
        .iter()
        .map(|(id, name, w)| json!({ "id": id, "name": name, "weight": w }))
        .collect();

    let policy_probs: Vec<Value> = tel
        .policy_probs
        .iter()
        .map(|(kind, p)| json!({ "action": kind.label(), "prob": p }))
        .collect();

    let sleep_events: Vec<Value> = tel
        .actions
        .iter()
        .filter(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                    | CognitiveAction::SleepRetentionCheck { .. }
                    | CognitiveAction::UnifyConcepts { .. }
                    | CognitiveAction::MaterializeCategory { .. }
                    | CognitiveAction::SpawnSpecialist { .. }
                    | CognitiveAction::PruneSpecialist { .. }
                    | CognitiveAction::PruneQuarantine { .. }
            )
        })
        .cloned()
        .map(|a| serde_json::to_value(a).unwrap_or(Value::Null))
        .collect();

    let actions: Vec<Value> = tel
        .actions
        .iter()
        .cloned()
        .map(|a| serde_json::to_value(a).unwrap_or(Value::Null))
        .collect();

    let router_gates: Vec<Value> = tel
        .router_gates
        .iter()
        .take(4)
        .map(|(ch, prob)| json!({ "channel": ch.label(), "prob": prob }))
        .collect();

    json!({
        "epoch": thought.epoch,
        "elapsed_ms": thought.elapsed_ms,
        "step_latency_ms": thought.step_latency_ms,
        "preferred_lang": thought.preferred_lang.as_str(),
        "is_idle": thought.is_idle,
        "is_inner_voice": tel.is_inner_voice,
        "is_imagination": tel.is_imagination,
        "idle_streak": thought.idle_streak,
        "sleep_cycles": thought.sleep_cycles,
        "input_summary": tel.input_summary,
        "responses": responses,
        "active_concepts": active_concepts,
        "recalled_associations": recalled_associations,
        "workspace_energy": tel.workspace_energy,
        "prediction_surprise": tel.prediction_surprise,
        "free_energy": tel.free_energy,
        "epistemic_dispersion": tel.epistemic_dispersion,
        "aleatoric_spread": tel.aleatoric_spread,
        "active_specialists": active_specialists,
        "active_dynamic_specialists": active_dynamic_specialists,
        "policy_probs": policy_probs,
        "router_gates": router_gates,
        "sleep_events": sleep_events,
        "actions": actions,
        "memory_stats": thought.memory_stats,
        "thought_ir": tel.thought_ir,
        "thought_ir_sexpr": tel.thought_ir.as_ref().map(|ir| ir.to_sexpr())
    })
}

fn summarize_study_job(job: &StudyJobSpec) -> Value {
    let kind_summary = match &job.kind {
        StudyJobKind::TextFile { path, lang } => json!({
            "type": "text_file",
            "path": path.display().to_string(),
            "lang": lang.as_str()
        }),
        StudyJobKind::TextCorpusInline { lines, lang } => json!({
            "type": "text_corpus_inline",
            "line_count": lines.len(),
            "lang": lang.as_str()
        }),
        StudyJobKind::ImageFile {
            path,
            caption,
            lang,
        } => json!({
            "type": "image_file",
            "path": path.display().to_string(),
            "caption": caption,
            "lang": lang.as_str()
        }),
        StudyJobKind::AudioFile { path, label, lang } => json!({
            "type": "audio_file",
            "path": path.display().to_string(),
            "label": label,
            "lang": lang.as_str()
        }),
        StudyJobKind::TelemetryCsv { path } => json!({
            "type": "telemetry_csv",
            "path": path.display().to_string()
        }),
        StudyJobKind::CurriculumStream { source } => json!({
            "type": "curriculum_stream",
            "source": source
        }),
    };
    json!({
        "job_id": job.job_id,
        "max_items": job.max_items,
        "kind": kind_summary
    })
}

fn compute_metrics_trend(samples: &[DaemonMetricSample]) -> Value {
    let Some(first) = samples.first() else {
        return json!({
            "sample_count": 0
        });
    };
    let latest = samples.last().unwrap_or(first);

    let elapsed_secs = latest
        .timestamp_unix_secs
        .saturating_sub(first.timestamp_unix_secs);
    let epoch_delta = latest.epoch.saturating_sub(first.epoch);
    let items_delta = latest
        .items_studied_total
        .saturating_sub(first.items_studied_total);
    let items_per_min = if elapsed_secs > 0 {
        (items_delta as f64) * 60.0 / (elapsed_secs as f64)
    } else {
        0.0
    };
    let concepts_delta = (latest.concepts as isize) - (first.concepts as isize);
    let merged_delta = (latest.merged as isize) - (first.merged as isize);
    let quarantined_delta = (latest.quarantined as isize) - (first.quarantined as isize);

    let mut min_worst_ret: Option<f32> = None;
    let mut peak_rss_mib = 0.0_f64;
    let mut peak_vram_mib = 0.0_f64;
    for s in samples {
        if let Some(r) = s.worst_domain_retention {
            min_worst_ret = Some(match min_worst_ret {
                Some(prev) => prev.min(r),
                None => r,
            });
        }
        if s.rss_mib > peak_rss_mib {
            peak_rss_mib = s.rss_mib;
        }
        if s.vram_mib > peak_vram_mib {
            peak_vram_mib = s.vram_mib;
        }
    }

    let latest_domains: BTreeMap<String, f32> = latest.domain_retentions.clone();

    json!({
        "sample_count": samples.len(),
        "first_epoch": first.epoch,
        "latest_epoch": latest.epoch,
        "epoch_delta": epoch_delta,
        "elapsed_secs": elapsed_secs,
        "items_delta": items_delta,
        "items_per_min": items_per_min,
        "concepts_delta": concepts_delta,
        "merged_delta": merged_delta,
        "quarantined_delta": quarantined_delta,
        "total_rollbacks": latest.retention_rollbacks,
        "min_worst_domain_retention": min_worst_ret,
        "latest_worst_domain_retention": latest.worst_domain_retention,
        "latest_domain_retentions": latest_domains,
        "peak_rss_mib": peak_rss_mib,
        "peak_vram_mib": peak_vram_mib
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::{DaemonConfig, NeuroaxisDaemon};
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use burn::prelude::Device;
    use neuroaxis_memory::{SleepConfig, seed_english_lexicon};
    use std::fs;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
    }

    fn make_test_engine(dim: usize) -> CognitiveEngine {
        let device = Device::flex();
        device.seed(4242);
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

    fn parse_reply(proxy: &mut NeuroaxisMcpProxy, req: &Value) -> Value {
        let line = proxy
            .handle_line(&req.to_string())
            .expect("expected JSON-RPC reply");
        serde_json::from_str(&line).expect("valid JSON-RPC reply")
    }

    fn parse_tool_payload(reply: &Value) -> Value {
        assert!(
            reply["result"]["isError"].as_bool() != Some(true),
            "unexpected tool error: {reply}"
        );
        let text = reply["result"]["content"][0]["text"]
            .as_str()
            .expect("tool text content");
        serde_json::from_str(text).expect("valid tool JSON text")
    }

    #[test]
    fn mcp_initialize_ping_and_list_tools_and_resources() {
        let root = unique_temp_dir("neuroaxis_mcp_proto");
        let mut proxy = NeuroaxisMcpProxy::new(root.join("neuroaxis.sock"), root.join("session"));

        // Notification must emit nothing.
        assert!(
            proxy
                .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .is_none()
        );

        let init = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        );
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["result"]["serverInfo"]["name"], "neuroaxis-mcp");

        let ping = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        );
        assert_eq!(ping["result"], json!({}));

        let tools = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        );
        let tool_names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        for expected in [
            "version",
            "status",
            "metrics_history",
            "study_queue",
            "chat",
            "inspect_concept",
            "teach_translation",
            "teach_identity",
            "feedback",
            "trigger_sleep",
            "save_checkpoint",
            "daemon_control",
            "synthesize_code",
            "repair_code",
        ] {
            assert!(
                tool_names.contains(&expected),
                "missing tool `{expected}` in {tool_names:?}"
            );
        }

        let resources = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}),
        );
        let uris: Vec<&str> = resources["result"]["resources"]
            .as_array()
            .expect("resources array")
            .iter()
            .filter_map(|r| r["uri"].as_str())
            .collect();
        assert_eq!(
            uris,
            vec!["neuroaxis://status", "neuroaxis://metrics/recent", "neuroaxis://study/queue"]
        );

        let unknown = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"}),
        );
        assert_eq!(unknown["error"]["code"], -32601);
    }

    #[test]
    fn mcp_offline_status_metrics_and_queue_fallback() {
        let root = unique_temp_dir("neuroaxis_mcp_offline");
        let session_dir = root.join("session");
        fs::create_dir_all(&session_dir).expect("create session dir");

        let mut queue = StudyQueueState {
            items_studied_total: 42,
            ..Default::default()
        };
        queue.modality_counts.insert("text".to_string(), 30);
        queue.modality_counts.insert("vision".to_string(), 12);
        queue.enqueue_unique(StudyJobSpec {
            job_id: "pending_wiki".to_string(),
            kind: StudyJobKind::TextFile {
                path: session_dir.join("wiki.jsonl"),
                lang: LanguageTag::en(),
            },
            max_items: Some(100),
        });
        queue
            .save_json(&session_dir.join("study_queue.json"))
            .expect("save queue");

        let s1 = DaemonMetricSample {
            timestamp_unix_secs: 1000,
            epoch: 10,
            sleep_cycles: 1,
            concepts: 100,
            nameless: 2,
            merged: 0,
            quarantined: 1,
            retention_rollbacks: 0,
            worst_domain_retention: Some(0.95),
            worst_domain: Some("text".to_string()),
            domain_retentions: BTreeMap::from([("text".to_string(), 0.95)]),
            perceptual_adapter_updates: 1,
            mean_step_ms: 4.0,
            steady_step_ms: 3.5,
            rss_mib: 120.0,
            vram_mib: 16.0,
            active_job: Some("pending_wiki".to_string()),
            pending_jobs: 1,
            completed_jobs: 0,
            items_studied_total: 12,
            modality_counts: BTreeMap::from([("text".to_string(), 12)]),
            modality_dropout_applied: 2,
            affect_valence: 0.0,
            affect_pain: 0.0,
            affect_joy: 0.0,
        };
        let s2 = DaemonMetricSample {
            timestamp_unix_secs: 1060,
            epoch: 40,
            sleep_cycles: 2,
            concepts: 115,
            nameless: 3,
            merged: 1,
            quarantined: 2,
            retention_rollbacks: 0,
            worst_domain_retention: Some(0.92),
            worst_domain: Some("vision".to_string()),
            domain_retentions: BTreeMap::from([
                ("text".to_string(), 0.97),
                ("vision".to_string(), 0.92),
            ]),
            perceptual_adapter_updates: 2,
            mean_step_ms: 4.2,
            steady_step_ms: 3.8,
            rss_mib: 132.0,
            vram_mib: 18.5,
            active_job: Some("pending_wiki".to_string()),
            pending_jobs: 1,
            completed_jobs: 0,
            items_studied_total: 42,
            modality_counts: BTreeMap::from([
                ("text".to_string(), 30),
                ("vision".to_string(), 12),
            ]),
            modality_dropout_applied: 4,
            affect_valence: 0.0,
            affect_pain: 0.0,
            affect_joy: 0.0,
        };
        let metrics_text = format!(
            "{}\n{}\n",
            serde_json::to_string(&s1).expect("ser s1"),
            serde_json::to_string(&s2).expect("ser s2")
        );
        fs::write(session_dir.join("metrics.jsonl"), metrics_text).expect("write metrics.jsonl");

        let mut proxy = NeuroaxisMcpProxy::new(root.join("missing.sock"), session_dir.clone());

        let ver = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "version", "arguments": {}}}),
        ));
        assert_eq!(ver["daemon_running"], false);

        let st = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "status", "arguments": {}}}),
        ));
        assert_eq!(st["daemon_running"], false);
        assert_eq!(st["offline_queue"]["items_studied_total"], 42);
        assert_eq!(st["latest_metric"]["epoch"], 40);

        let mh = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "metrics_history", "arguments": {"max_samples": 10}}}),
        ));
        assert_eq!(mh["source"], "disk_fallback");
        assert_eq!(mh["trend"]["sample_count"], 2);
        assert_eq!(mh["trend"]["items_delta"], 30);
        assert_eq!(mh["trend"]["concepts_delta"], 15);
        assert_eq!(mh["trend"]["peak_rss_mib"], 132.0);

        let sq = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "study_queue", "arguments": {}}}),
        ));
        assert_eq!(sq["daemon_running"], false);
        assert_eq!(sq["pending_jobs_count"], 1);
        assert_eq!(sq["pending_jobs"][0]["job_id"], "pending_wiki");

        // Offline chat should return a clean tool error without panicking.
        let chat_err = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "chat", "arguments": {"text": "hello"}}}),
        );
        assert_eq!(chat_err["result"]["isError"], true);
        let msg = chat_err["result"]["content"][0]["text"]
            .as_str()
            .expect("error message");
        assert!(msg.contains("daemon is not reachable"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_live_daemon_monitor_chat_inspect_and_reconnect() {
        let root = unique_temp_dir("neuroaxis_mcp_live");
        let session_dir = root.join("session");
        let sock_path = root.join("neuroaxis.sock");
        fs::create_dir_all(&session_dir).expect("create session dir");

        let engine = make_test_engine(32);
        let mut cfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg.tick_hz = 25.0;
        cfg.exit_when_queue_empty = false;
        cfg.metrics_every_study_items = 1;

        let daemon = NeuroaxisDaemon::start(engine, cfg, Vec::new()).expect("start live daemon");
        let mut proxy = NeuroaxisMcpProxy::new(sock_path.clone(), session_dir.clone());

        let ver = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "version", "arguments": {}}}),
        ));
        assert_eq!(ver["daemon_running"], true);

        let st = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "status", "arguments": {}}}),
        ));
        assert_eq!(st["daemon_running"], true);
        assert!(st["status"]["engine"]["concepts"].as_u64().unwrap_or(0) > 0);

        // Single utterance chat.
        let chat1 = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "chat", "arguments": {"text": "the traveler walked toward valdris"}}}),
        ));
        assert_eq!(chat1["mode"], "utterance");
        assert!(chat1["thought"]["epoch"].as_u64().unwrap_or(0) >= 1);
        assert!(chat1.get("thought_ir").is_some(), "missing thought_ir key");
        assert!(chat1.get("thought_ir_sexpr").is_some(), "missing thought_ir_sexpr key");
        if let Some(sexpr) = chat1["thought_ir_sexpr"].as_str() {
            assert!(sexpr.starts_with("(thought "), "unexpected sexpr: {sexpr}");
        }

        // Multi-clause paragraph chat.
        let chat2 = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "chat", "arguments": {"text": "maria walked into forest. she saw a river."}}}),
        ));
        assert_eq!(chat2["mode"], "paragraph");

        // Inspect concept.
        let insp = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "inspect_concept", "arguments": {"word": "valdris"}}}),
        ));
        assert_eq!(insp["found"], true);

        // Teach translation + feedback + sleep + save_checkpoint.
        let bind = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "teach_translation", "arguments": {"source_word": "forest", "target_word": "floresta", "target_lang": "pt"}}}),
        ));
        assert_eq!(bind["bound"], true);

        let fb = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "feedback", "arguments": {"reward": 1.0, "preferred_action": "respond"}}}),
        ));
        assert_eq!(fb["recorded"], true);

        let sleep = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "trigger_sleep", "arguments": {"ticks": 6}}}),
        ));
        assert!(sleep["thought"]["sleep_cycles"].as_u64().unwrap_or(0) >= 1);

        let save = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "save_checkpoint", "arguments": {}}}),
        ));
        assert_eq!(save["saved"], true);

        // Control: pause -> resume, read resource.
        let pause = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "daemon_control", "arguments": {"action": "pause"}}}),
        ));
        assert_eq!(pause["paused"], true);
        let resume = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "daemon_control", "arguments": {"action": "resume"}}}),
        ));
        assert_eq!(resume["paused"], false);

        let res_read = parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 12, "method": "resources/read", "params": {"uri": "neuroaxis://study/queue"}}),
        );
        let res_text = res_read["result"]["contents"][0]["text"]
            .as_str()
            .expect("resource text");
        let res_json: Value = serde_json::from_str(res_text).expect("valid resource JSON");
        assert_eq!(res_json["daemon_running"], true);

        // Calling synthesize_code without a mounted DedicatedNeuralRealizer returns a clean tool error without panicking.
        let code_err = parse_reply(
            &mut proxy,
            &json!({
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "synthesize_code",
                    "arguments": {
                        "lang": "rust",
                        "goal": "return sum of a and b",
                        "template_src": "fn add(a: i32, b: i32) -> i32 { /*HOLE:expr_body:16*/ }",
                        "symbol_table": ["a", "b"]
                    }
                }
            }),
        );
        assert_eq!(code_err["result"]["isError"], true);
        assert!(
            code_err["result"]["content"][0]["text"]
                .as_str()
                .is_some_and(|m| m.contains("DedicatedNeuralRealizer"))
        );

        // Clean shutdown via MCP control tool, wait for daemon thread exit, verify offline fallback.
        let sd = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "daemon_control", "arguments": {"action": "shutdown"}}}),
        ));
        assert_eq!(sd["daemon_stopped"], true);

        let summary = daemon.wait_until_stopped().expect("daemon stopped");
        assert!(summary.wrote_final_checkpoint);
        std::thread::sleep(Duration::from_millis(20));

        let st_after = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "status", "arguments": {}}}),
        ));
        assert_eq!(st_after["daemon_running"], false);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_chat_surfaces_router_gates_and_talker_fallback_cleanly() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_mcp_talker_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let session_dir = root.join("sess");
        let sock_path = root.join("neuroaxis.sock");

        let engine = make_test_engine(64);
        let mut cfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
        cfg.tick_hz = 40.0;
        cfg.enable_inner_voice = true;
        cfg.inter_item_yield_ms = 0;

        let daemon = NeuroaxisDaemon::start(engine, cfg, Vec::new()).expect("start daemon");
        let mut proxy = NeuroaxisMcpProxy::new(sock_path.clone(), session_dir.clone())
            .with_talker_endpoint(LlmTalkerEndpoint::Disconnected);

        let st = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "status", "arguments": {}}}),
        ));
        assert_eq!(st["daemon_running"], true);
        assert_eq!(st["status"]["enable_inner_voice"], true);

        let chat = parse_tool_payload(&parse_reply(
            &mut proxy,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "chat", "arguments": {"text": "forest river", "lang": "en"}}}),
        ));
        assert_eq!(chat["talker"]["source"], "BrocaFallback");
        assert!(chat["thought"]["is_inner_voice"].is_boolean());
        assert!(chat["thought"]["router_gates"].is_array());

        let _ = daemon.shutdown();
        let _ = fs::remove_dir_all(&root);
    }
}
