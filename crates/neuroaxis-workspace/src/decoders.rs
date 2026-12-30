//! Milestone 23: Swappable downstream decoders — bounded pure-Rust [`ElectricalSignalDecoder`]
//! and crash-safe external [`LlmTalkerBridge`] with automatic failover to native Broca v2.
//!
//! `neuroaxis`'s core cognitive loop remains 100% LLM-free: external language verbalization lives
//! strictly behind [`LlmTalkerBridge`] over Unix domain sockets or local HTTP, and physical
//! electrical channels are safety-clamped, slew-rate-limited, and forced to `0.0` during idle/sleep.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use neuroaxis_core::{
    CognitiveAction, ConceptBrief, DecoderChannelKind, DecoderId, ElectricalChannelMode,
    ElectricalChannelValue, ElectricalSignalFrame, RoutedOutputPacket, TalkerOutput, TalkerSource,
    ThoughtState, deterministic_unit_vec, stable_hash,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::{OutputPipeline, RoutedDecoder};

/// Specification for one physical electrical channel emitted by [`ElectricalSignalDecoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElectricalChannelSpec {
    pub name: String,
    pub mode: ElectricalChannelMode,
    pub min_bound: f32,
    pub max_bound: f32,
    pub max_slew_per_tick: f32,
    pub gpio_threshold: f32,
}

impl ElectricalChannelSpec {
    pub fn continuous(name: impl Into<String>, min_bound: f32, max_bound: f32, max_slew: f32) -> Self {
        let (lo, hi) = if min_bound <= max_bound {
            (min_bound, max_bound)
        } else {
            (max_bound, min_bound)
        };
        Self {
            name: name.into(),
            mode: ElectricalChannelMode::Continuous,
            min_bound: lo,
            max_bound: hi,
            max_slew_per_tick: max_slew.abs().max(1e-4),
            gpio_threshold: 0.0,
        }
    }

    pub fn pwm(name: impl Into<String>, max_slew: f32) -> Self {
        Self {
            name: name.into(),
            mode: ElectricalChannelMode::Pwm,
            min_bound: 0.0,
            max_bound: 1.0,
            max_slew_per_tick: max_slew.abs().max(1e-4),
            gpio_threshold: 0.0,
        }
    }

    pub fn gpio(name: impl Into<String>, threshold: f32) -> Self {
        Self {
            name: name.into(),
            mode: ElectricalChannelMode::Gpio,
            min_bound: 0.0,
            max_bound: 1.0,
            max_slew_per_tick: 1.0,
            gpio_threshold: threshold,
        }
    }
}

/// Configuration for [`ElectricalSignalDecoder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElectricalSignalConfig {
    pub decoder_id: DecoderId,
    pub channels: Vec<ElectricalChannelSpec>,
    pub seed: u64,
}

impl Default for ElectricalSignalConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::ElectricalSignal.default_decoder_id(),
            channels: vec![
                ElectricalChannelSpec::continuous("servo_x", -1.0, 1.0, 0.25),
                ElectricalChannelSpec::continuous("servo_y", -1.0, 1.0, 0.25),
                ElectricalChannelSpec::pwm("pwm_drive", 0.20),
                ElectricalChannelSpec::gpio("gpio_alert", 0.25),
            ],
            seed: 0xE1EC_721C_0023,
        }
    }
}

/// Diagnostics tracked by [`ElectricalSignalDecoder`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElectricalDecoderStats {
    pub emitted_frames: u64,
    pub safe_idle_cutoffs: u64,
    pub slew_clamps: u64,
    pub sanitized_non_finite: u64,
}

/// Pure-Rust safety-bounded electrical signal decoder (`512d -> N` Continuous/PWM/GPIO channels).
///
/// Guarantees:
/// - Any `NaN`/`Inf` latent values are sanitized to `0.0`.
/// - Every channel output is strictly within `[min_bound, max_bound]` (`[0,1]` PWM, `{0,1}` GPIO).
/// - Continuous/PWM channels obey `max_slew_per_tick` rate limiting.
/// - Idle, sleep (`ConsolidateSleep`), or dormant ticks force an immediate `0.0` `safe_idle_cutoff`.
pub struct ElectricalSignalDecoder {
    config: ElectricalSignalConfig,
    proj_dim: usize,
    proj_rows: Vec<Vec<f32>>,
    prev_values: Vec<f32>,
    stats: ElectricalDecoderStats,
    last_frame: Option<ElectricalSignalFrame>,
    sink: Option<mpsc::Sender<ElectricalSignalFrame>>,
}

impl ElectricalSignalDecoder {
    pub fn new(config: ElectricalSignalConfig) -> Self {
        let n = config.channels.len();
        Self {
            config,
            proj_dim: 0,
            proj_rows: Vec::new(),
            prev_values: vec![0.0; n],
            stats: ElectricalDecoderStats::default(),
            last_frame: None,
            sink: None,
        }
    }

    pub fn with_sink(mut self, tx: mpsc::Sender<ElectricalSignalFrame>) -> Self {
        self.sink = Some(tx);
        self
    }

    pub fn stats(&self) -> ElectricalDecoderStats {
        self.stats
    }

    pub fn last_frame(&self) -> Option<&ElectricalSignalFrame> {
        self.last_frame.as_ref()
    }

    fn ensure_projection(&mut self, dim: usize) {
        if dim == 0 || (self.proj_dim == dim && self.proj_rows.len() == self.config.channels.len())
        {
            return;
        }
        self.proj_dim = dim;
        self.proj_rows = self
            .config
            .channels
            .iter()
            .enumerate()
            .map(|(idx, ch)| {
                let tag = format!("m23_elec_{}_{}_{idx}", self.config.seed, ch.name);
                deterministic_unit_vec(stable_hash(tag.as_bytes()), dim)
            })
            .collect();
        if self.prev_values.len() != self.config.channels.len() {
            self.prev_values = vec![0.0; self.config.channels.len()];
        }
    }

    fn emit_safe_idle(&mut self, epoch: u64) -> ElectricalSignalFrame {
        self.stats.safe_idle_cutoffs = self.stats.safe_idle_cutoffs.saturating_add(1);
        self.stats.emitted_frames = self.stats.emitted_frames.saturating_add(1);
        self.prev_values.fill(0.0);
        let channels = self
            .config
            .channels
            .iter()
            .map(|spec| ElectricalChannelValue {
                name: spec.name.clone(),
                mode: spec.mode,
                value: 0.0,
                min_bound: spec.min_bound,
                max_bound: spec.max_bound,
            })
            .collect();
        let frame = ElectricalSignalFrame {
            epoch,
            safe_idle_cutoff: true,
            channels,
            source_decoder: self.config.decoder_id.clone(),
        };
        self.last_frame = Some(frame.clone());
        if let Some(tx) = &self.sink {
            let _ = tx.send(frame.clone());
        }
        frame
    }

    /// Decodes a latent `(workspace_summary, context_state)` pair directly into a bounded
    /// [`ElectricalSignalFrame`] (forcing `0.0` cutoff whenever `is_safe_idle` is true).
    pub fn decode_latent(
        &mut self,
        epoch: u64,
        workspace_summary: &[f32],
        context_state: &[f32],
        is_safe_idle: bool,
    ) -> ElectricalSignalFrame {
        if is_safe_idle || workspace_summary.is_empty() {
            return self.emit_safe_idle(epoch);
        }

        let dim = workspace_summary.len();
        self.ensure_projection(dim);

        let mut blended = vec![0.0f32; dim];
        let mut had_non_finite = false;
        for (i, dst) in blended.iter_mut().enumerate() {
            let ws = workspace_summary.get(i).copied().unwrap_or(0.0);
            let ctx = context_state.get(i).copied().unwrap_or(0.0);
            let ws_clean = if ws.is_finite() {
                ws
            } else {
                had_non_finite = true;
                0.0
            };
            let ctx_clean = if ctx.is_finite() {
                ctx
            } else {
                had_non_finite = true;
                0.0
            };
            *dst = 0.65 * ws_clean + 0.35 * ctx_clean;
        }
        if had_non_finite {
            self.stats.sanitized_non_finite = self.stats.sanitized_non_finite.saturating_add(1);
        }

        let mut channels = Vec::with_capacity(self.config.channels.len());
        for (idx, spec) in self.config.channels.iter().enumerate() {
            let row = self.proj_rows.get(idx);
            let raw_dot: f32 = row
                .map(|r| {
                    r.iter()
                        .zip(blended.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .unwrap_or(0.0);
            let raw = if raw_dot.is_finite() {
                // Scale unit-vector inner product so active 512d signals span the control range.
                raw_dot * 2.5
            } else {
                0.0
            };

            let prev = self.prev_values.get(idx).copied().unwrap_or(0.0);
            let val = match spec.mode {
                ElectricalChannelMode::Continuous => {
                    let mid = 0.5 * (spec.min_bound + spec.max_bound);
                    let half = 0.5 * (spec.max_bound - spec.min_bound);
                    let target = (mid + half * raw.tanh()).clamp(spec.min_bound, spec.max_bound);
                    let delta = target - prev;
                    let limited = if delta.abs() > spec.max_slew_per_tick {
                        self.stats.slew_clamps = self.stats.slew_clamps.saturating_add(1);
                        prev + delta.signum() * spec.max_slew_per_tick
                    } else {
                        target
                    };
                    limited.clamp(spec.min_bound, spec.max_bound)
                }
                ElectricalChannelMode::Pwm => {
                    let target = (0.5 * (raw.tanh() + 1.0)).clamp(0.0, 1.0);
                    let delta = target - prev;
                    let limited = if delta.abs() > spec.max_slew_per_tick {
                        self.stats.slew_clamps = self.stats.slew_clamps.saturating_add(1);
                        prev + delta.signum() * spec.max_slew_per_tick
                    } else {
                        target
                    };
                    limited.clamp(0.0, 1.0)
                }
                ElectricalChannelMode::Gpio => {
                    if raw >= spec.gpio_threshold {
                        1.0
                    } else {
                        0.0
                    }
                }
            };

            if let Some(slot) = self.prev_values.get_mut(idx) {
                *slot = val;
            }
            channels.push(ElectricalChannelValue {
                name: spec.name.clone(),
                mode: spec.mode,
                value: val,
                min_bound: spec.min_bound,
                max_bound: spec.max_bound,
            });
        }

        self.stats.emitted_frames = self.stats.emitted_frames.saturating_add(1);
        let frame = ElectricalSignalFrame {
            epoch,
            safe_idle_cutoff: false,
            channels,
            source_decoder: self.config.decoder_id.clone(),
        };
        self.last_frame = Some(frame.clone());
        if let Some(tx) = &self.sink {
            let _ = tx.send(frame.clone());
        }
        frame
    }
}

impl Default for ElectricalSignalDecoder {
    fn default() -> Self {
        Self::new(ElectricalSignalConfig::default())
    }
}

fn is_thought_safe_idle(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

fn extract_broca_draft(thought: &ThoughtState) -> String {
    for action in &thought.telemetry.actions {
        if let CognitiveAction::EmitConceptualResponse { summary, .. } = action {
            if !summary.trim().is_empty() {
                return summary.clone();
            }
        }
    }
    String::new()
}

impl OutputPipeline for ElectricalSignalDecoder {
    type Output = ElectricalSignalFrame;

    fn name(&self) -> &'static str {
        "electrical_signal_decoder"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        Some(self.decode_latent(
            thought.epoch,
            &thought.context_state,
            &thought.context_state,
            is_thought_safe_idle(thought),
        ))
    }
}

impl RoutedDecoder for ElectricalSignalDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::ElectricalSignal
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
        let _ = self.decode_latent(
            packet.epoch,
            &packet.workspace_summary,
            &packet.context_state,
            is_thought_safe_idle(&packet.thought),
        );
    }

    fn on_dormant(&mut self, epoch: u64) {
        // When deselected by OutputRouter, zero prev_values safely without spamming the sink.
        self.prev_values.fill(0.0);
        self.last_frame = Some(ElectricalSignalFrame {
            epoch,
            safe_idle_cutoff: true,
            channels: self
                .config
                .channels
                .iter()
                .map(|spec| ElectricalChannelValue {
                    name: spec.name.clone(),
                    mode: spec.mode,
                    value: 0.0,
                    min_bound: spec.min_bound,
                    max_bound: spec.max_bound,
                })
                .collect(),
            source_decoder: self.config.decoder_id.clone(),
        });
    }
}

/// Optional pure-Rust linear soft-prompt projector mapping `neuroaxis`'s `512d` latent vector
/// into `num_tokens * embed_dim` continuous floats for a fine-tuned external LLM Talker (`M23`).
#[derive(Debug, Clone)]
pub struct LatentSoftPromptProjector {
    input_dim: usize,
    num_tokens: usize,
    embed_dim: usize,
    rows: Vec<Vec<f32>>,
}

impl LatentSoftPromptProjector {
    pub fn new(input_dim: usize, num_tokens: usize, embed_dim: usize, seed: u64) -> Self {
        let out_dim = num_tokens.saturating_mul(embed_dim);
        let rows = (0..out_dim)
            .map(|r| {
                let tag = format!("m23_soft_prompt_{seed}_{r}");
                deterministic_unit_vec(stable_hash(tag.as_bytes()), input_dim.max(1))
            })
            .collect();
        Self {
            input_dim,
            num_tokens,
            embed_dim,
            rows,
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    pub fn project(&self, latent: &[f32]) -> Vec<f32> {
        if self.input_dim == 0 || latent.is_empty() {
            return vec![0.0; self.rows.len()];
        }
        self.rows
            .iter()
            .map(|row| {
                let v: f32 = row
                    .iter()
                    .zip(latent.iter())
                    .map(|(a, b)| if b.is_finite() { a * b } else { 0.0 })
                    .sum();
                if v.is_finite() { v } else { 0.0 }
            })
            .collect()
    }
}

/// External endpoint configuration for [`LlmTalkerBridge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmTalkerEndpoint {
    /// No external LLM attached; always fails over cleanly to native Broca v2.
    Disconnected,
    /// Local NDJSON Unix domain socket verbalizer (`LlmTalkerRequest -> LlmTalkerResponse`).
    UnixSocket(PathBuf),
    /// Local OpenAI-compatible HTTP/1.1 `/v1/chat/completions` endpoint (e.g. `llama-server`).
    HttpOpenAiCompat {
        addr: String,
        path: String,
        model: String,
    },
}

impl LlmTalkerEndpoint {
    /// Parses a CLI/config talker specification into a [`LlmTalkerEndpoint`].
    ///
    /// Supported forms:
    /// - `unix:///path/to/talker.sock`, `unix:/path/to/talker.sock`, or `/path/to/foo.sock`
    /// - `http://127.0.0.1:8080/v1/chat/completions` (default path `/v1/chat/completions`)
    /// - bare `127.0.0.1:8080` (shorthand for `http://127.0.0.1:8080/v1/chat/completions`)
    pub fn parse_spec(spec: &str, model: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err("empty talker endpoint specification".to_string());
        }
        if let Some(rest) = trimmed
            .strip_prefix("unix://")
            .or_else(|| trimmed.strip_prefix("unix:"))
        {
            if rest.trim().is_empty() {
                return Err("empty unix socket path in talker spec".to_string());
            }
            return Ok(Self::UnixSocket(PathBuf::from(rest.trim())));
        }
        if trimmed.ends_with(".sock") || trimmed.starts_with('/') {
            return Ok(Self::UnixSocket(PathBuf::from(trimmed)));
        }
        if trimmed.starts_with("https://") {
            return Err(
                "https:// is not supported in offline stdlib mode; point --talker-url at a local http://127.0.0.1:<port>/v1/chat/completions (llama-server / ollama) or a local unix socket"
                    .to_string(),
            );
        }
        let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
        let (addr, path) = match without_scheme.find('/') {
            Some(idx) => {
                let a = &without_scheme[..idx];
                let p = &without_scheme[idx..];
                let p = if p.is_empty() || p == "/" {
                    "/v1/chat/completions"
                } else {
                    p
                };
                (a.to_string(), p.to_string())
            }
            None => (
                without_scheme.to_string(),
                "/v1/chat/completions".to_string(),
            ),
        };
        if addr.trim().is_empty() {
            return Err(format!("missing host:port in talker spec '{spec}'"));
        }
        let model_name = if model.trim().is_empty() {
            "local-talker".to_string()
        } else {
            model.trim().to_string()
        };
        Ok(Self::HttpOpenAiCompat {
            addr,
            path,
            model: model_name,
        })
    }

    /// Concise human-readable description of this endpoint.
    pub fn describe(&self) -> String {
        match self {
            Self::Disconnected => "disconnected (Broca v2 native)".to_string(),
            Self::UnixSocket(p) => format!("unix://{}", p.display()),
            Self::HttpOpenAiCompat { addr, path, model } => {
                format!("http://{addr}{path} (model={model})")
            }
        }
    }
}

/// Configuration for [`LlmTalkerBridge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmTalkerConfig {
    pub decoder_id: DecoderId,
    pub endpoint: LlmTalkerEndpoint,
    pub timeout_ms: u64,
    pub max_tokens: usize,
    pub include_soft_prompt: bool,
    pub soft_prompt_tokens: usize,
    pub soft_prompt_dim: usize,
}

impl Default for LlmTalkerConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::LlmTalker.default_decoder_id(),
            endpoint: LlmTalkerEndpoint::Disconnected,
            timeout_ms: 1_500,
            max_tokens: 64,
            include_soft_prompt: false,
            soft_prompt_tokens: 2,
            soft_prompt_dim: 16,
        }
    }
}

/// NDJSON request sent by [`LlmTalkerBridge`] to a Unix-socket LLM Talker service.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmTalkerRequest {
    pub brief: ConceptBrief,
    pub max_tokens: usize,
}

/// NDJSON response returned by a Unix-socket LLM Talker service.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmTalkerResponse {
    pub text: String,
}

/// Counters tracking external verbalizations vs. automatic Broca v2 failovers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmTalkerStats {
    pub external_success_count: u64,
    pub failover_count: u64,
    pub silent_skips: u64,
}

/// External LLM "Talker" bridge with zero-panic automatic failover to native Broca v2 (`M23`).
pub struct LlmTalkerBridge {
    config: LlmTalkerConfig,
    projector: Option<LatentSoftPromptProjector>,
    stats: LlmTalkerStats,
    last_output: Option<TalkerOutput>,
    sink: Option<mpsc::Sender<TalkerOutput>>,
}

impl LlmTalkerBridge {
    pub fn new(config: LlmTalkerConfig) -> Self {
        Self {
            config,
            projector: None,
            stats: LlmTalkerStats::default(),
            last_output: None,
            sink: None,
        }
    }

    pub fn with_sink(mut self, tx: mpsc::Sender<TalkerOutput>) -> Self {
        self.sink = Some(tx);
        self
    }

    pub fn set_endpoint(&mut self, endpoint: LlmTalkerEndpoint) {
        self.config.endpoint = endpoint;
    }

    pub fn endpoint(&self) -> &LlmTalkerEndpoint {
        &self.config.endpoint
    }

    pub fn stats(&self) -> LlmTalkerStats {
        self.stats
    }

    pub fn last_output(&self) -> Option<&TalkerOutput> {
        self.last_output.as_ref()
    }

    /// Builds a structured [`ConceptBrief`] from a [`ThoughtState`] (and optional `workspace_summary`).
    pub fn build_concept_brief(&mut self, thought: &ThoughtState) -> ConceptBrief {
        self.build_concept_brief_with_latent(thought, &thought.context_state)
    }

    /// Builds a structured [`ConceptBrief`] using an explicit `512d` latent vector for soft-prompt projection.
    pub fn build_concept_brief_with_latent(
        &mut self,
        thought: &ThoughtState,
        latent: &[f32],
    ) -> ConceptBrief {
        let soft_prompt = if self.config.include_soft_prompt && !latent.is_empty() {
            let dim = latent.len();
            let needs_init = self
                .projector
                .as_ref()
                .map(|p| p.input_dim != dim)
                .unwrap_or(true);
            if needs_init {
                self.projector = Some(LatentSoftPromptProjector::new(
                    dim,
                    self.config.soft_prompt_tokens.max(1),
                    self.config.soft_prompt_dim.max(1),
                    0x7A1E_0023,
                ));
            }
            self.projector.as_ref().map(|p| p.project(latent))
        } else {
            None
        };

        ConceptBrief {
            epoch: thought.epoch,
            language: thought.preferred_lang.clone(),
            active_concepts: thought.telemetry.active_concepts.clone(),
            recalled_associations: thought.telemetry.recalled_associations.clone(),
            broca_draft: extract_broca_draft(thought),
            epistemic_dispersion: thought.telemetry.epistemic_dispersion,
            free_energy: thought.telemetry.free_energy,
            soft_prompt,
        }
    }

    /// Verbalizes a [`ThoughtState`] through the configured external LLM Talker, failing over
    /// cleanly to native Broca v2 (`EmitConceptualResponse` / concept summary) on any error.
    pub fn verbalize_thought(&mut self, thought: &ThoughtState) -> Option<TalkerOutput> {
        self.verbalize_thought_with_latent(thought, &thought.context_state)
    }

    /// Verbalizes a [`ThoughtState`] using an explicit `512d` latent vector for optional soft-prompt projection.
    pub fn verbalize_thought_with_latent(
        &mut self,
        thought: &ThoughtState,
        latent: &[f32],
    ) -> Option<TalkerOutput> {
        let draft = extract_broca_draft(thought);
        if thought.is_idle && draft.trim().is_empty() {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return None;
        }
        let brief = self.build_concept_brief_with_latent(thought, latent);
        let out = self.verbalize_brief(&brief);
        self.last_output = Some(out.clone());
        if let Some(tx) = &self.sink {
            let _ = tx.send(out.clone());
        }
        Some(out)
    }

    /// Verbalizes a [`ConceptBrief`] directly, failing over to `brief.broca_draft` on error.
    pub fn verbalize_brief(&mut self, brief: &ConceptBrief) -> TalkerOutput {
        let t0 = Instant::now();
        let req = LlmTalkerRequest {
            brief: brief.clone(),
            max_tokens: self.config.max_tokens.max(8),
        };
        let timeout = Duration::from_millis(self.config.timeout_ms.max(50));

        let attempt: Result<String, String> = match &self.config.endpoint {
            LlmTalkerEndpoint::Disconnected => {
                Err("external LLM talker endpoint disconnected".to_string())
            }
            LlmTalkerEndpoint::UnixSocket(path) => call_unix_talker(path, &req, timeout),
            LlmTalkerEndpoint::HttpOpenAiCompat { addr, path, model } => {
                call_http_openai_talker(addr, path, model, &req, timeout)
            }
        };

        let latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
        match attempt {
            Ok(text) if !text.trim().is_empty() => {
                self.stats.external_success_count =
                    self.stats.external_success_count.saturating_add(1);
                TalkerOutput {
                    epoch: brief.epoch,
                    language: brief.language.clone(),
                    text: text.trim().to_string(),
                    source: TalkerSource::ExternalLlm,
                    latency_ms,
                    fallback_reason: None,
                }
            }
            Ok(_) => {
                self.stats.failover_count = self.stats.failover_count.saturating_add(1);
                TalkerOutput {
                    epoch: brief.epoch,
                    language: brief.language.clone(),
                    text: broca_fallback_text(brief),
                    source: TalkerSource::BrocaFallback,
                    latency_ms,
                    fallback_reason: Some("external LLM returned empty text".to_string()),
                }
            }
            Err(reason) => {
                self.stats.failover_count = self.stats.failover_count.saturating_add(1);
                TalkerOutput {
                    epoch: brief.epoch,
                    language: brief.language.clone(),
                    text: broca_fallback_text(brief),
                    source: TalkerSource::BrocaFallback,
                    latency_ms,
                    fallback_reason: Some(reason),
                }
            }
        }
    }
}

fn broca_fallback_text(brief: &ConceptBrief) -> String {
    if !brief.broca_draft.trim().is_empty() {
        return brief.broca_draft.trim().to_string();
    }
    let labels: Vec<&str> = brief
        .active_concepts
        .iter()
        .take(4)
        .map(|(_, lbl, _)| lbl.as_str())
        .filter(|lbl| !lbl.is_empty())
        .collect();
    if labels.is_empty() {
        "...".to_string()
    } else {
        labels.join(" ")
    }
}

fn call_unix_talker(
    path: &Path,
    req: &LlmTalkerRequest,
    timeout: Duration,
) -> Result<String, String> {
    let mut stream = UnixStream::connect(path)
        .map_err(|e| format!("unix connect '{}' failed: {e}", path.display()))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("unix read timeout failed: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("unix write timeout failed: {e}"))?;

    let mut line = serde_json::to_string(req).map_err(|e| format!("serialize req failed: {e}"))?;
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .map_err(|e| format!("unix write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("unix flush failed: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    let n = reader
        .read_line(&mut resp_line)
        .map_err(|e| format!("unix read failed: {e}"))?;
    if n == 0 {
        return Err("unix talker closed connection without response".to_string());
    }
    let resp: LlmTalkerResponse = serde_json::from_str(resp_line.trim())
        .map_err(|e| format!("invalid unix talker JSON: {e}"))?;
    Ok(resp.text)
}

fn call_http_openai_talker(
    addr: &str,
    path: &str,
    model: &str,
    req: &LlmTalkerRequest,
    timeout: Duration,
) -> Result<String, String> {
    let sock_addr: SocketAddr = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve '{addr}' failed: {e}"))?
        .next()
        .ok_or_else(|| format!("no socket address for '{addr}'"))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)
        .map_err(|e| format!("tcp connect '{addr}' failed: {e}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("tcp read timeout failed: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("tcp write timeout failed: {e}"))?;

    let active_str = req
        .brief
        .active_concepts
        .iter()
        .take(6)
        .map(|(_, l, _)| l.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let recall_str = req
        .brief
        .recalled_associations
        .iter()
        .take(5)
        .map(|(_, l, _)| l.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let user_prompt = format!(
        "Language: {}. Active concepts: [{}]. Recalled: [{}]. Draft: {}. Verbalize concisely without inventing new facts.",
        req.brief.language.as_str(),
        active_str,
        recall_str,
        req.brief.broca_draft
    );

    let body = serde_json::json!({
        "model": model,
        "max_tokens": req.max_tokens,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You are Neuroaxis's external Talker. Express the provided ConceptBrief concisely in natural language without inventing ungrounded facts."},
            {"role": "user", "content": user_prompt}
        ]
    });
    let body_bytes =
        serde_json::to_vec(&body).map_err(|e| format!("serialize http body failed: {e}"))?;
    let req_head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    let mut full_req = Vec::with_capacity(req_head.len() + body_bytes.len());
    full_req.extend_from_slice(req_head.as_bytes());
    full_req.extend_from_slice(&body_bytes);
    stream
        .write_all(&full_req)
        .map_err(|e| format!("http write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("http flush failed: {e}"))?;

    let mut raw_resp = Vec::new();
    stream
        .read_to_end(&mut raw_resp)
        .map_err(|e| format!("http read failed: {e}"))?;
    let resp_str = String::from_utf8_lossy(&raw_resp);
    let (headers, raw_body) = resp_str
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header separator)".to_string())?;
    let json_body = decode_http_response_body(headers, raw_body)?;
    let parsed: serde_json::Value = serde_json::from_str(json_body.trim())
        .map_err(|e| format!("invalid HTTP JSON response: {e}"))?;
    let text = parsed
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "HTTP response missing choices[0].message.content".to_string())?;
    Ok(text.to_string())
}

pub(crate) fn decode_http_response_body(headers: &str, raw_body: &str) -> Result<String, String> {
    let status_line = headers.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!("HTTP talker returned status '{status_line}'"));
    }
    let is_chunked = headers.lines().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    if !is_chunked {
        return Ok(raw_body.to_string());
    }
    let mut out = String::new();
    let mut rest = raw_body;
    while let Some((size_line, after_size)) = rest.split_once("\r\n") {
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            return Err(format!("invalid HTTP chunk size '{hex_part}'"));
        };
        if chunk_len == 0 {
            break;
        }
        if after_size.len() < chunk_len {
            out.push_str(after_size);
            break;
        }
        out.push_str(&after_size[..chunk_len]);
        let next = &after_size[chunk_len..];
        rest = next.strip_prefix("\r\n").unwrap_or(next);
    }
    Ok(out)
}

impl OutputPipeline for LlmTalkerBridge {
    type Output = TalkerOutput;

    fn name(&self) -> &'static str {
        "llm_talker_bridge"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        self.verbalize_thought(thought)
    }
}

impl RoutedDecoder for LlmTalkerBridge {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::LlmTalker
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
        let _ = self.verbalize_thought_with_latent(&packet.thought, &packet.workspace_summary);
    }
}

/// Handle to a deterministic mock Unix-socket external LLM Talker server (used in tests & demos).
pub struct MockUnixTalkerHandle {
    socket_path: PathBuf,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl MockUnixTalkerHandle {
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = UnixStream::connect(&self.socket_path);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.socket_path);
    }
}

impl Drop for MockUnixTalkerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Spawns a local mock external LLM Talker server over a Unix socket for deterministic
/// end-to-end verification of [`LlmTalkerBridge`] (and disconnect failover).
pub fn spawn_mock_unix_talker_server(
    socket_path: &Path,
) -> Result<MockUnixTalkerHandle, WorkspaceError> {
    if socket_path.exists() {
        let _ = fs::remove_file(socket_path);
    }
    if let Some(parent) = socket_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed creating parent dir '{}': {e}",
                parent.display()
            ))
        })?;
    }
    let listener = UnixListener::bind(socket_path).map_err(|e| {
        WorkspaceError::Store(format!(
            "failed binding mock talker socket '{}': {e}",
            socket_path.display()
        ))
    })?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let path_owned = socket_path.to_path_buf();

    let join = std::thread::spawn(move || {
        for incoming in listener.incoming() {
            if stop_bg.load(Ordering::SeqCst) {
                break;
            }
            let Ok(mut stream) = incoming else {
                continue;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let mut line = String::new();
            let mut reader = BufReader::new(&stream);
            if reader.read_line(&mut line).ok().unwrap_or(0) == 0 {
                continue;
            }
            if let Ok(req) = serde_json::from_str::<LlmTalkerRequest>(line.trim()) {
                let concepts: Vec<&str> = req
                    .brief
                    .active_concepts
                    .iter()
                    .take(3)
                    .map(|(_, l, _)| l.as_str())
                    .collect();
                let recalled: Vec<&str> = req
                    .brief
                    .recalled_associations
                    .iter()
                    .take(2)
                    .map(|(_, l, _)| l.as_str())
                    .collect();
                let soft_tag = req
                    .brief
                    .soft_prompt
                    .as_ref()
                    .map(|sp| format!(" [soft={}f]", sp.len()))
                    .unwrap_or_default();
                let text = if req.brief.language.as_str() == "pt" {
                    format!(
                        "[ExternalLLM-PT] Conceitos ativos: {} (lembrando: {}){soft_tag}.",
                        if concepts.is_empty() {
                            req.brief.broca_draft.clone()
                        } else {
                            concepts.join(", ")
                        },
                        if recalled.is_empty() {
                            "nenhum".to_string()
                        } else {
                            recalled.join(", ")
                        }
                    )
                } else {
                    format!(
                        "[ExternalLLM] Perceiving {} (recalling: {}){soft_tag}.",
                        if concepts.is_empty() {
                            req.brief.broca_draft.clone()
                        } else {
                            concepts.join(", ")
                        },
                        if recalled.is_empty() {
                            "none".to_string()
                        } else {
                            recalled.join(", ")
                        }
                    )
                };
                if let Ok(mut out) = serde_json::to_string(&LlmTalkerResponse { text }) {
                    out.push('\n');
                    let _ = stream.write_all(out.as_bytes());
                    let _ = stream.flush();
                }
            }
        }
    });

    Ok(MockUnixTalkerHandle {
        socket_path: path_owned,
        stop,
        join: Some(join),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{ConceptId, EpochTelemetry, LanguageTag, PolicyActionKind, RuntimeMemoryStats};

    fn sample_thought(epoch: u64, is_idle: bool, ws: Vec<f32>, response: &str) -> ThoughtState {
        let mut actions = Vec::new();
        if !response.is_empty() {
            actions.push(CognitiveAction::EmitConceptualResponse {
                active_concepts: vec![ConceptId(1), ConceptId(2)],
                summary: response.to_string(),
            });
        }
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 100,
            step_latency_ms: 2.0,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: u64::from(is_idle),
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch,
                input_summary: "test".to_string(),
                active_concepts: vec![
                    (ConceptId(1), "forest".to_string(), 0.9),
                    (ConceptId(2), "river".to_string(), 0.75),
                ],
                recalled_associations: vec![(ConceptId(3), "water".to_string(), 0.65)],
                workspace_energy: 1.0,
                slot_energies: vec![0.5; 8],
                prediction_surprise: 0.25,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::EmitConceptualResponse, 0.72),
                    (PolicyActionKind::FocusAssociation, 0.12),
                    (PolicyActionKind::InternalRuminate, 0.10),
                    (PolicyActionKind::StoreEpisode, 0.06),
                ],
                free_energy: 0.42,
                epistemic_dispersion: 0.18,
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 0.4,
                timestamp_unix_secs: 1_700_000_000,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: None,
                turn_speech_plan: None,
                contrast_correction: None,
                actions,
            },
            context_state: ws,
            memory_stats: RuntimeMemoryStats::default(),
        }
    }

    #[test]
    fn electrical_decoder_enforces_clamping_slew_rate_and_safe_idle_cutoff() {
        let mut dec = ElectricalSignalDecoder::default();
        let high = vec![10.0f32; 64];
        let mut nan_vec = vec![10.0f32; 64];
        nan_vec[0] = f32::NAN;
        nan_vec[1] = f32::INFINITY;

        // Tick 1: large jump from 0.0 must be slew-rate limited and within bounds.
        let t1 = sample_thought(1, false, high.clone(), "active");
        let f1 = dec.process_thought(&t1).expect("active electrical frame");
        assert!(!f1.safe_idle_cutoff);
        for ch in &f1.channels {
            assert!(ch.value.is_finite());
            assert!(ch.value >= ch.min_bound && ch.value <= ch.max_bound);
            match ch.mode {
                ElectricalChannelMode::Continuous => assert!(ch.value.abs() <= 0.25 + 1e-5),
                ElectricalChannelMode::Pwm => assert!(ch.value >= 0.0 && ch.value <= 0.20 + 1e-5),
                ElectricalChannelMode::Gpio => assert!(ch.value == 0.0 || ch.value == 1.0),
            }
        }

        // Tick 2: NaN/Inf inputs must be sanitized cleanly with zero spikes.
        let t2 = sample_thought(2, false, nan_vec, "noisy");
        let f2 = dec.process_thought(&t2).expect("sanitized electrical frame");
        assert!(!f2.safe_idle_cutoff);
        assert!(dec.stats().sanitized_non_finite >= 1);
        for ch in &f2.channels {
            assert!(ch.value.is_finite());
            assert!(ch.value >= ch.min_bound && ch.value <= ch.max_bound);
        }

        // Tick 3: Idle tick must force hard 0.0 safe_idle_cutoff on every channel.
        let t3 = sample_thought(3, true, high.clone(), "");
        let f3 = dec.process_thought(&t3).expect("safe idle frame");
        assert!(f3.safe_idle_cutoff);
        for ch in &f3.channels {
            assert_eq!(ch.value, 0.0);
        }

        // Tick 4: Sleep consolidation action must also force hard 0.0 safe_idle_cutoff.
        let mut t4 = sample_thought(4, false, high, "sleep");
        t4.telemetry.actions.push(CognitiveAction::ConsolidateSleep {
            replayed_episodes: 2,
            synapses_strengthened: 4,
            synapses_pruned: 1,
            mean_degree: 2.0,
        });
        let f4 = dec.process_thought(&t4).expect("sleep cutoff frame");
        assert!(f4.safe_idle_cutoff);
        for ch in &f4.channels {
            assert_eq!(ch.value, 0.0);
        }
    }

    #[test]
    fn llm_talker_bridge_verbalizes_over_unix_ipc_and_fails_over_to_broca_on_disconnect() {
        let sock_path = std::env::temp_dir().join(format!(
            "neuroaxis_m23_talker_test_{}.sock",
            std::process::id()
        ));
        let server = spawn_mock_unix_talker_server(&sock_path).expect("spawn mock talker");

        let mut bridge = LlmTalkerBridge::new(LlmTalkerConfig {
            endpoint: LlmTalkerEndpoint::UnixSocket(sock_path.clone()),
            include_soft_prompt: true,
            soft_prompt_tokens: 2,
            soft_prompt_dim: 8,
            ..LlmTalkerConfig::default()
        });

        let thought = sample_thought(10, false, vec![0.25f32; 64], "forest near river");
        let out_ext = bridge
            .process_thought(&thought)
            .expect("external talker output");
        assert_eq!(out_ext.source, TalkerSource::ExternalLlm);
        assert!(out_ext.text.contains("ExternalLLM"));
        assert!(out_ext.text.contains("forest"));
        assert!(out_ext.text.contains("[soft=16f]"));
        assert_eq!(bridge.stats().external_success_count, 1);
        assert_eq!(bridge.stats().failover_count, 0);

        // Shut down external server -> bridge must fail over cleanly to native Broca v2 with 0 panics.
        server.shutdown();
        let out_fb = bridge
            .process_thought(&thought)
            .expect("broca fallback output");
        assert_eq!(out_fb.source, TalkerSource::BrocaFallback);
        assert_eq!(out_fb.text, "forest near river");
        assert!(out_fb.fallback_reason.is_some());
        assert_eq!(bridge.stats().failover_count, 1);
    }

    #[test]
    fn parse_talker_spec_and_http_openai_roundtrip_with_chunked_and_failover() {
        use std::net::TcpListener;

        let u = LlmTalkerEndpoint::parse_spec("unix:///tmp/t.sock", "m").expect("unix");
        assert_eq!(u, LlmTalkerEndpoint::UnixSocket(PathBuf::from("/tmp/t.sock")));
        let h = LlmTalkerEndpoint::parse_spec("http://127.0.0.1:11434", "qwen2.5:3b")
            .expect("http default path");
        assert_eq!(
            h,
            LlmTalkerEndpoint::HttpOpenAiCompat {
                addr: "127.0.0.1:11434".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "qwen2.5:3b".to_string(),
            }
        );
        assert!(LlmTalkerEndpoint::parse_spec("https://example.com/v1", "m").is_err());

        // Spawn ephemeral local HTTP/1.1 mock returning a chunked OpenAI chat completion.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind tcp mock");
        let addr = listener.local_addr().expect("local addr");
        let server_jh = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                let mut req_buf = [0u8; 4096];
                let _ = stream.read(&mut req_buf);
                let payload = r#"{"choices":[{"message":{"content":"The traveler walks near the quiet forest river."}}]}"#;
                let mid = payload.len() / 2;
                let c1 = &payload[..mid];
                let c2 = &payload[mid..];
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                    c1.len(),
                    c1,
                    c2.len(),
                    c2
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        });

        let endpoint = LlmTalkerEndpoint::parse_spec(
            &format!("http://{addr}/v1/chat/completions"),
            "test-llm",
        )
        .expect("parse mock url");
        let mut bridge = LlmTalkerBridge::new(LlmTalkerConfig {
            endpoint,
            timeout_ms: 1_000,
            ..LlmTalkerConfig::default()
        });
        let thought = sample_thought(20, false, vec![0.2f32; 64], "forest river draft");
        let out = bridge
            .process_thought(&thought)
            .expect("chunked http talker output");
        assert_eq!(out.source, TalkerSource::ExternalLlm);
        assert_eq!(out.text, "The traveler walks near the quiet forest river.");
        let _ = server_jh.join();

        // Server exited -> next call fails over cleanly to Broca v2 with 0 panics.
        let fb = bridge
            .process_thought(&thought)
            .expect("broca fallback after tcp close");
        assert_eq!(fb.source, TalkerSource::BrocaFallback);
        assert_eq!(fb.text, "forest river draft");
        assert_eq!(bridge.stats().failover_count, 1);
    }
}
