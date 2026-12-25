//! Swappable `ThoughtIR → Text` realization trait (`M125-2`) & Option 2 decoupled local
//! dumb-mouth bridge (`LocalBrocaRealizer`).
//!
//! Architectural guardrails:
//! - **Invariant 2 (Strict Decoupling):** `ThoughtIrRealizer::realize(&self, ir: &ThoughtIR)`
//!   receives only an immutable `&ThoughtIR` — zero access to `AssociativeMemory`, `JEPA-2`,
//!   or `ProceduralSkillLibrary`, and zero memory writes from realized text.
//! - **Option 3 Rejected:** `ThoughtIrDebugRealizer` emits the compact S-expression directly
//!   with zero symbolic prose template bloat.
//! - **Loopback-Only Safety:** `LocalBrocaEndpoint::parse_local_spec` accepts only local
//!   loopback HTTP (`127.0.0.1`, `localhost`, `[::1]`) or Unix domain sockets (no `https://`,
//!   no remote hosts).
//! - **No Silent Hallucinations:** Every realized utterance passes
//!   [`verify_realization_faithfulness`], checking polarity, required verbatim spans, and
//!   injected extra entities/numbers.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use neuroaxis_core::{
    ConceptId, DecoderChannelKind, DecoderId, LanguageTag, RoutedOutputPacket, TalkerOutput,
    TalkerSource, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
};

use crate::decoders::decode_http_response_body;
use crate::engine::CognitiveEngine;
use crate::inner_voice::LeveltSelfMonitor;
use crate::model::WorkspaceError;
use crate::output_pipeline::RoutedDecoder;

/// Which realizer backend produced a [`RealizedUtterance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThoughtRealizerBackend {
    /// Emits the compact `ThoughtIR` S-expression verbatim (no prose templates, Option 3 rejected).
    DebugSexpr,
    /// Option 2: strictly decoupled frozen local `1.5B–4B` dumb-mouth bridge (`add nothing`).
    LocalBrocaLlm,
    /// Reserved for `M126` Option 1 dedicated `100M–300M` serial neural realizer.
    DedicatedNeuralRealizer,
}

/// Faithfulness verification report comparing realized text against its source [`ThoughtIR`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaithfulnessReport {
    pub faithful: bool,
    pub polarity_ok: bool,
    #[serde(default)]
    pub missing_spans: Vec<String>,
    #[serde(default)]
    pub extra_entities: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Output produced by any [`ThoughtIrRealizer`] implementation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealizedUtterance {
    pub text: String,
    pub language: LanguageTag,
    pub backend: ThoughtRealizerBackend,
    pub latency_ms: f32,
    pub faithfulness: FaithfulnessReport,
    #[serde(default)]
    pub fallback_reason: Option<String>,
}

/// Swappable `ThoughtIR → Text` realizer contract (`M125-2`, Invariant 5).
///
/// Option 2 (`LocalBrocaRealizer`) and future Option 1 (`M126` dedicated `100M–300M` serial
/// realizer) implement this exact trait with zero cognitive core changes.
pub trait ThoughtIrRealizer: Send + Sync {
    fn name(&self) -> &str;
    fn backend_kind(&self) -> ThoughtRealizerBackend;
    fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError>;
}

/// Minimal no-template realizer that prints the compact `ThoughtIR` S-expression directly.
///
/// Used as the default offline fallback when no local Broca endpoint is attached
/// (honors the explicit rejection of Option 3 symbolic prose templates).
#[derive(Debug, Default, Clone)]
pub struct ThoughtIrDebugRealizer;

impl ThoughtIrRealizer for ThoughtIrDebugRealizer {
    fn name(&self) -> &str {
        "thought_ir_debug_sexpr"
    }

    fn backend_kind(&self) -> ThoughtRealizerBackend {
        ThoughtRealizerBackend::DebugSexpr
    }

    fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
        let t0 = Instant::now();
        let text = ir.to_sexpr();
        Ok(RealizedUtterance {
            text,
            language: ir.target_lang.clone(),
            backend: ThoughtRealizerBackend::DebugSexpr,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            faithfulness: FaithfulnessReport {
                faithful: true,
                polarity_ok: true,
                missing_spans: Vec::new(),
                extra_entities: Vec::new(),
                warnings: Vec::new(),
            },
            fallback_reason: None,
        })
    }
}

/// Strictly local endpoint specification for Option 2 (`LocalBrocaRealizer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocalBrocaEndpoint {
    /// Loopback HTTP/1.1 OpenAI-compatible `/v1/chat/completions` endpoint
    /// (`127.0.0.1`, `localhost`, or `[::1]` only).
    HttpOpenAiCompat {
        addr: String,
        path: String,
        model: String,
    },
    /// Local Unix domain socket accepting NDJSON `{"system":...,"user":...,"max_tokens":...}`
    /// and returning `{"text":"..."}`.
    UnixSocket(PathBuf),
}

impl LocalBrocaEndpoint {
    /// Resolves an optional local OpenAI-compatible Broca endpoint from environment variables:
    /// `NEUROAXIS_BROCA_URL` (+ optional `NEUROAXIS_BROCA_MODEL`, defaulting to `"local-broca"`).
    pub fn from_env() -> Result<Option<Self>, WorkspaceError> {
        let env_model = std::env::var("NEUROAXIS_BROCA_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty());
        if let Ok(url) = std::env::var("NEUROAXIS_BROCA_URL") {
            let trimmed = url.trim();
            if !trimmed.is_empty() {
                let model = env_model.as_deref().unwrap_or("local-broca");
                return Self::parse_local_spec(trimmed, model).map(Some);
            }
        }
        Ok(None)
    }

    /// Parses a local endpoint URL/path, rejecting `https://` and non-loopback hosts.
    pub fn parse_local_spec(spec: &str, model: &str) -> Result<Self, WorkspaceError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "empty --broca-url endpoint specification".to_string(),
            ));
        }
        if let Some(rest) = trimmed
            .strip_prefix("unix://")
            .or_else(|| trimmed.strip_prefix("unix:"))
        {
            if rest.trim().is_empty() {
                return Err(WorkspaceError::InvalidConfig(
                    "empty unix socket path in --broca-url".to_string(),
                ));
            }
            return Ok(Self::UnixSocket(PathBuf::from(rest.trim())));
        }
        if trimmed.ends_with(".sock") || trimmed.starts_with('/') {
            return Ok(Self::UnixSocket(PathBuf::from(trimmed)));
        }
        if trimmed.starts_with("https://") {
            return Err(WorkspaceError::InvalidConfig(
                "LocalBrocaRealizer rejects https://; point --broca-url at a local loopback http://127.0.0.1:<port>/v1/chat/completions or unix socket".to_string(),
            ));
        }
        let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
        let (addr, path) = match without_scheme.find('/') {
            Some(idx) => {
                let a = &without_scheme[..idx];
                let p = &without_scheme[idx..];
                let p = match p {
                    "" | "/" | "/v1" | "/v1/" => "/v1/chat/completions",
                    "/api/v1" | "/api/v1/" => "/api/v1/chat/completions",
                    other => other,
                };
                (a.to_string(), p.to_string())
            }
            None => (
                without_scheme.to_string(),
                "/v1/chat/completions".to_string(),
            ),
        };
        if !is_loopback_host_port(&addr) {
            return Err(WorkspaceError::InvalidConfig(format!(
                "LocalBrocaRealizer only allows loopback hosts (127.0.0.1, localhost, [::1]); rejected '{addr}'"
            )));
        }
        let model_name = if model.trim().is_empty() {
            "local-broca".to_string()
        } else {
            model.trim().to_string()
        };
        Ok(Self::HttpOpenAiCompat {
            addr,
            path,
            model: model_name,
        })
    }

    pub fn describe(&self) -> String {
        match self {
            Self::HttpOpenAiCompat { addr, path, model } => {
                format!("http://{addr}{path} (model={model})")
            }
            Self::UnixSocket(p) => format!("unix://{}", p.display()),
        }
    }
}

fn is_loopback_host_port(addr: &str) -> bool {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return false;
    }
    let host = if let Some(rest) = trimmed.strip_prefix('[') {
        match rest.split_once(']') {
            Some((h, _)) => h,
            None => return false,
        }
    } else if let Some((h, _port)) = trimmed.rsplit_once(':') {
        h
    } else {
        trimmed
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Configuration for [`LocalBrocaRealizer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalBrocaConfig {
    pub endpoint: LocalBrocaEndpoint,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_true")]
    pub fallback_to_debug_sexpr: bool,
}

fn default_max_tokens() -> usize {
    192
}

fn default_timeout_ms() -> u64 {
    15_000
}

fn default_true() -> bool {
    true
}

impl LocalBrocaConfig {
    pub fn for_endpoint(endpoint: LocalBrocaEndpoint) -> Self {
        Self {
            endpoint,
            max_tokens: default_max_tokens(),
            timeout_ms: default_timeout_ms(),
            fallback_to_debug_sexpr: true,
        }
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    pub fn with_fallback_to_debug_sexpr(mut self, enabled: bool) -> Self {
        self.fallback_to_debug_sexpr = enabled;
        self
    }
}

/// Strips `<think>...</think>` reasoning blocks emitted by local reasoning-capable models.
///
/// If an unclosed `<think>` tag is present, returns any non-empty text preceding it (or empty
/// if the model spent its entire budget inside `<think>`).
pub fn strip_think_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + "<think>".len()..];
        if let Some(end) = after_start.find("</think>") {
            rest = &after_start[end + "</think>".len()..];
        } else {
            // Unclosed <think>: drop the trailing reasoning fragment cleanly.
            return out.trim().to_string();
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Builds the rigid Option 2 dumb-mouth `(system, user)` prompt pair, specialized per
/// [`ThoughtSpeechAct`] to prevent yes/no prefix bleed onto declarative statements.
pub fn build_dumb_mouth_prompts(ir: &ThoughtIR) -> (String, String) {
    let lang = ir.target_lang.as_str();
    let act_instruction = match ir.speech_act {
        ThoughtSpeechAct::VerifyPolarity => format!(
            "Start with Yes/No (or the {lang} equivalent: Sim/Não, Sí/No, Ja/Nein) matching :polarity. \
If :polarity is false, explicitly negate the predicate verb (e.g., 'is not', 'não é', 'no es', 'ist nicht')."
        ),
        ThoughtSpeechAct::Compare => format!(
            "Write a concise, natural {lang} sentence comparing BOTH concepts in (contrast :left ... :right ...) \
and stating any shared property. Do NOT start with Yes/No. You MUST include both compared concepts."
        ),
        ThoughtSpeechAct::ReconcileBelief => format!(
            "Write a concise, natural {lang} correction stating that the (:pol false) proposition is NOT true \
and the (:pol true) proposition IS true. Do NOT start with Yes/No."
        ),
        ThoughtSpeechAct::DescribePlan => format!(
            "Write a concise, natural {lang} sentence listing the action steps in order once without duplicating \
the sequence. Do NOT start with Yes/No."
        ),
        _ => format!(
            "Write a concise, natural, fluid {lang} sentence faithfully expressing every node in the ThoughtIR. \
Do NOT start with Yes/No. Preserve uncertainty or abstention when known is false."
        ),
    };
    let system = format!(
        "You are a faithful ThoughtIR-to-text serializer. \
Translate the provided ThoughtIR into natural {lang} prose. \
{act_instruction} \
Express every node faithfully, preserve polarity and uncertainty, keep every string in :verbatim \
word-for-word (do not translate or drop them), and add ZERO facts, entities, numbers, or reasoning \
not present in the ThoughtIR. \
Output ONLY the final prose in {lang} with no preamble, labels, quotes, or markdown."
    );
    let sexpr = ir.to_sexpr();
    let user = format!(
        "Target language: {lang}\nTone: {}\nThoughtIR:\n{sexpr}\nRender ThoughtIR faithfully; add nothing.",
        ir.affect_tone_hint.tone
    );
    (system, user)
}

fn node_allows_declarative_negation(node: &ThoughtNode) -> bool {
    match node {
        ThoughtNode::Contrast { .. } => true,
        ThoughtNode::EpistemicState { known: false, .. } => true,
        ThoughtNode::Proposition { polarity: false, .. } => true,
        ThoughtNode::Sequence(items) => items.iter().any(node_allows_declarative_negation),
        ThoughtNode::Unfold { children, .. } => {
            children.iter().any(node_allows_declarative_negation)
        }
        ThoughtNode::Causal { cause, effect } => {
            node_allows_declarative_negation(cause) || node_allows_declarative_negation(effect)
        }
        ThoughtNode::Conditional { cond, then_branch } => {
            node_allows_declarative_negation(cond) || node_allows_declarative_negation(then_branch)
        }
        ThoughtNode::NamedConcept { .. } | ThoughtNode::Proposition { polarity: true, .. } | ThoughtNode::EpistemicState { known: true, .. } => false,
    }
}

fn has_declarative_negation_inversion(text: &str, lang: &str) -> bool {
    let toks: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect();
    if toks.is_empty() {
        return false;
    }
    let first = toks[0].as_str();
    if matches!(first, "no" | "não" | "nao" | "nein") {
        return true;
    }
    toks.iter().any(|t| match lang {
        "pt" => matches!(t.as_str(), "não" | "nao" | "nunca"),
        "es" => matches!(t.as_str(), "no" | "nunca"),
        "de" => matches!(t.as_str(), "nicht" | "kein" | "keine" | "nie"),
        _ => matches!(t.as_str(), "not" | "no" | "never"),
    })
}

/// Checks whether `realized_text` faithfully reflects `ir`:
/// 1. Polarity verification (`VerifyPolarity` enforces leading yes/no agreement via
///    `LeveltSelfMonitor::check_polarity_faithfulness`; declarative `Answer`/`Assert` nodes
///    with `expected_polarity: Some(true)` reject negation inversions without requiring a
///    leading `"Yes"`),
/// 2. Required `ir.verbatim_spans` presence,
/// 3. Detection of injected mid-sentence capitalized proper nouns or numeric literals absent
///    from the `ThoughtIR`.
pub fn verify_realization_faithfulness(ir: &ThoughtIR, realized_text: &str) -> FaithfulnessReport {
    let mut warnings = Vec::new();
    let trimmed = realized_text.trim();
    if trimmed.is_empty() {
        warnings.push("empty realization".to_string());
        return FaithfulnessReport {
            faithful: false,
            polarity_ok: false,
            missing_spans: ir.verbatim_spans.clone(),
            extra_entities: Vec::new(),
            warnings,
        };
    }

    let eff_pol = ir.effective_polarity();
    let polarity_ok = if ir.speech_act == ThoughtSpeechAct::VerifyPolarity {
        LeveltSelfMonitor::check_polarity_faithfulness(
            trimmed,
            eff_pol,
            ir.target_lang.as_str(),
        )
    } else {
        match eff_pol {
            Some(false) => LeveltSelfMonitor::check_polarity_faithfulness(
                trimmed,
                Some(false),
                ir.target_lang.as_str(),
            ),
            Some(true) => {
                ir.nodes.iter().any(node_allows_declarative_negation)
                    || !has_declarative_negation_inversion(trimmed, ir.target_lang.as_str())
            }
            None => true,
        }
    };
    if !polarity_ok {
        warnings.push(format!(
            "polarity mismatch (expected={:?}, lang={})",
            eff_pol,
            ir.target_lang.as_str()
        ));
    }

    let lower_text = trimmed.to_lowercase();
    let mut missing_spans = Vec::new();
    for sp in &ir.verbatim_spans {
        let s = sp.trim();
        if s.is_empty() {
            continue;
        }
        if !lower_text.contains(&s.to_lowercase()) {
            missing_spans.push(s.to_string());
        }
    }
    if !missing_spans.is_empty() {
        warnings.push(format!("missing verbatim spans: [{}]", missing_spans.join(", ")));
    }

    let grounded_spans = ir.collect_grounding_spans();
    let grounded_lower = format!(
        "{} {}",
        grounded_spans.join(" ").to_lowercase(),
        ir.to_sexpr().to_lowercase()
    );
    let mut extra_entities = Vec::new();
    let mut at_sentence_start = true;
    for raw_tok in trimmed.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'');
        let ends_sentence = raw_tok.ends_with('.') || raw_tok.ends_with('!') || raw_tok.ends_with('?');
        if tok.is_empty() {
            if ends_sentence {
                at_sentence_start = true;
            }
            continue;
        }
        let is_number = tok.chars().all(|c| c.is_ascii_digit());
        if is_number {
            if !grounded_lower.contains(tok)
                && !extra_entities.iter().any(|e: &String| e == tok)
            {
                extra_entities.push(tok.to_string());
            }
            at_sentence_start = ends_sentence;
            continue;
        }
        let first_is_upper = tok.chars().next().is_some_and(|c| c.is_uppercase());
        if first_is_upper
            && !at_sentence_start
            && tok.chars().count() >= 2
            && !is_allowed_capitalized_common_word(tok)
            && !grounded_lower.contains(&tok.to_lowercase())
            && !extra_entities
                .iter()
                .any(|e: &String| e.eq_ignore_ascii_case(tok))
        {
            extra_entities.push(tok.to_string());
        }
        at_sentence_start = ends_sentence;
    }
    if !extra_entities.is_empty() {
        warnings.push(format!(
            "possible injected entities/numbers: [{}]",
            extra_entities.join(", ")
        ));
    }

    let faithful = polarity_ok && missing_spans.is_empty() && extra_entities.is_empty();
    FaithfulnessReport {
        faithful,
        polarity_ok,
        missing_spans,
        extra_entities,
        warnings,
    }
}

fn is_allowed_capitalized_common_word(tok: &str) -> bool {
    matches!(
        tok,
        "I" | "Yes"
            | "No"
            | "Sim"
            | "Não"
            | "Nao"
            | "Sí"
            | "Si"
            | "Ja"
            | "Nein"
            | "The"
            | "However"
            | "Note"
            | "True"
            | "False"
    )
}

/// Option 2 decoupled local `1.5B–4B` dumb-mouth realizer (`M125-2`).
#[derive(Debug, Clone)]
pub struct LocalBrocaRealizer {
    config: LocalBrocaConfig,
}

impl LocalBrocaRealizer {
    pub fn new(config: LocalBrocaConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &LocalBrocaConfig {
        &self.config
    }

    fn call_endpoint(&self, ir: &ThoughtIR) -> Result<String, String> {
        let (system, user) = build_dumb_mouth_prompts(ir);
        let timeout = Duration::from_millis(self.config.timeout_ms.max(100));
        match &self.config.endpoint {
            LocalBrocaEndpoint::HttpOpenAiCompat { addr, path, model } => {
                call_local_openai_broca(addr, path, model, &system, &user, self.config.max_tokens, timeout)
            }
            LocalBrocaEndpoint::UnixSocket(sock_path) => {
                call_local_unix_broca(sock_path, &system, &user, self.config.max_tokens, timeout)
            }
        }
    }
}

impl ThoughtIrRealizer for LocalBrocaRealizer {
    fn name(&self) -> &str {
        "local_broca_realizer_m125"
    }

    fn backend_kind(&self) -> ThoughtRealizerBackend {
        ThoughtRealizerBackend::LocalBrocaLlm
    }

    fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
        let t0 = Instant::now();
        match self.call_endpoint(ir) {
            Ok(raw_text) => {
                let text = strip_think_tags(&raw_text);
                let faithfulness = verify_realization_faithfulness(ir, &text);
                Ok(RealizedUtterance {
                    text,
                    language: ir.target_lang.clone(),
                    backend: ThoughtRealizerBackend::LocalBrocaLlm,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    faithfulness,
                    fallback_reason: None,
                })
            }
            Err(err) if self.config.fallback_to_debug_sexpr => {
                let mut fb = ThoughtIrDebugRealizer.realize(ir)?;
                fb.latency_ms = t0.elapsed().as_secs_f32() * 1000.0;
                fb.fallback_reason = Some(err);
                Ok(fb)
            }
            Err(err) => Err(WorkspaceError::Store(format!(
                "LocalBrocaRealizer endpoint error: {err}"
            ))),
        }
    }
}

fn call_local_openai_broca(
    addr: &str,
    path: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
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

    let body = serde_json::json!({
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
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

fn call_local_unix_broca(
    path: &PathBuf,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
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
    let payload = serde_json::json!({
        "system": system_prompt,
        "user": user_prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    let mut line = serde_json::to_string(&payload)
        .map_err(|e| format!("serialize unix payload failed: {e}"))?;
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
        return Err("unix broca closed connection".to_string());
    }
    let parsed: serde_json::Value = serde_json::from_str(resp_line.trim())
        .map_err(|e| format!("invalid unix JSON response: {e}"))?;
    parsed
        .get("text")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| "unix response missing 'text'".to_string())
}

/// Statistics tracked by [`ThoughtIrRoutedDecoder`].
#[derive(Debug, Clone, Default)]
pub struct ThoughtIrDecoderStats {
    pub realized_count: u64,
    pub silent_skips: u64,
    pub faithfulness_warnings: u64,
    pub error_count: u64,
}

/// Adapter registering any [`ThoughtIrRealizer`] behind `DecoderRegistry`
/// on `DecoderChannelKind::TextVocoder` (Invariant 5 — zero changes to `output_router_512d.bpk`).
pub struct ThoughtIrRoutedDecoder {
    id: DecoderId,
    realizer: Box<dyn ThoughtIrRealizer>,
    listener_id: Option<ConceptId>,
    latest_slot: Option<Arc<Mutex<Option<RealizedUtterance>>>>,
    vocoder_slot: Option<Arc<Mutex<Option<TalkerOutput>>>>,
    stats: ThoughtIrDecoderStats,
}

impl ThoughtIrRoutedDecoder {
    pub fn new(id: impl Into<String>, realizer: Box<dyn ThoughtIrRealizer>) -> Self {
        Self {
            id: DecoderId::new(id),
            realizer,
            listener_id: None,
            latest_slot: None,
            vocoder_slot: None,
            stats: ThoughtIrDecoderStats::default(),
        }
    }

    pub fn with_listener(mut self, listener_id: Option<ConceptId>) -> Self {
        self.listener_id = listener_id;
        self
    }

    pub fn with_latest_slot(mut self, slot: Arc<Mutex<Option<RealizedUtterance>>>) -> Self {
        self.latest_slot = Some(slot);
        self
    }

    pub fn with_vocoder_slot(mut self, slot: Arc<Mutex<Option<TalkerOutput>>>) -> Self {
        self.vocoder_slot = Some(slot);
        self
    }

    pub fn stats(&self) -> &ThoughtIrDecoderStats {
        &self.stats
    }
}

impl RoutedDecoder for ThoughtIrRoutedDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::TextVocoder
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        if packet.thought.is_idle
            || packet.thought.telemetry.is_inner_voice
            || packet.thought.telemetry.is_imagination
        {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return;
        }
        let ir = packet
            .thought
            .telemetry
            .thought_ir
            .clone()
            .unwrap_or_else(|| {
                engine.build_thought_ir(&packet.thought.telemetry, "", self.listener_id)
            });
        match self.realizer.realize(&ir) {
            Ok(ut) => {
                self.stats.realized_count = self.stats.realized_count.saturating_add(1);
                if !ut.faithfulness.faithful {
                    self.stats.faithfulness_warnings =
                        self.stats.faithfulness_warnings.saturating_add(1);
                }
                if let Some(ref slot) = self.vocoder_slot {
                    if let Ok(mut g) = slot.lock() {
                        let source = match ut.backend {
                            ThoughtRealizerBackend::LocalBrocaLlm => TalkerSource::ExternalLlm,
                            ThoughtRealizerBackend::DedicatedNeuralRealizer => {
                                TalkerSource::NativeVocoder
                            }
                            ThoughtRealizerBackend::DebugSexpr => TalkerSource::BrocaFallback,
                        };
                        let fb = ut.fallback_reason.clone().or_else(|| {
                            (!ut.faithfulness.faithful)
                                .then(|| format!("faithfulness: {}", ut.faithfulness.warnings.join("; ")))
                        });
                        *g = Some(TalkerOutput {
                            epoch: packet.epoch,
                            language: ut.language.clone(),
                            text: ut.text.clone(),
                            source,
                            latency_ms: ut.latency_ms,
                            fallback_reason: fb,
                        });
                    }
                }
                if let Some(ref slot) = self.latest_slot {
                    if let Ok(mut g) = slot.lock() {
                        *g = Some(ut);
                    }
                }
            }
            Err(_) => {
                self.stats.error_count = self.stats.error_count.saturating_add(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::output_pipeline::{DecoderRegistry, OutputSubscriber};
    use neuroaxis_core::{
        AffectToneHint, CognitiveAction, EpochTelemetry, PolicyActionKind, ThoughtNode,
        ThoughtSpeechAct, ThoughtState,
    };
    use neuroaxis_memory::AssociativeMemory;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn m125_2_local_broca_endpoint_rejects_remote_and_https_hosts() {
        assert!(LocalBrocaEndpoint::parse_local_spec("https://127.0.0.1:8080", "m").is_err());
        assert!(LocalBrocaEndpoint::parse_local_spec("http://example.com:8080/v1/chat/completions", "m").is_err());
        assert!(LocalBrocaEndpoint::parse_local_spec("http://192.168.1.10:8080", "m").is_err());
        assert!(LocalBrocaEndpoint::parse_local_spec("", "m").is_err());

        assert!(LocalBrocaEndpoint::parse_local_spec("http://127.0.0.1:8080", "qwen").is_ok());
        assert!(LocalBrocaEndpoint::parse_local_spec("http://localhost:11434/v1/chat/completions", "qwen").is_ok());
        assert!(LocalBrocaEndpoint::parse_local_spec("http://[::1]:8080", "qwen").is_ok());
        assert!(LocalBrocaEndpoint::parse_local_spec("unix:///tmp/broca.sock", "qwen").is_ok());
    }

    #[test]
    fn m125_2_faithfulness_flags_injected_entities_missing_spans_and_polarity_flips() {
        let ir = ThoughtIR {
            speech_act: ThoughtSpeechAct::VerifyPolarity,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Proposition {
                predicate: ConceptId(1),
                predicate_label: "is".to_string(),
                subject: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(2),
                    surface: "obsidian".to_string(),
                }),
                object: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(3),
                    surface: "volcanic glass".to_string(),
                }),
                polarity: false,
                confidence: 0.95,
            }],
            verbatim_spans: vec!["obsidian".to_string(), "volcanic glass".to_string()],
            affect_tone_hint: AffectToneHint::default(),
            expected_polarity: Some(false),
            ..Default::default()
        };

        let ok = verify_realization_faithfulness(&ir, "No, obsidian is not volcanic glass.");
        assert!(ok.faithful, "warnings={:?}", ok.warnings);

        let flip = verify_realization_faithfulness(&ir, "Yes, obsidian is volcanic glass.");
        assert!(!flip.faithful);
        assert!(!flip.polarity_ok);

        let injected = verify_realization_faithfulness(
            &ir,
            "No, obsidian is not volcanic glass according to Plato in 1998.",
        );
        assert!(!injected.faithful);
        assert!(injected.extra_entities.iter().any(|e| e == "Plato"));
        assert!(injected.extra_entities.iter().any(|e| e == "1998"));

        let missing = verify_realization_faithfulness(&ir, "No, it is not that.");
        assert!(!missing.faithful);
        assert!(!missing.missing_spans.is_empty());

        // Multilingual polarity checks (PT / ES / DE).
        let mut ir_pt = ir.clone();
        ir_pt.target_lang = LanguageTag::new("pt");
        assert!(verify_realization_faithfulness(&ir_pt, "Não, obsidian não é volcanic glass.").faithful);
        assert!(!verify_realization_faithfulness(&ir_pt, "Sim, obsidian é volcanic glass.").polarity_ok);

        let mut ir_es = ir.clone();
        ir_es.target_lang = LanguageTag::new("es");
        assert!(verify_realization_faithfulness(&ir_es, "No, obsidian no es volcanic glass.").faithful);
        assert!(!verify_realization_faithfulness(&ir_es, "Sí, obsidian es volcanic glass.").polarity_ok);

        let mut ir_de = ir.clone();
        ir_de.target_lang = LanguageTag::new("de");
        assert!(verify_realization_faithfulness(&ir_de, "Nein, obsidian ist nicht volcanic glass.").faithful);
        assert!(!verify_realization_faithfulness(&ir_de, "Ja, obsidian ist volcanic glass.").polarity_ok);
    }

    #[test]
    fn m125_2_local_broca_realizer_mock_http_roundtrip_and_zero_memory_writes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let reply = if idx == 0 {
                    "Rain makes the ground wet."
                } else {
                    "Rain makes the ground wet in Berlin."
                };
                let body = serde_json::json!({
                    "choices": [{"message": {"content": reply}}]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let device = burn::prelude::Device::flex();
        let dim = 64;
        let wcfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = WorkspaceModel::new(&wcfg, &device);
        let mem = AssociativeMemory::new(dim);
        let engine = CognitiveEngine::new(model, mem, wcfg, device);

        let concept_before = engine.memory().concept_count();
        let rel_before = engine.memory().relations().len();
        let ep_before = engine.memory().episodes().len();
        let skills_before = engine.memory().procedural_skills().len();

        let ir = ThoughtIR {
            speech_act: ThoughtSpeechAct::ExplainCause,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Causal {
                cause: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(1),
                    surface: "rain".to_string(),
                }),
                effect: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(2),
                    surface: "ground".to_string(),
                }),
            }],
            verbatim_spans: vec!["rain".to_string(), "ground".to_string()],
            ..Default::default()
        };
        let thought = ThoughtState {
            epoch: 7,
            elapsed_ms: 1,
            step_latency_ms: 1.0,
            preferred_lang: LanguageTag::en(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch: 7,
                input_summary: "Utterance(en): why is ground wet?".to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.5,
                slot_energies: Vec::new(),
                prediction_surprise: 0.1,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::EmitConceptualResponse, 0.8),
                    (PolicyActionKind::FocusAssociation, 0.1),
                    (PolicyActionKind::StoreEpisode, 0.05),
                    (PolicyActionKind::InternalRuminate, 0.05),
                ],
                free_energy: 0.1,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: vec![(DecoderChannelKind::TextVocoder, 0.9)],
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: Some(ir.clone()),
                actions: vec![CognitiveAction::EmitConceptualResponse {
                    active_concepts: Vec::new(),
                    summary: "rain causes wet ground".to_string(),
                }],
            },
            context_state: vec![0.0; dim],
            memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
        };

        let ep = LocalBrocaEndpoint::parse_local_spec(&format!("http://{addr}"), "test-broca")
            .unwrap();
        let latest = Arc::new(Mutex::new(None));
        let voc_slot = Arc::new(Mutex::new(None));
        let mut reg = DecoderRegistry::new(None);
        reg.register(Box::new(
            ThoughtIrRoutedDecoder::new(
                "test_broca",
                Box::new(LocalBrocaRealizer::new(LocalBrocaConfig::for_endpoint(ep))),
            )
            .with_latest_slot(Arc::clone(&latest))
            .with_vocoder_slot(Arc::clone(&voc_slot)),
        ));

        // Turn 1: faithful realization.
        reg.on_epoch(&thought, &engine);
        let u1 = latest.lock().unwrap().clone().unwrap();
        assert_eq!(u1.backend, ThoughtRealizerBackend::LocalBrocaLlm);
        assert_eq!(u1.text, "Rain makes the ground wet.");
        assert!(u1.faithfulness.faithful);
        assert_eq!(
            voc_slot.lock().unwrap().as_ref().unwrap().source,
            TalkerSource::ExternalLlm
        );

        // Turn 2: hallucinated entity "Berlin" must be flagged visibly.
        reg.on_epoch(&thought, &engine);
        let u2 = latest.lock().unwrap().clone().unwrap();
        assert!(!u2.faithfulness.faithful);
        assert!(u2.faithfulness.extra_entities.iter().any(|e| e == "Berlin"));

        // Zero memory mutations invariant.
        assert_eq!(engine.memory().concept_count(), concept_before);
        assert_eq!(engine.memory().relations().len(), rel_before);
        assert_eq!(engine.memory().episodes().len(), ep_before);
        assert_eq!(engine.memory().procedural_skills().len(), skills_before);

        server.join().unwrap();

        // Turn 3: server offline -> clean fallback to compact S-expr (no prose templates).
        let offline_ep = LocalBrocaEndpoint::parse_local_spec(
            &format!("http://{addr}"),
            "test-broca",
        )
        .unwrap();
        let offline_realizer = LocalBrocaRealizer::new(LocalBrocaConfig::for_endpoint(offline_ep));
        let u3 = offline_realizer.realize(&ir).unwrap();
        assert_eq!(u3.backend, ThoughtRealizerBackend::DebugSexpr);
        assert!(u3.fallback_reason.is_some());
        assert_eq!(u3.text, ir.to_sexpr());
    }

    #[test]
    fn m126_step0_declarative_polarity_and_think_tag_stripping() {
        assert_eq!(
            strip_think_tags("<think>internal reasoning</think>\nValve connects to hub."),
            "Valve connects to hub."
        );
        assert_eq!(
            strip_think_tags("Before.<think>a</think> After."),
            "Before. After."
        );
        assert_eq!(strip_think_tags("<think>unclosed reasoning"), "");
        assert_eq!(
            strip_think_tags("Prefix <think>unclosed"),
            "Prefix"
        );
        assert_eq!(strip_think_tags("  Plain text.  "), "Plain text.");

        // Declarative Answer with expected_polarity: Some(true) passes without leading "Yes".
        let decl = ThoughtIR {
            speech_act: ThoughtSpeechAct::Answer,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Proposition {
                predicate: ConceptId(1),
                predicate_label: "located in".to_string(),
                subject: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(2),
                    surface: "valve".to_string(),
                }),
                object: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(3),
                    surface: "hub".to_string(),
                }),
                polarity: true,
                confidence: 0.95,
            }],
            verbatim_spans: vec!["valve".to_string(), "hub".to_string()],
            expected_polarity: Some(true),
            ..Default::default()
        };
        let ok = verify_realization_faithfulness(&decl, "The valve is located in the hub.");
        assert!(ok.faithful, "warnings={:?}", ok.warnings);
        let inv = verify_realization_faithfulness(&decl, "The valve is not located in the hub.");
        assert!(!inv.faithful);
        assert!(!inv.polarity_ok);

        // VerifyPolarity still requires leading Yes/No.
        let mut vp = decl.clone();
        vp.speech_act = ThoughtSpeechAct::VerifyPolarity;
        assert!(!verify_realization_faithfulness(&vp, "The valve is located in the hub.").polarity_ok);
        assert!(verify_realization_faithfulness(&vp, "Yes, the valve is located in the hub.").faithful);
    }

    #[test]
    fn m126_openai_base_url_normalization_and_per_act_prompt_no_yes_bleed() {
        for (input, expected_path) in [
            ("http://127.0.0.1:13305/v1", "/v1/chat/completions"),
            ("http://127.0.0.1:13305/api/v1", "/api/v1/chat/completions"),
            ("http://127.0.0.1:8080", "/v1/chat/completions"),
            ("http://127.0.0.1:8080/v1/chat/completions", "/v1/chat/completions"),
        ] {
            let ep = LocalBrocaEndpoint::parse_local_spec(input, "test-model").unwrap();
            match &ep {
                LocalBrocaEndpoint::HttpOpenAiCompat { path, model, .. } => {
                    assert_eq!(path, expected_path, "input={input}");
                    assert_eq!(model, "test-model");
                }
                _ => panic!("expected HttpOpenAiCompat"),
            }
        }

        let mut ir = ThoughtIR {
            target_lang: LanguageTag::en(),
            ..Default::default()
        };
        ir.speech_act = ThoughtSpeechAct::VerifyPolarity;
        let (sys_vp, _) = build_dumb_mouth_prompts(&ir);
        assert!(sys_vp.contains("Start with Yes/No"));

        for act in [
            ThoughtSpeechAct::ExplainCause,
            ThoughtSpeechAct::Compare,
            ThoughtSpeechAct::DescribePlan,
            ThoughtSpeechAct::Answer,
            ThoughtSpeechAct::ReconcileBelief,
        ] {
            ir.speech_act = act;
            let (sys, _) = build_dumb_mouth_prompts(&ir);
            assert!(
                sys.contains("Do NOT start with Yes/No"),
                "act {act:?} missing anti-bleed instruction: {sys}"
            );
            assert!(!sys.contains("Start with Yes/No"));
        }
    }
}
